"""Per-block KV bookkeeping for step 4a. Pure Python: no vLLM, no torch.

The vLLM adapter (engine_tap.py) feeds this three kinds of events:

  on_alloc(block)            the pool handed the block out, so its old data is gone
  on_evict(block, cached)    just before that; `cached` says the old data was
                             still in the prefix cache (could have been reused)
  read(req, group, blocks)   request `req` is scheduled this step and holds
                             these blocks in this KV cache group; a decode or
                             prefill step reads all of them

From these it derives what Eq 6 needs: how long KV data sat unread.

  active  a block read in two consecutive steps. The gap is one step time; it
          is not written out (traffic.csv already has every step time).
  idle    anything longer. One kv_idle.csv row per group of blocks that share
          the same gap, with how the gap ended:
            reread   read again (prefix-cache hit, or the request was resumed)
            evicted  overwritten while still in the prefix cache; never read
                     again, so errors in it would never have been seen
            end      still parked when the run ended (censored)

Time is the driver's simulated clock, in seconds.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class GroupInfo:
    gid: int
    cls: str            # "local_kv" | "global_kv" | "kv"
    n_layers: int
    block_tokens: int   # tokens per block
    block_bytes: int    # bytes of one block summed over the group's layers
    window: int = 0     # sliding window in tokens, 0 = full attention
    reads: int = 1      # times one step reads the KV it attends to (engine_tap.kv_reads)

    @property
    def token_bytes(self):
        return self.block_bytes // self.block_tokens


class _Blk:
    __slots__ = ("gid", "t", "step", "req")

    def __init__(self, t, step):
        self.gid = None   # unknown until a request shows the block in a group
        self.t = t        # last time the data was written or read
        self.step = step
        self.req = ""


class BlockTracker:
    def __init__(self, groups, null_block_id=0):
        self.groups = {g.gid: g for g in groups}
        self.null = null_block_id
        self.blocks = {}
        self.step = -1
        self.now = 0.0
        self._idle = {}     # key -> n_blocks, insertion-ordered
        self.counts = self._zero_counts()

    def _zero_counts(self):
        z = {"evicted_cached": 0}
        for g in self.groups:
            z[f"new_{g}"] = 0
            z[f"reread_{g}"] = 0
            z[f"live_{g}"] = 0
        return z

    # ------------------------------------------------------------ step frame
    def begin_step(self, step, now):
        assert step > self.step, "steps must increase"
        self.step = step
        self.now = now
        self.counts = self._zero_counts()

    # ---------------------------------------------------------- pool events
    def on_evict(self, bid, was_cached):
        st = self.blocks.get(bid)
        if st is None or st.gid is None or not was_cached:
            return
        self.counts["evicted_cached"] += 1
        self._add_idle(st, "evicted", "")

    def on_alloc(self, bid):
        if bid == self.null:
            return
        self.blocks[bid] = _Blk(self.now, self.step)

    # ----------------------------------------------------------------- reads
    def read(self, req_id, gid, block_ids):
        """Record that `req_id` reads these blocks this step.

        Returns the number of distinct live (non-null) blocks."""
        live = 0
        for bid in block_ids:
            if bid == self.null:
                continue
            live += 1
            st = self.blocks.get(bid)
            if st is None:            # allocated before the tracker was attached
                st = self.blocks[bid] = _Blk(self.now, self.step)
            if st.gid is None:
                st.gid = gid
                self.counts[f"new_{gid}"] += 1
            elif st.step == self.step:
                pass                  # prefix shared with another request this step
            elif st.step < self.step - 1:
                self.counts[f"reread_{gid}"] += 1
                self._add_idle(st, "reread", req_id)
            st.t, st.step, st.req = self.now, self.step, req_id
        self.counts[f"live_{gid}"] += live
        return live

    # ------------------------------------------------------------- end of run
    def close(self, now, parked_block_ids):
        """Blocks still in the prefix cache at the end: censored idle periods."""
        self.now = now
        self.step += 1
        for bid in parked_block_ids:
            st = self.blocks.get(bid)
            if st is not None and st.gid is not None:
                self._add_idle(st, "end", "")

    # ------------------------------------------------------------------ rows
    def _add_idle(self, st, ended_by, req_id):
        key = (self.step, self.now, st.gid, st.t, ended_by, req_id, st.req)
        self._idle[key] = self._idle.get(key, 0) + 1

    IDLE_FIELDS = ("step", "t_s", "class", "group", "n_blocks", "bytes", "idle_s",
                   "ended_by", "req_id", "prev_req_id")

    def idle_rows(self):
        rows = []
        for (step, now, gid, last_t, ended_by, req, prev), n in self._idle.items():
            g = self.groups[gid]
            rows.append({
                "step": step, "t_s": round(now, 6), "class": g.cls, "group": gid,
                "n_blocks": n, "bytes": n * g.block_bytes,
                "idle_s": round(now - last_t, 6), "ended_by": ended_by,
                "req_id": req, "prev_req_id": prev,
            })
        return rows
