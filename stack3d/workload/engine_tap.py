"""Hooks into an in-process vLLM engine (written against vLLM 0.33).

EngineTap wraps the scheduler of an LLMEngine that runs in this process
(VLLM_ENABLE_V1_MULTIPROCESSING=0, async scheduling off, eager mode) and, for
every engine step, records:

  - which requests ran, and whether each was in prefill or decode
  - the KV bytes each one read and wrote, split into local (sliding-window)
    and global attention layers (kv_step_bytes: an estimate from token and
    block counts, matched to two traced decode steps)
  - the GPU time of the step (torch.cuda.synchronize on both sides)
  - the GPU's NVML energy counter: its change over the step (gpu_energy_j) and
    its running total with the wall-clock time at the end of the step
    (gpu_energy_total_j, wall_s). The counter only moves about every 65 ms on
    an A100, so the per-step change is 0 for most 20 ms steps and is only a
    rough number; power_model.py calibrate differences the running total over
    windows of a second or more instead.
  - block allocations, prefix-cache hits and evictions, through the block
    pool's metrics-collector callbacks, fed to kv_tracker.BlockTracker

It also owns the simulated clock: each step advances it by the measured GPU
time (times `time_scale`); the driver jumps it forward when nothing is running.

`before_execute` / `after_execute` callbacks run around the model call of every
step; trace_decode.py uses them to switch NVBit tracing on for one step.
"""
import os
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

from kv_tracker import BlockTracker, GroupInfo  # noqa: E402

TRAFFIC_FIELDS = (
    "step", "t_start_s", "dt_s", "exec_s", "phase", "n_reqs",
    "prefill_tokens", "decode_seqs",
    "weights_read_bytes",
    "local_kv_read_bytes", "global_kv_read_bytes",
    "local_kv_write_bytes", "global_kv_write_bytes",
    "attn_pairs", "gpu_energy_j", "wall_s", "gpu_energy_total_j",
    "local_kv_live_blocks", "global_kv_live_blocks",
    "new_blocks", "reread_blocks", "evicted_cached_blocks", "prefix_hit_blocks",
    "kv_usage", "n_running", "n_waiting",
)


def kv_reads(window, q_heads, kv_heads):
    """How many times one step reads the KV it attends to, in a layer group.

    Measured with check_trace.py on A100 decode-step traces (vLLM 0.32, FlashAttention 2):
      Gemma 2 2B   (8 query / 4 KV heads; batch 1 / context 512, batch 16 / context 4096):
                   sliding-window layers 2x, global layers 1x
      Gemma 3 270M (4 query / 1 KV head; batch 1 / context 2048):
                   sliding-window layers 4x, global layers 1x
    For a one-token query FlashAttention 2 folds the query heads that share a KV head
    into the query length (seqlenq_ngroups_swapped), but only when there is no sliding
    window. A global layer therefore reads each KV head once (Gemma 3 grid (1, 33, 1):
    one KV head, 33 splits), while a sliding-window layer runs one block per query head
    (grid (1, 1, 4)) and each block re-reads its KV head: query heads / KV heads times.
    Prefill steps were not traced and are assumed to follow the same rule."""
    if not window or not kv_heads:
        return 1
    return max(1, q_heads // kv_heads)


def kv_step_bytes(group, n_computed, n_sched, n_blocks, live_blocks):
    """(bytes read, bytes written) in one KV cache group by one request in one step.

    n_computed   tokens of the request whose KV was written in earlier steps
    n_sched      tokens this step runs (their KV is written, then read back)
    n_blocks     blocks in the request's block list for this group, including the
                 null blocks vLLM puts where a sliding-window group dropped a block
    live_blocks  the non-null ones

    The attention kernel reads every token in the live blocks: the earlier tokens
    and the ones written this step. A sliding-window group is not cut at the
    window, only at the blocks that were dropped (vLLM frees a block once all of
    it is outside the window)."""
    tokens = n_computed + n_sched
    dropped = max(0, n_blocks - live_blocks) * group.block_tokens
    attended = max(0, min(tokens - dropped, live_blocks * group.block_tokens))
    return attended * group.token_bytes * group.reads, n_sched * group.token_bytes


def _cuda_sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class GpuEnergy:
    """The GPU's energy counter through NVML (joules), or None if unsupported.

    Reads the GPU torch is using (matched by UUID): NVML numbers every GPU it can
    see, so its index 0 is not the model's GPU when CUDA_VISIBLE_DEVICES picks
    another one."""

    def __init__(self, index=0):
        self.handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = self._torch_gpu(pynvml) or pynvml.nvmlDeviceGetHandleByIndex(index)
            pynvml.nvmlDeviceGetTotalEnergyConsumption(handle)
            self.nvml, self.handle = pynvml, handle
        except Exception:
            pass

    @staticmethod
    def _torch_gpu(pynvml):
        try:
            import torch
            uuid = torch.cuda.get_device_properties(torch.cuda.current_device()).uuid
            return pynvml.nvmlDeviceGetHandleByUUID(f"GPU-{uuid}".encode())
        except Exception:
            return None

    def joules(self):
        if self.handle is None:
            return None
        return self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle) / 1000.0

    def idle_watts(self, seconds=1.0):
        """Average power over `seconds` of doing nothing."""
        e0 = self.joules()
        if e0 is None:
            return None
        t0 = time.perf_counter()
        time.sleep(seconds)
        return (self.joules() - e0) / (time.perf_counter() - t0)


def find_engine_core(engine):
    """LLMEngine -> the in-process EngineCore."""
    client = engine.engine_core
    core = getattr(client, "engine_core", None)
    if core is None or not hasattr(core, "scheduler"):
        raise RuntimeError(
            "EngineTap needs an in-process engine: set VLLM_ENABLE_V1_MULTIPROCESSING=0 "
            "before importing vllm")
    if getattr(core, "batch_queue", None) is not None:
        raise RuntimeError("EngineTap needs async scheduling off (async_scheduling=False)")
    return core


def num_query_heads(vllm_config):
    """Attention (query) heads per GPU, the same per-rank count as a KV spec's num_kv_heads."""
    return vllm_config.model_config.get_num_attention_heads(vllm_config.parallel_config)


def group_infos(kv_cache_config, q_heads):
    """One GroupInfo per KV cache group. Sliding-window groups are local_kv."""
    out = []
    for gid, g in enumerate(kv_cache_config.kv_cache_groups):
        spec = g.kv_cache_spec
        window = getattr(spec, "sliding_window", None) or 0
        out.append(GroupInfo(
            gid=gid,
            cls="local_kv" if window else "global_kv",
            n_layers=len(g.layer_names),
            block_tokens=spec.block_size,
            block_bytes=spec.page_size_bytes * len(g.layer_names),
            window=window,
            reads=kv_reads(window, q_heads, getattr(spec, "num_kv_heads", 0)),
        ))
    return out


def kv_reads_per_class(groups):
    """{class: reads} for meta.json / step.json; one value per class or an error."""
    out = {}
    for g in groups:
        if out.setdefault(g.cls, g.reads) != g.reads:
            raise RuntimeError(f"{g.cls} groups read their KV a different number of times")
    return out


class _PoolCollector:
    """Stands in for vLLM's KVCacheMetricsCollector on the block pool."""

    def __init__(self, tap, inner):
        self.tap = tap
        self.inner = inner

    def on_block_allocated(self, block):
        self.tap.tracker.on_alloc(block.block_id)
        if self.inner:
            self.inner.on_block_allocated(block)

    def on_block_accessed(self, block):   # BlockPool.touch(): a prefix-cache hit
        self.tap.prefix_hits += 1
        if self.inner:
            self.inner.on_block_accessed(block)

    def on_block_evicted(self, block):    # called before the hash is removed
        pool = self.tap.pool
        cached = (block.block_hash is not None
                  or block.block_id in pool.cached_block_hashes_by_block)
        self.tap.tracker.on_evict(block.block_id, cached)
        if self.inner:
            self.inner.on_block_evicted(block)

    def reset(self):
        if self.inner:
            self.inner.reset()

    def drain_events(self):
        return self.inner.drain_events() if self.inner else []


class EngineTap:
    def __init__(self, engine, weights_bytes=0, time_scale=1.0, t0=0.0):
        self.engine = engine
        core = find_engine_core(engine)
        self.sched = core.scheduler
        self.kvm = self.sched.kv_cache_manager
        self.pool = self.kvm.block_pool
        self.groups = group_infos(self.sched.kv_cache_config,
                                  num_query_heads(self.sched.vllm_config))
        self.tracker = BlockTracker(self.groups, self.pool.null_block.block_id)
        self.weights_bytes = weights_bytes
        self.time_scale = time_scale
        self.now = t0
        self.step_idx = -1
        self.prefix_hits = 0
        self.rows = []
        self.last_exec_s = 0.0
        self.before_execute = []   # fn(scheduler_output)
        self.after_execute = []    # fn(scheduler_output)
        self._row = None
        self._t0 = 0.0
        self.gpu = GpuEnergy()
        self._e0 = None
        self._wall0 = time.perf_counter()     # origin of wall_s
        self._energy0 = self.gpu.joules()     # origin of gpu_energy_total_j

        self.pool.metrics_collector = _PoolCollector(self, self.pool.metrics_collector)
        self._orig_schedule = self.sched.schedule
        self._orig_update = self.sched.update_from_output
        self.sched.schedule = self._schedule
        self.sched.update_from_output = self._update_from_output

    def detach(self):
        self.sched.schedule = self._orig_schedule
        self.sched.update_from_output = self._orig_update
        self.pool.metrics_collector = self.pool.metrics_collector.inner

    # ------------------------------------------------------------------ hooks
    def _schedule(self, *args, **kwargs):
        self.step_idx += 1
        self.prefix_hits = 0
        self.tracker.begin_step(self.step_idx, self.now)
        out = self._orig_schedule(*args, **kwargs)
        self._row = self._account(out)
        for fn in self.before_execute:
            fn(out)
        _cuda_sync()
        self._e0 = self.gpu.joules()
        self._t0 = time.perf_counter()
        return out

    def _update_from_output(self, scheduler_output, model_output, *args, **kwargs):
        _cuda_sync()
        t1 = time.perf_counter()
        self.last_exec_s = t1 - self._t0
        e1 = self.gpu.joules()
        for fn in self.after_execute:
            fn(scheduler_output)
        result = self._orig_update(scheduler_output, model_output, *args, **kwargs)
        row = self._row
        if row is not None:
            dt = self.last_exec_s * self.time_scale
            row["exec_s"] = round(self.last_exec_s, 6)
            row["gpu_energy_j"] = "" if e1 is None else round(e1 - self._e0, 3)
            row["wall_s"] = round(t1 - self._wall0, 6)
            row["gpu_energy_total_j"] = "" if e1 is None else round(e1 - self._energy0, 3)
            row["dt_s"] = round(dt, 6)
            self.now += dt
            self.rows.append(row)
            self._row = None
        return result

    # ------------------------------------------------------------- accounting
    def _account(self, out):
        reqs = [(r.req_id, r.num_computed_tokens, 0) for r in out.scheduled_new_reqs]
        c = out.scheduled_cached_reqs
        reqs += list(zip(c.req_ids, c.num_computed_tokens, c.num_output_tokens))

        row = dict.fromkeys(TRAFFIC_FIELDS, 0)
        row["step"] = self.step_idx
        row["t_start_s"] = round(self.now, 6)
        for rid, n_computed, n_out in reqs:
            n_sched = out.num_scheduled_tokens.get(rid, 0)
            if n_sched <= 0:
                continue
            row["n_reqs"] += 1
            if n_out == 0:
                row["prefill_tokens"] += n_sched
            else:
                row["decode_seqs"] += 1
            for g, ids in zip(self.groups, self.kvm.get_block_ids(rid)):
                ids = list(ids)
                live = self.tracker.read(rid, g.gid, ids)
                read, written = kv_step_bytes(g, n_computed, n_sched, len(ids), live)
                row[f"{g.cls}_read_bytes"] += read
                row[f"{g.cls}_write_bytes"] += written
                row[f"{g.cls}_live_blocks"] += live
                # (query token, attended token) pairs, summed over this group's
                # layers: the new tokens attend to the old ones and to each other.
                context = n_computed + (n_sched + 1) / 2
                if g.window:
                    context = min(context, g.window)
                row["attn_pairs"] += int(n_sched * context) * g.n_layers

        if row["n_reqs"]:
            row["weights_read_bytes"] = self.weights_bytes
        row["phase"] = ("empty" if not row["n_reqs"] else
                        "prefill" if not row["decode_seqs"] else
                        "decode" if not row["prefill_tokens"] else "mixed")
        cnt = self.tracker.counts
        row["new_blocks"] = sum(cnt[f"new_{g.gid}"] for g in self.groups)
        row["reread_blocks"] = sum(cnt[f"reread_{g.gid}"] for g in self.groups)
        row["evicted_cached_blocks"] = cnt["evicted_cached"]
        row["prefix_hit_blocks"] = self.prefix_hits
        row["kv_usage"] = round(self.pool.get_usage(), 5)
        row["n_running"] = len(self.sched.running)
        row["n_waiting"] = len(self.sched.waiting)
        return row

    # ------------------------------------------------------------- idle / end
    def idle_until(self, t):
        """Nothing is running: jump the clock to t and log the gap."""
        if t <= self.now:
            return
        row = dict.fromkeys(TRAFFIC_FIELDS, 0)
        row.update(step=-1, t_start_s=round(self.now, 6), dt_s=round(t - self.now, 6),
                   phase="idle", kv_usage=round(self.pool.get_usage(), 5), gpu_energy_j="",
                   wall_s="", gpu_energy_total_j="")
        self.rows.append(row)
        self.now = t

    def parked_block_ids(self):
        """Blocks nobody holds whose data is still in the prefix cache."""
        cached = self.pool.cached_block_hashes_by_block
        return [b.block_id for b in self.pool.blocks
                if b.ref_cnt == 0 and not b.is_null
                and (b.block_hash is not None or b.block_id in cached)]

    def close(self):
        self.tracker.close(self.now, self.parked_block_ids())

    def block_groups(self):
        """{block_id: group id} for blocks that hold KV data now (held or parked)."""
        parked = set(self.parked_block_ids())
        held = {b.block_id for b in self.pool.blocks if b.ref_cnt > 0 and not b.is_null}
        return {bid: st.gid for bid, st in self.tracker.blocks.items()
                if st.gid is not None and (bid in held or bid in parked)}


# ----------------------------------------------------------- worker-side helpers
def model_weight_tensors(worker):
    """[(name, address, nbytes)] of every parameter. Run through collective_rpc."""
    model = worker.model_runner.model
    return [(name, p.data_ptr(), p.numel() * p.element_size())
            for name, p in model.named_parameters()]


def model_dims(worker):
    """Sizes the power model needs for FLOP counts. Run through collective_rpc."""
    runner = worker.model_runner
    hf = runner.model_config.hf_config

    def cfg(name, default=0):
        for c in (hf, getattr(hf, "text_config", None)):
            if c is not None and getattr(c, name, None) is not None:
                return getattr(c, name)
        return default

    vocab = cfg("vocab_size")
    seen, n_params, embed_params = set(), 0, 0
    for _, p in runner.model.named_parameters():
        if p.data_ptr() in seen:      # tied weights
            continue
        seen.add(p.data_ptr())
        n_params += p.numel()
        if p.dim() == 2 and p.shape[0] == vocab:
            embed_params = max(embed_params, p.numel())
    heads = cfg("num_attention_heads")
    hidden = cfg("hidden_size")
    return {
        "n_params": n_params,
        "embed_params": embed_params,     # the output layer (tied with the embedding)
        "vocab_size": vocab,
        "hidden_size": hidden,
        "num_layers": cfg("num_hidden_layers"),
        "num_attention_heads": heads,
        "num_key_value_heads": cfg("num_key_value_heads", heads),
        "head_dim": cfg("head_dim", hidden // heads if heads else 0),
    }


def kv_layout(worker):
    """Address and layout of the KV backing buffer. Run through collective_rpc."""
    runner = worker.model_runner
    cfg = runner.kv_cache_config
    storage = runner.kv_caches[0].untyped_storage()
    layer_group, page_bytes = {}, {}
    for gid, g in enumerate(cfg.kv_cache_groups):
        for name in g.layer_names:
            layer_group[name] = gid
            page_bytes[name] = g.kv_cache_spec.page_size_bytes
    # Self-check: the formula must land where each attention layer's bound
    # tensor view really points (view[b] is block b's page).
    base = storage.data_ptr()
    checked, mismatches = 0, []
    ctx = runner.compilation_config.static_forward_context
    for t in cfg.kv_cache_tensors:
        for li, name in enumerate(t.layers):
            view = getattr(ctx.get(name), "kv_cache", None)
            if (not hasattr(view, "data_ptr") or view.dim() < 2
                    or view.shape[0] != cfg.num_blocks):
                continue
            for b in sorted({0, 1, cfg.num_blocks // 2, cfg.num_blocks - 1}):
                want = base + t.offset + li * t.layer_stride + b * t.block_stride
                got = view[b].data_ptr()
                size = view[b].numel() * view.element_size()
                checked += 1
                if got != want or size > page_bytes[name]:
                    mismatches.append((name, b, hex(want), hex(got), size))
    return {
        "base": base,
        "checked_pages": checked,
        "mismatches": mismatches[:8],
        "buffer_bytes": storage.nbytes(),
        "num_blocks": cfg.num_blocks,
        "tensors": [{"layers": list(t.layers), "offset": t.offset, "size": t.size,
                     "layer_stride": t.layer_stride, "block_stride": t.block_stride}
                    for t in cfg.kv_cache_tensors],
        "layer_group": layer_group,
        "page_bytes": page_bytes,
    }
