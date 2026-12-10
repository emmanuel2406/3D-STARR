"""Tier-0 tests for stack3d/workload (pytest; no vLLM, no GPU)."""
import csv
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "workload"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import kv_ranges  # noqa: E402
import sessions as sess  # noqa: E402
from kv_tracker import BlockTracker, GroupInfo  # noqa: E402

LOCAL = GroupInfo(gid=0, cls="local_kv", n_layers=13, block_tokens=16,
                  block_bytes=13 * 65536, window=4096)
GLOBAL = GroupInfo(gid=1, cls="global_kv", n_layers=13, block_tokens=16,
                   block_bytes=13 * 65536)


# ------------------------------------------------------------------ sessions
def test_generate_is_deterministic_and_fits_context(tmp_path):
    kw = dict(seed=3, rate=1.0, duration=30, think="agent", max_context=2048)
    a, b = sess.generate(**kw), sess.generate(**kw)
    assert a == b and len(a) > 5
    assert a != sess.generate(**dict(kw, seed=4))
    for s in a:
        assert s.turns and s.total_tokens() <= 2048
        assert s.turns[0].think_s == 0.0
        assert all(0.01 <= t.think_s <= 2 for t in s.turns[1:])
    assert [s.start_s for s in a] == sorted(s.start_s for s in a)
    path = tmp_path / "w.jsonl"
    sess.write_jsonl(a, path)
    assert sess.read_jsonl(path) == a


def test_generate_n_sessions_at_time_zero():
    s = sess.generate(n_sessions=4, think="none", mean_turns=1)
    assert len(s) == 4 and all(x.start_s == 0 and len(x.turns) == 1 for x in s)


def test_session_tokens_share_prefix_material():
    s = sess.generate(n_sessions=1, mean_turns=5, seed=1)[0]
    vocab = list(range(1000, 2000))
    a, b = sess.session_tokens(s, vocab), sess.session_tokens(s, vocab)
    assert a == b
    assert [len(x) for x in a] == [t.user_tokens for t in s.turns]


def test_lengths_csv(tmp_path):
    p = tmp_path / "len.csv"
    p.write_text("user_tokens,output_tokens\n10,20\n30,40\n")
    rows = sess.read_lengths_csv(p)
    s = sess.generate(n_sessions=20, lengths=rows, seed=0)
    assert {(t.user_tokens, t.output_tokens) for x in s for t in x.turns} <= {(10, 20), (30, 40)}


@pytest.mark.parametrize("kw", [dict(), dict(rate=0, duration=5), dict(n_sessions=1, think="bogus:1"),
                                dict(n_sessions=1, mean_turns=0.5)])
def test_generate_rejects_bad_input(kw):
    with pytest.raises(sess.WorkloadError):
        sess.generate(**kw)


def test_think_presets():
    import random
    rng = random.Random(0)
    assert sess.make_sampler("none")(rng) == 0
    xs = [sess.make_sampler("human-mild")(rng) for _ in range(2000)]
    assert 4.5 < sum(xs) / len(xs) < 5.5 and min(xs) >= 0


# ------------------------------------------------------------------- tracker
def tracker():
    return BlockTracker([LOCAL, GLOBAL], null_block_id=0)


def test_active_reads_make_no_idle_rows():
    t = tracker()
    for step in range(5):
        t.begin_step(step, step * 0.02)
        if step == 0:
            for b in (1, 2, 3):
                t.on_alloc(b)
        assert t.read("r", 1, [1, 2, 3]) == 3
    assert t.idle_rows() == []
    assert t.counts["live_1"] == 3 and t.counts["new_1"] == 0


def test_null_block_is_ignored():
    t = tracker()
    t.begin_step(0, 0.0)
    t.on_alloc(5)
    assert t.read("r", 0, [0, 0, 5]) == 1


def test_reread_after_gap_is_one_grouped_row():
    t = tracker()
    t.begin_step(0, 0.0)
    for b in (1, 2):
        t.on_alloc(b)
    t.read("turn0", 1, [1, 2])
    t.begin_step(1, 0.5)          # some other request runs; blocks 1, 2 sit parked
    t.on_alloc(9)
    t.read("other", 1, [9])
    t.begin_step(2, 3.0)          # the next turn hits the prefix cache
    t.read("turn1", 1, [1, 2])
    rows = t.idle_rows()
    assert len(rows) == 1
    r = rows[0]
    assert (r["n_blocks"], r["ended_by"], r["class"]) == (2, "reread", "global_kv")
    assert r["idle_s"] == pytest.approx(3.0) and r["bytes"] == 2 * GLOBAL.block_bytes
    assert (r["req_id"], r["prev_req_id"]) == ("turn1", "turn0")
    assert t.counts["reread_1"] == 2


def test_evicted_only_counts_cached_data():
    t = tracker()
    t.begin_step(0, 0.0)
    t.on_alloc(1)
    t.on_alloc(2)
    t.read("a", 0, [1])
    t.read("a", 1, [2])
    t.begin_step(1, 1.0)
    t.begin_step(2, 4.0)
    t.on_evict(1, was_cached=True)    # still in the prefix cache: an idle period ends
    t.on_alloc(1)
    t.on_evict(2, was_cached=False)   # freed without a hash: the data was already dead
    t.on_alloc(2)
    t.read("b", 1, [1, 2])            # new data, new owner group
    rows = t.idle_rows()
    assert [(r["ended_by"], r["class"], r["idle_s"]) for r in rows] == [("evicted", "local_kv", 4.0)]
    assert t.counts["evicted_cached"] == 1 and t.counts["new_1"] == 2


def test_shared_prefix_in_one_step_is_read_once():
    t = tracker()
    t.begin_step(0, 0.0)
    t.on_alloc(1)
    t.read("a", 1, [1])
    t.begin_step(1, 0.1)
    t.begin_step(2, 0.2)
    t.read("a", 1, [1])
    t.read("b", 1, [1])               # second holder of the same block, same step
    assert sum(r["n_blocks"] for r in t.idle_rows()) == 1


def test_close_reports_parked_blocks():
    t = tracker()
    t.begin_step(0, 0.0)
    t.on_alloc(1)
    t.on_alloc(2)
    t.read("a", 0, [1, 2])
    t.close(10.0, parked_block_ids=[1, 7])   # 7 was never seen: ignored
    rows = t.idle_rows()
    assert [(r["ended_by"], r["n_blocks"], r["idle_s"]) for r in rows] == [("end", 1, 10.0)]


def test_steps_must_increase():
    t = tracker()
    t.begin_step(0, 0.0)
    with pytest.raises(AssertionError):
        t.begin_step(0, 1.0)


# -------------------------------------------------------------------- ranges
def test_weight_ranges_merge_tied_tensors():
    rows = kv_ranges.weight_ranges([("emb", 0x1000, 0x100), ("lm_head", 0x1000, 0x100),
                                    ("w", 0x2000, 0x80), ("empty", 0x3000, 0)])
    assert rows == [(0x1000, 0x1100, "weights", "emb"), (0x2000, 0x2080, "weights", "w")]


# Two groups overlaying one buffer, as vLLM lays out Gemma: 2 layer slots,
# 4 blocks, 0x100-byte pages, layer-outermost.
KV_TENSORS = [
    {"layers": ["L0", "L2"], "offset": 0, "layer_stride": 0x400, "block_stride": 0x100},
    {"layers": ["L1", "L3"], "offset": 0, "layer_stride": 0x400, "block_stride": 0x100},
]
KV_ARGS = dict(
    page_bytes={n: 0x100 for n in ("L0", "L1", "L2", "L3")},
    layer_group={"L0": 0, "L2": 0, "L1": 1, "L3": 1},
    group_cls={0: "local_kv", 1: "global_kv"},
    num_blocks=4,
)


def test_kv_ranges_class_follows_block_owner():
    rows = kv_ranges.kv_ranges(0x10000, KV_TENSORS, block_group={1: 0, 2: 1}, **KV_ARGS)
    assert rows == [
        (0x10000, 0x10100, "other", "kv.free"),
        (0x10100, 0x10200, "local_kv", "kv.L0"),
        (0x10200, 0x10300, "global_kv", "kv.L1"),
        (0x10300, 0x10500, "other", "kv.free"),      # block 3 of slot 0 + block 0 of slot 1
        (0x10500, 0x10600, "local_kv", "kv.L2"),
        (0x10600, 0x10700, "global_kv", "kv.L3"),
        (0x10700, 0x10800, "other", "kv.free"),
    ]
    by_cls = kv_ranges.class_bytes(rows)
    assert by_cls == {"weights": 0, "local_kv": 0x200, "global_kv": 0x200, "other": 0x400}


def test_kv_ranges_adjacent_blocks_merge():
    rows = kv_ranges.kv_ranges(0, KV_TENSORS, block_group={0: 1, 1: 1, 2: 1, 3: 1}, **KV_ARGS)
    assert rows == [(0, 0x400, "global_kv", "kv.L1"), (0x400, 0x800, "global_kv", "kv.L3")]


def test_ranges_csv_is_accepted_by_stack3d_prep(tmp_path):
    import stack3d_prep as prep
    rows = kv_ranges.weight_ranges([("w", 0x7F0000000000, 0x1000)])
    rows += kv_ranges.kv_ranges(0x7F0000100000, KV_TENSORS, block_group={1: 0, 2: 1}, **KV_ARGS)
    path = tmp_path / "ranges.csv"
    kv_ranges.write_ranges_csv(rows, path)
    with open(path) as f:
        got = list(csv.DictReader(f))
    assert got[0] == {"start_hex": "7f0000000000", "end_hex": "7f0000001000",
                      "class": "weights", "tensor_name": "w"}
    parsed = prep.read_ranges(str(path))
    assert len(parsed) == len(got)


def test_write_ranges_rejects_overlap(tmp_path):
    with pytest.raises(kv_ranges.RangeError):
        kv_ranges.write_ranges_csv([(0, 0x100, "weights", "a"), (0x80, 0x180, "other", "b")],
                                   tmp_path / "r.csv")


# ------------------------------------------------------- trace_decode lead-in
def test_lead_in_plan_prefills_in_one_step_by_default():
    import trace_decode as td
    # batch 16 x 4096 tokens does not fit vLLM's default 8192-token step: raise the budget
    budget, n_out = td.lead_in_plan(16, 4096, warmup=3)
    assert budget == 16 * 4096
    # every sequence is still running after the lead-in and the traced step
    assert n_out >= 3 + 1 + 1
    # small jobs keep vLLM's default budget
    assert td.lead_in_plan(1, 512, warmup=3)[0] == 8192


def test_lead_in_plan_staggered_prefill_keeps_early_sequences_alive():
    import trace_decode as td
    batch, context, warmup, budget = 16, 4096, 3, 8192
    _, n_out = td.lead_in_plan(batch, context, warmup, max_batched_tokens=budget)
    # The first sequence starts decoding after its own prefill step and must still be
    # decoding when the last sequence has prefilled, through the warm-up and the
    # traced step.
    prefill_steps = -(-batch * context // budget)
    assert n_out >= prefill_steps + warmup + 1


# ------------------------------------------------- KV bytes per step (engine_tap)
def _gemma_groups():
    # Gemma 2 2B in bf16 on vLLM: 13 local + 13 global layers, 16-token blocks,
    # 53,248 B of KV per token in each group (from step.json of the A100 traces).
    import engine_tap as et
    kw = dict(n_layers=13, block_tokens=16, block_bytes=851968)
    return (GroupInfo(gid=0, cls="local_kv", window=4096, reads=et.kv_reads(4096, 8, 4), **kw),
            GroupInfo(gid=1, cls="global_kv", window=0, reads=et.kv_reads(0, 8, 4), **kw))


def test_kv_reads_rule():
    import engine_tap as et
    assert et.kv_reads(4096, 8, 4) == 2      # Gemma 2 2B sliding-window layers
    assert et.kv_reads(512, 4, 1) == 4       # Gemma 3 270M sliding-window layers
    assert et.kv_reads(0, 8, 4) == 1         # global layers: heads folded, KV read once
    assert et.kv_reads(512, 8, 8) == 1       # no grouped-query sharing
    assert et.kv_reads(512, 8, 0) == 1       # spec without a head count


def test_kv_reads_per_class_rejects_mixed_counts():
    import engine_tap as et
    kw = dict(n_layers=3, block_tokens=16, block_bytes=49152)
    g = [GroupInfo(gid=0, cls="local_kv", window=512, reads=4, **kw),
         GroupInfo(gid=1, cls="global_kv", reads=1, **kw)]
    assert et.kv_reads_per_class(g) == {"local_kv": 4, "global_kv": 1}
    with pytest.raises(RuntimeError):
        et.kv_reads_per_class(g + [GroupInfo(gid=2, cls="local_kv", window=512, reads=2, **kw)])


def test_kv_step_bytes_match_the_gemma3_trace():
    # Gemma 3 270M, batch 1, context 2048 (starr-traces:/trace_gemma3_270m_b1_c2048, check.json):
    # 5 sliding-window groups (window 512) + 1 global group, 3 layers each, 3,072 B of KV
    # per token per group. Traced step: 2,051 tokens computed + 1 new = 129 blocks; each
    # local group holds 33 live blocks, the other 96 are null.
    import engine_tap as et
    kw = dict(n_layers=3, block_tokens=16, block_bytes=49152)
    local = GroupInfo(gid=0, cls="local_kv", window=512, reads=et.kv_reads(512, 4, 1), **kw)
    glob = GroupInfo(gid=5, cls="global_kv", reads=et.kv_reads(0, 4, 1), **kw)
    r_local, w_local = et.kv_step_bytes(local, 2051, 1, 129, 33)
    r_glob, w_glob = et.kv_step_bytes(glob, 2051, 1, 129, 129)
    assert (5 * r_local, 5 * w_local) == (31_703_040, 15_360)
    assert (r_glob, w_glob) == (6_303_744, 3_072)


@pytest.mark.parametrize("batch,n_computed,blocks,local_read,global_read,written", [
    # measured with check_trace.py on the two A100 decode-step traces
    (1, 515, 33, 54_951_936, 27_475_968, 53_248),             # batch 1, context 512
    (16, 4099, 257, 6_986_137_600, 3_493_068_800, 851_968),   # batch 16, context 4096
])
def test_kv_step_bytes_match_the_traced_decode_steps(batch, n_computed, blocks, local_read,
                                                     global_read, written):
    import engine_tap as et
    local, glob = _gemma_groups()
    for g, want in ((local, local_read), (glob, global_read)):
        r, w = et.kv_step_bytes(g, n_computed, 1, blocks, blocks)
        assert (batch * r, batch * w) == (want, written)


def test_kv_step_bytes_dropped_window_blocks_are_not_read():
    import engine_tap as et
    local, glob = _gemma_groups()
    # 8,000 tokens so far + 1 new: 501 blocks, of which the sliding-window group
    # has dropped the first 244 (null blocks stay in its list).
    r_local, _ = et.kv_step_bytes(local, 8000, 1, 501, 257)
    r_glob, _ = et.kv_step_bytes(glob, 8000, 1, 501, 501)
    assert r_glob == 8001 * 53248
    assert r_local == 2 * (8001 - 244 * 16) * 53248
    # same answer if the block list simply got shorter instead of holding nulls
    assert et.kv_step_bytes(local, 8000, 1, 257, 257)[0] <= 2 * 257 * 16 * 53248
    # a prefill chunk reads back what it writes
    assert et.kv_step_bytes(glob, 0, 512, 32, 32) == (512 * 53248, 512 * 53248)
