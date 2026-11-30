"""Tier-0 tests for run_trace.py: layer detection, planning, aggregation."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import collect_results as cr  # noqa: E402
import run_trace as rt  # noqa: E402


def make_trace(tmp_path, names, memcpy_before=()):
    """Header-only .traceg files; names[i] = kernel name (signature)."""
    d = tmp_path / "trace"
    d.mkdir()
    lines = []
    for i, n in enumerate(names):
        if i in memcpy_before:
            lines.append(f"MemcpyHtoD,0x{0x7f0000000000 + i * 4096:016x},4096")
        fn = f"kernel-{i + 1}.traceg"
        (d / fn).write_text(f"-kernel name = {n}\n-kernel id = {i + 1}\n"
                            f"-grid dim = (2,64,1)\n-block dim = (384,1,1)\n"
                            f"-accelsim tracer version = 6\n\n#BEGIN_TB\n")
        lines.append(fn)
    (d / "kernelslist.g").write_text("\n".join(lines) + "\n")
    return str(d)


LAYER = ["qkv", "rope", "kvw", "attn", "oproj", "gateup", "act", "down"]


def test_detect_layers_basic():
    sigs = ["emb"] + LAYER * 26 + ["norm", "lmhead", "sample"]
    lay = rt.detect_layers(sigs)
    assert lay == {"period": 8, "offset": 1, "repeats": 26}


def test_detect_layers_none():
    assert rt.detect_layers(list("abcdefg")) is None


def test_detect_prefers_coverage_then_small_period():
    # 'ab' repeated is also 'abab' repeated: smallest period wins at equal coverage
    assert rt.detect_layers(list("abababab"))["period"] == 2


def test_plan_layer_simulation(tmp_path):
    names = ["emb"] + LAYER * 6 + ["lmhead"]
    d = make_trace(tmp_path, names, memcpy_before=(0, 9))
    segs, info = rt.plan(d, layer_sim=True)
    assert info["period"] == 8 and info["repeats"] == 6
    by = {s.name: s for s in segs}
    assert set(by) == {"prologue", "layer_class0", "epilogue"}
    assert by["layer_class0"].weight == 6 and len(by["layer_class0"].kernels()) == 8
    assert by["prologue"].weight == 1 and by["epilogue"].weight == 1
    # every memcpy is simulated exactly once (the one inside a skipped layer moves forward)
    n_memcpy = sum(1 for s in segs for c in s.cmds if c[0] == "memcpy")
    assert n_memcpy == 2


def test_plan_layer_classes_and_parallel(tmp_path):
    d = make_trace(tmp_path, LAYER * 4)
    segs, info = rt.plan(d, layer_sim=True, layer_classes=2, parallel=True)
    assert len(segs) == 2 * len(LAYER)
    assert all(s.weight == 2 and len(s.kernels()) == 1 for s in segs)
    odd = tmp_path / "odd"
    odd.mkdir()
    with pytest.raises(SystemExit):  # 3 layers cannot be split into 2 alternating classes
        rt.plan(make_trace(odd, LAYER * 3), layer_sim=True, layer_classes=2)


def test_plan_parallel_keeps_every_kernel_once(tmp_path):
    names = [f"k{i}" for i in range(7)]
    d = make_trace(tmp_path, names, memcpy_before=(0, 3))
    segs, _ = rt.plan(d, parallel=True)
    assert [s.kernels()[0] for s in segs] == [f"kernel-{i + 1}.traceg" for i in range(7)]
    assert sum(1 for s in segs for c in s.cmds if c[0] == "memcpy") == 2
    assert segs[3].cmds[0][0] == "memcpy"  # memcpy travels with the kernel after it


def fake_result(cycles, n_rd, n_ref, ch=2):
    return {"finished": True, "tot_cycles": cycles, "kernels": [("k", cycles)],
            "placement": (10, 5, 128),
            "dram": {c: {"nbk": 16, "busW": 8, "BL": 4, "n_cmd": cycles, "n_nop": 0,
                         "n_act": 3, "n_pre": 3, "n_ref": n_ref, "n_req": n_rd, "n_rd": n_rd,
                         "n_rd_L2_A": 0, "n_write": 1, "n_wr_bk": 0} for c in range(ch)},
            "ref": {c: {"ch": c, "layer": c // 1, "nbk": 16, "atom": 32, "n_cmd": cycles,
                        "n_ref": n_ref, "ref_bank_busy": 7 * n_ref, "ref_wait": 1,
                        "ref_blocked_cmds": 2, "n_rd": n_rd, "n_rd_L2_A": 0, "n_wr": 1,
                        "n_wr_WB": 0} for c in range(ch)}}


def test_aggregate_and_log_roundtrip(tmp_path):
    agg = rt.aggregate([(1, fake_result(100, 10, 2)), (13, fake_result(1000, 50, 20))])
    assert agg["tot_cycles"] == 100 + 13 * 1000
    assert agg["dram"][0]["n_rd"] == 10 + 13 * 50
    assert agg["ref"][1]["n_ref"] == 2 + 13 * 20
    assert agg["placement"] == (10 + 130, 5 + 65, 128)
    log = tmp_path / "aggregate.log"
    rt.write_aggregate_log(str(log), agg, "test")
    r = cr.parse_log(str(log), 2, "block")
    assert r["finished"] and r["tot_cycles"] == agg["tot_cycles"]
    assert r["dram"][0]["n_rd"] == agg["dram"][0]["n_rd"]
    assert r["ref"][1]["ref_bank_busy"] == agg["ref"][1]["ref_bank_busy"]
    assert r["placement"] == agg["placement"]
    assert sum(c for _, c in r["kernels"]) == agg["tot_cycles"]


def test_compare():
    seq = rt.aggregate([(1, fake_result(1000, 100, 10))])
    par = rt.aggregate([(1, fake_result(505, 52, 5)), (1, fake_result(505, 50, 5))])
    c = rt.compare(seq, par)
    assert c["cycles_rel_err"] == pytest.approx(0.01)
    assert c["n_ref_rel_err"] == pytest.approx(0.0)
