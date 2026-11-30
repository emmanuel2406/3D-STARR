"""Tier-0 tests for stack3d_prep.py and collect_results.py (pytest)."""
import os
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import stack3d_prep as prep  # noqa: E402

A100_CFG = "-gpgpu_n_mem 40\n-gpgpu_clock_domains 1410:1410:1410:1512\n"
H200_CFG = "-gpgpu_n_mem 48\n#-gpgpu_clock_domains 1:1:1:1\n-gpgpu_clock_domains 1980:3960:3960:3106\n"

RANGES = textwrap.dedent("""\
    start_hex,end_hex,class,tensor_name
    7f0000000000,7f0000100000,weights,w0
    7f0000100000,7f0000180000,local_kv,kv_local
    7f0000200000,7f0000280000,global_kv,kv_global
    7f0000300000,7f0000300400,other,act
    """)

PLACEMENT = textwrap.dedent("""\
    placement,class,layer,share
    A,weights,0,*
    A,local_kv,0,*
    A,global_kv,0,*
    F,weights,0,0.25
    F,weights,1,0.25
    F,weights,2,0.25
    F,weights,3,0.25
    F,local_kv,0,1.0
    F,global_kv,0,0.5
    F,global_kv,1,0.5
    """)

REFRESH = textwrap.dedent("""\
    controller,layer,trefi_strong_ns,trefi_relaxed_ns
    stack-wide,0,1950,1950
    stack-wide,1,1950,1950
    stack-wide,2,1950,1950
    stack-wide,3,1950,1950
    per-layer-relaxed,0,1950,3900
    per-layer-relaxed,1,3900,3900
    per-layer-relaxed,2,3900,3900
    per-layer-relaxed,3,3900,3900
    per-layer,0,1950,3900
    per-layer,1,3900,3900
    per-layer,2,3900,3900
    per-layer,3,3900,3900
    """)


@pytest.fixture
def files(tmp_path):
    d = {}
    for name, text in [("a100.config", A100_CFG), ("h200.config", H200_CFG),
                       ("ranges.csv", RANGES), ("placement.csv", PLACEMENT),
                       ("refresh.csv", REFRESH)]:
        p = tmp_path / name
        p.write_text(text)
        d[name] = str(p)
    d["out"] = str(tmp_path / "out")
    return d


def run(files, *extra, cfg="h200.config"):
    args = ["--gpgpusim-config", files[cfg], "--ranges", files["ranges.csv"],
            "--placement", files["placement.csv"], "--out", files["out"], *extra]
    return prep.main(args)


def read(files, name):
    return open(os.path.join(files["out"], name)).read()


# P1
def test_ns_to_cycles(files):
    assert prep.dram_mhz(files["a100.config"]) == 1512
    assert prep.dram_mhz(files["h200.config"]) == 3106  # commented line ignored
    assert prep.ns_to_cycles(3900, 1512) == 5897
    assert prep.ns_to_cycles(3900, 3106) == 12113
    assert prep.ns_to_cycles(280, 3106) == 870


# P2
def test_relaxed_fraction_placement_F(files):
    run(files, "--placement-id", "F", "--refresh", files["refresh.csv"],
        "--controller", "per-layer-relaxed",
        "--class-bytes", "weights=4e9,local_kv=1e9,global_kv=2e9",
        "--layer-capacity", "4e9")
    cfg = [l.split() for l in read(files, "stack3d_refresh.cfg").splitlines()
           if not l.startswith("#")]
    f = [float(x[3]) for x in cfg]
    # layer 0: local 1e9 + global 1e9 relaxed; layer 1: global 1e9
    assert f == pytest.approx([2e9 / 4e9, 1e9 / 4e9, 0.0, 0.0])
    assert cfg[0][1:3] == ["6057", "12113"]  # 1950 ns, 3900 ns at 3106 MHz


def test_unused_rows_relaxed(files):
    run(files, "--placement-id", "F", "--refresh", files["refresh.csv"],
        "--controller", "per-layer-relaxed",
        "--class-bytes", "weights=4e9,local_kv=1e9,global_kv=2e9",
        "--layer-capacity", "4e9", "--unused-rows", "relaxed")
    f = [float(l.split()[3]) for l in read(files, "stack3d_refresh.cfg").splitlines()
         if not l.startswith("#")]
    # layer 0 used = 1e9 (weights) + 2e9 relaxed -> 1e9 unused -> (2e9+1e9)/4e9
    assert f[0] == pytest.approx(0.75)
    assert f[2] == pytest.approx(3e9 / 4e9)


# P3
def test_controller_without_relaxed(files):
    run(files, "--placement-id", "F", "--refresh", files["refresh.csv"],
        "--controller", "per-layer", "--class-bytes", "local_kv=1e9",
        "--layer-capacity", "4e9")
    for l in read(files, "stack3d_refresh.cfg").splitlines():
        if not l.startswith("#"):
            x = l.split()
            assert x[1] == x[2]


# P4
@pytest.mark.parametrize("mutate, msg", [
    (lambda d: open(d["ranges.csv"], "a").write("7f00000ff000,7f0000101000,weights,ov\n"), "overlap"),
    (lambda d: open(d["placement.csv"], "a").write("F,weights,0,0.5\n"), "sum to"),
    (lambda d: open(d["refresh.csv"], "a").write("stack-wide,0,1950,1950\n"), "repeated"),
])
def test_bad_inputs(files, mutate, msg):
    mutate(files)
    with pytest.raises(prep.PrepError, match=msg):
        run(files, "--placement-id", "F", "--refresh", files["refresh.csv"],
            "--controller", "stack-wide", "--class-bytes", "weights=1e9",
            "--layer-capacity", "4e9")


def test_relaxed_below_strong(files):
    open(files["refresh.csv"], "a").write("bad,0,3900,1950\n")
    with pytest.raises(prep.PrepError, match="trefi_strong <= trefi_relaxed"):
        prep.read_refresh(files["refresh.csv"], "bad", 4)


def test_layers_must_divide_channels(files):
    with pytest.raises(prep.PrepError, match="divisible"):
        run(files, "--placement-id", "F", "--n-layers", "7")


def test_capacity_overflow(files):
    with pytest.raises(prep.PrepError, match="capacity"):
        run(files, "--placement-id", "F", "--refresh", files["refresh.csv"],
            "--controller", "stack-wide", "--class-bytes", "local_kv=5e9",
            "--layer-capacity", "4e9")


# P5
def test_placement_A_is_identity(files):
    run(files, "--placement-id", "A")
    lines = [l for l in read(files, "stack3d_placement.map").splitlines() if not l.startswith("#")]
    assert lines and all(l.endswith("*") for l in lines)
    conf = read(files, "stack3d.config")
    assert "-stack3d_placement_file" not in conf
    assert "-stack3d_refresh_mode 0" in conf


def test_placement_map_shares(files):
    run(files, "--placement-id", "F", "--h100-overrides")
    lines = [l.split() for l in read(files, "stack3d_placement.map").splitlines()
             if not l.startswith("#")]
    by_cls = {l[2]: l[3:] for l in lines}
    assert by_cls["weights"] == ["0.25"] * 4
    assert by_cls["local_kv"] == ["1", "0", "0", "0"]
    assert by_cls["other"] == ["*"]
    conf = read(files, "stack3d.config")
    assert "-gpgpu_simple_dram_model 0" in conf and "-gpgpu_n_chiplet_partition 1" in conf
