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


def test_placement_units(files, tmp_path):
    """A class placed piece by piece: every tensor whole on the layer of its piece, in model order of the names."""
    names = ["kv.model.layers.%d.self_attn.attn" % i for i in (0, 1, 2, 10)]       # layer 10 sorts after layer 2
    rows, addr = ["start_hex,end_hex,class,tensor_name", "7f0000000000,7f0000100000,weights,w0"], 0x7f0000100000
    for rep in range(2):                                                           # two address ranges per tensor, out of order
        for n in reversed(names):
            rows.append("%x,%x,local_kv,%s" % (addr, addr + 0x1000, n)); addr += 0x2000
    rows.append("%x,%x,global_kv,kv.model.layers.5.self_attn.attn" % (addr, addr + 0x1000))
    open(files["ranges.csv"], "w").write("\n".join(rows) + "\n")
    open(files["placement.csv"], "a").write("R,weights,0,*\nR,global_kv,0,1.0\n"
                                            "R,local_kv,0,0.25\nR,local_kv,2,0.5\nR,local_kv,3,0.25\n")
    units = tmp_path / "placement_units.csv"
    units.write_text("placement,class,unit,layer\nR,local_kv,0,2\nR,local_kv,1,0\nR,local_kv,2,3\nR,local_kv,3,2\n"
                     "X,local_kv,0,1\n")
    run(files, "--placement-id", "R", "--placement-units", str(units))
    want = {names[0]: "0 0 1 0", names[1]: "1 0 0 0", names[2]: "0 0 0 1", names[3]: "0 0 1 0"}
    seen = 0
    for l in read(files, "stack3d_placement.map").splitlines():
        x = l.split()
        if l.startswith("#"):
            continue
        if x[2] == "local_kv":
            name = [r for r in rows if r.split(",")[0] == x[0][2:]][0].split(",")[3]
            assert " ".join(x[3:]) == want[name], l
            seen += 1
        elif x[2] == "global_kv":
            assert x[3:] == ["1", "0", "0", "0"]                                   # not in the units file: its class shares
        elif x[2] == "weights":
            assert x[3:] == ["*"]
    assert seen == 8
    assert "-stack3d_placement_file stack3d_placement.map" in read(files, "stack3d.config")
    # refresh fractions still come from the class shares: local KV 0.25 / 0 / 0.5 / 0.25 of 2e9 B, global KV on layer 0
    run(files, "--placement-id", "R", "--placement-units", str(units), "--refresh", files["refresh.csv"],
        "--controller", "per-layer-relaxed", "--class-bytes", "weights=4e9,local_kv=2e9,global_kv=1e9", "--layer-capacity", "4e9")
    f = [float(l.split()[3]) for l in read(files, "stack3d_refresh.cfg").splitlines() if not l.startswith("#")]
    assert f == pytest.approx([1.5e9 / 4e9, 0.0, 1e9 / 4e9, 0.5e9 / 4e9])
    # a placement with no rows in the units file is written from its class shares, as without the option
    run(files, "--placement-id", "F", "--placement-units", str(units))
    assert all(l.split()[3:] == ["1", "0", "0", "0"] for l in read(files, "stack3d_placement.map").splitlines() if " local_kv " in l)
    # a spread piece (-1) falls back to the class shares
    units.write_text("placement,class,unit,layer\nR,local_kv,0,2\nR,local_kv,1,-1\nR,local_kv,2,3\nR,local_kv,3,2\n")
    run(files, "--placement-id", "R", "--placement-units", str(units))
    assert sum(l.split()[3:] == ["0.25", "0", "0.5", "0.25"] for l in read(files, "stack3d_placement.map").splitlines()) == 2
    for bad, msg in (("placement,class,unit,layer\nR,local_kv,0,2\nR,local_kv,1,0\nR,local_kv,2,3\n", "4 tensors"),          # a piece short
                     ("placement,class,unit,layer\nR,local_kv,0,2\nR,local_kv,1,0\nR,local_kv,2,3\nR,local_kv,3,3\n", "add up"),  # not placement.csv's shares
                     ("placement,class,unit,layer\nR,local_kv,0,2\nR,local_kv,0,0\n", "twice"),
                     ("placement,class,unit,layer\nR,local_kv,0,2\nR,local_kv,2,0\n", "numbered"),
                     ("placement,class,unit,layer\nR,local_kv,0,4\n", "out of range")):
        units.write_text(bad)
        with pytest.raises(prep.PrepError, match=msg):
            run(files, "--placement-id", "R", "--placement-units", str(units))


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


# collect_results energy model
def test_energy_model_eq5(tmp_path):
    import collect_results as cr
    log = tmp_path / "sim.log"
    lines = []
    for c in range(4):
        lines.append(f"DRAM[{c}]: 16 bks, busW=8 BL=4 CL=19, ")
        lines.append("tRRD=6 tCCD=1, tRCD=19 tRAS=45 tRP=19 tRC=50")
        lines.append(f"n_cmd=3106000 n_nop=1 n_act=1000 n_pre=1000 n_ref_event=0 n_req=10 "
                     f"n_rd=1000 n_rd_L2_A=0 n_write=0 n_wr_bk=0 bw_util=0.1")
        lines.append(f"STACK3D_REF ch={c} layer={c // 2} nbk=16 n_cmd=3106000 n_ref={100 * (c + 1)} "
                     f"ref_bank_busy=0 ref_wait=0 ref_blocked_cmds=0 n_rd=1000 n_rd_L2_A=0 "
                     f"n_wr=0 n_wr_WB=0 atom=32")
    lines.append("GPGPU-Sim: *** exit detected ***")
    log.write_text("\n".join(lines) + "\n")
    r = cr.parse_log(str(log), 2, "block")
    e = cr.dram_energy(r, 2, "block", 3106.0)
    p = cr.DEFAULT_ENERGY
    e_ref = p["idd5b_minus_idd3n_a"] * p["vdd"] * p["trfc_ns"] * 1e-9   # Eq 5, one REF
    assert e["ref"] == pytest.approx([(100 + 200) * e_ref, (300 + 400) * e_ref])
    assert e["time_s"] == pytest.approx([1e-3, 1e-3])                     # 3106000 cyc @ 3106 MHz
    assert e["bg"][0] == pytest.approx(2 * p["idd3n_a"] * p["vdd"] * 1e-3)
    assert e["act"][0] == pytest.approx(2 * 1000 * p["e_act_pre_j"])
    assert e["rw"][0] == pytest.approx(2 * 1000 * 32 * 8 * p["e_rw_per_bit_j"])
    assert r["bytes_layer"] == [2 * 1000 * 32, 2 * 1000 * 32]
