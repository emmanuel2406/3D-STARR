"""Step 6 against steps 4, 5 and 9 (pytest).

A synthetic serving run (sample_run.py, step 4a format) goes through the power model (step 5) into the controller,
and the controller's stack3d files go back into power_model.py and stack3d_prep.py unchanged:
  - the controller's view of the run equals the power model's own outputs
  - for every placement + controller, power_model.py fed the exported files gives the same DRAM power per die as the
    controller, and stack3d_prep.py accepts them and gets the same relaxed-row fractions and refresh intervals
"""
import csv
import json
import os
import subprocess
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for p in (HERE, os.path.join(REPO, "stack3d", "controller"), os.path.join(REPO, "stack3d", "power"), os.path.join(REPO, "stack3d", "tools")):
    sys.path.insert(0, p)
import controller as C  # noqa: E402
import from_run  # noqa: E402
import power_model as pm  # noqa: E402
import sample_run  # noqa: E402

NETS = os.path.join(HERE, "..", "data", "nets")
LOGIC = os.path.join(REPO, "stack3d", "power", "logic_params_a100.json")
PY = sys.executable


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    return sample_run.make_run(str(tmp_path_factory.mktemp("run")), sessions=6, turns=3, think_s=3.0)


def sh(*args):
    r = subprocess.run([PY] + [str(a) for a in args], capture_output=True, text=True, cwd=REPO)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def run_with_idle(tmp_path_factory):                                    # 2 users, long think time: the GPU really goes idle
    return sample_run.make_run(str(tmp_path_factory.mktemp("run_idle")), sessions=2, turns=3, think_s=6.0, stagger_s=0.5)


@pytest.mark.parametrize("which", ["run_dir", "run_with_idle"])
def test_controller_sees_the_same_power_as_the_power_model(which, request, tmp_path):
    run_dir = request.getfixturevalue(which)
    run = from_run.Run(run_dir, LOGIC)
    if which == "run_with_idle":
        assert {"idle", "decode", "prefill"} <= set(run.power.phases)
    sh("stack3d/power/power_model.py", "run", "--run-dir", run_dir, "--out", tmp_path, "--params", LOGIC, "--n-layers", 4)
    steady = {r["phase"]: r for r in read(tmp_path / "power_steady.csv")}
    ref = pm.refresh_power(run.params["stack"], run.params["dram"], {l: (3900.0, 3900.0) for l in range(4)}, [0.0] * 4)
    assert set(run.power.phases) == set(steady)
    for name, ph in run.power.phases.items():
        s = steady[name]
        assert abs(ph["compute_W"] - float(s["P_compute_W"])) < 1e-3 and abs(ph["sram_W"] - float(s["P_sram_W"])) < 1e-3
        case = C.Case(name, ph["compute_W"], ph["sram_W"], run.power.bg_w, ph["class_W"])
        dram = case.dram(C.even_shares(4), 4) + np.array(ref)                 # interleaved data, 3.9 us everywhere: power_model's defaults
        assert np.abs(dram - [float(s["P_dram_L%d_W" % l]) for l in range(4)]).max() < 1e-3, name
    trace = read(tmp_path / "power_trace.csv")
    assert len(trace) == len(run.power.bins["t_s"])
    b = run.power.bins
    for i, row in enumerate(trace):                                    # power_model's bins average over the full width ...
        f = b["seconds"][i] / run.power.bin_s                            # ... the controller's last bin lasts only as long as the run
        cw = sum(b["class_W"][c][i] for c in C.CLASSES)
        assert abs(float(row["P_dram_L0_W"]) - f * (run.power.bg_w + cw / 4 + ref[0])) < 1e-3
        assert abs(float(row["P_compute_W"]) - f * b["compute_W"][i]) < 1e-3
    assert 0 < b["seconds"][-1] <= run.power.bin_s and all(x == run.power.bin_s for x in b["seconds"][:-1])
    end = max(r["t_start_s"] + r["dt_s"] for r in run.power.rows)
    assert abs(sum(b["seconds"]) - end) < 1e-9                          # the loop covers exactly the run


def test_data_description_from_the_run(run_dir):
    rows, meta = pm.load_run(run_dir)
    idle = from_run.read_idle(run_dir)
    T = from_run.traffic_from_run(rows, meta, idle)
    peak = pm.peak_class_bytes(rows, meta)
    for c in C.CLASSES:
        assert abs(T[c]["stored_GB"] * 1e9 - peak[c]) < 1 and abs(sum(s for _, s in T[c]["idle"]) - 1) < 1e-9
    assert abs(T["weights"]["bytes_per_step_GB"] * 1e9 - sample_run.WEIGHTS_BYTES) < 1
    # the long gaps are exactly the rereads after think time, by bytes
    for c in ("local_kv", "global_kv"):
        reread = sum(float(r["bytes"]) for r in idle if r["class"] == c and r["ended_by"] == "reread")
        live = sum(r["%s_live_blocks" % c] * sample_run.BLOCK_BYTES for r in rows if r["phase"] != "idle" and r["dt_s"] > 0)
        long_share = sum(s for g, s in T[c]["idle"] if g > 1.0)
        assert reread > 0 and abs(long_share - reread / live) < 1e-9
        assert all(abs(g - 3.0) < 0.3 for g, s in T[c]["idle"] if g > 1.0)      # think time 3 s (+ the step that ends it)


@pytest.mark.parametrize("tag,phase,SCALE,sim", [("N12_kz3_h10000", "decode", 1.2, False), ("N04_kz10_h10000", "all", 2.0, True),
                                                  ("N12_kz3_h10000", "decode", 2.0, False)])
def test_exported_files_round_trip_through_power_model_and_prep(run_dir, tmp_path, tag, phase, SCALE, sim):
    out = tmp_path / "c"
    hot = tmp_path / "hot.json"                                          # the A100 calibration with the compute block scaled up
    logic = json.load(open(LOGIC)); logic["compute"]["active_w"] *= SCALE
    json.dump(logic, open(hot, "w"))
    cfg = tmp_path / "h200.config"; cfg.write_text("-gpgpu_n_mem 48\n-gpgpu_clock_domains 1980:3960:3960:3106\n")
    simarg = ["--gpgpusim-config", cfg] if sim else []                 # channels per die from the simulator: 48 / 4 dies = 12
    sh("stack3d/controller/controller.py", "steady", "--net", NETS, "--only", "^%s.npz" % tag, "--run-dir", run_dir,
       "--power-params", hot, "--phases", phase, "--out", out, "--stack3d", *simarg)
    d = out / "stack3d" / tag / phase
    info = json.load(open(d / "args.json"))
    assert len(info["configs"]) == len(C.PLACEMENTS) * len(C.CONTROLLERS)
    assert info["channels_per_layer"] == (48 // info["n_layers"] if sim else 8)
    rng = tmp_path / "ranges.csv"
    rng.write_text("start_hex,end_hex,class,tensor_name\n7f0000000000,7f0000100000,weights,w\n7f0000100000,7f0000180000,local_kv,l\n7f0000200000,7f0000280000,global_kv,g\n")
    layer_rows = read(out / "refresh_per_layer.csv")
    saw_refresh_change = False
    for cid, c in info["configs"].items():
        po = tmp_path / ("pm_" + cid.replace("+", "_"))
        sh("stack3d/power/power_model.py", "run", "--run-dir", run_dir, "--out", po, "--params", hot, "--n-layers", info["n_layers"],
           "--placement", d / "placement.csv", "--placement-id", cid, "--refresh", d / "refresh_per_layer.csv", "--controller", cid,
           "--class-bytes", c["class_bytes"], *simarg)
        row = [r for r in read(po / "power_steady.csv") if r["phase"] == phase][0]
        mine = np.array(c["dram_W_per_layer_without_refresh"]) + np.array(c["refresh_W_per_layer"])
        theirs = np.array([float(row["P_dram_L%d_W" % l]) for l in range(info["n_layers"])])
        summ = json.load(open(po / "power_summary.json"))
        if not c["refresh_keeps_up"]:                                  # tREFI < tRFC somewhere: Eq 5 uncapped in power_model
            assert (theirs > mine + 1e-6).any(); continue
        assert np.abs(mine - theirs).max() < 2e-3, (cid, mine, theirs)
        assert np.allclose(summ["refresh_w_per_die"], c["refresh_W_per_layer"], rtol=1e-5, atol=1e-6), cid
        saw_refresh_change |= len(set(np.round(c["refresh_W_per_layer"], 6))) > 1
        pr = tmp_path / ("prep_" + cid.replace("+", "_"))
        sh("stack3d/tools/stack3d_prep.py", "--gpgpusim-config", cfg, "--ranges", rng, "--placement", d / "placement.csv", "--placement-id", cid,
           "--refresh", d / "refresh_per_layer.csv", "--controller", cid, "--class-bytes", c["class_bytes"],
           "--layer-capacity", "%.0f" % info["layer_capacity"], "--n-layers", info["n_layers"], "--out", pr)
        lines = [l.split() for l in open(pr / "stack3d_refresh.cfg") if not l.startswith("#")]
        mine_rows = {int(r["layer"][5:]) - 1: r for r in layer_rows if r["case"] == phase and C.config_id(r["placement"], r["controller"]) == cid}
        for l, s_cyc, r_cyc, f in lines:
            l = int(l); m = mine_rows[l]
            if not c["per_region_rates_averaged"]:                       # per-layer controllers: exactly the controller's intervals
                assert int(s_cyc) == round(float(m["tREFI_strong_ns"]) * 3.106)
                if float(f) > 0:                                        # no relaxed rows on the layer: the relaxed interval is unused
                    assert int(r_cyc) == round(float(m["tREFI_relaxed_ns"]) * 3.106)
            eff = 1.0 / ((1 - float(f)) / int(s_cyc) + float(f) / int(r_cyc)) / 3.106    # the layer's blended interval, as the simulator will see it
            assert abs(eff - float(m["tREFI_effective_ns"])) / eff < 2e-3, (cid, l, eff, m["tREFI_effective_ns"])
    if (tag, SCALE) == ("N12_kz3_h10000", 1.2):
        assert saw_refresh_change and all(c["refresh_keeps_up"] for c in info["configs"].values())
    if (tag, SCALE) == ("N12_kz3_h10000", 2.0):
        assert not all(c["refresh_keeps_up"] for c in info["configs"].values())


def test_random_placement_from_a_run_to_the_simulator_map(run_dir, tmp_path):
    """The number of pieces comes from the run (13 attention layers per KV class in the sample run); with --seeds each
    seed is its own placement; stack3d_prep.py --placement-units puts every KV tensor on the die step 6 drew for it."""
    out = tmp_path / "c"; tag = "N04_kz10_h10000"
    assert from_run.Run(run_dir, LOGIC).traffic["local_kv"]["attn_layers"] == 13
    sh("stack3d/controller/controller.py", "steady", "--net", NETS, "--only", "^%s.npz" % tag, "--run-dir", run_dir, "--power-params", LOGIC,
       "--phases", "decode", "--placements", "interleaved,global_kv_hot_local_random,all_kv_cold", "--controllers", "stack_wide,per_layer_relaxed",
       "--seeds", "0,1,2", "--out", out, "--stack3d")
    d = out / "stack3d" / tag / "decode"
    info = json.load(open(d / "args.json")); units = read(d / "placement_units.csv"); shares = read(d / "placement.csv")
    assert len(info["configs"]) == (1 + 3 + 1) * 2 and not read(out / "skipped.csv")
    assert {r["placement"] for r in read(out / "refresh_energy.csv")} == {"interleaved", "all_kv_cold"} | {"global_kv_hot_local_random_s%d" % s for s in range(3)}
    rng = tmp_path / "ranges.csv"; rows = ["start_hex,end_hex,class,tensor_name", "7f0000000000,7f0000100000,weights,w"]
    for i in range(26):                                                  # Gemma 2: local and global layers alternate
        rows.append("%x,%x,%s,kv.model.layers.%d.self_attn.attn" % (0x7f0000100000 + i * 0x2000, 0x7f0000101000 + i * 0x2000, ("local_kv", "global_kv")[i % 2], i))
    rng.write_text("\n".join(rows) + "\n")
    cfg = tmp_path / "a100.config"; cfg.write_text("-gpgpu_n_mem 40\n-gpgpu_clock_domains 1410:1410:1410:1512\n")
    placements = set()
    for seed in range(3):
        cid = "global_kv_hot_local_random_s%d+per_layer_relaxed" % seed
        assert info["configs"][cid]["placement_units"] == ["local_kv"]
        where = [int(u["layer"]) for u in units if u["placement"] == cid]; assert len(where) == 13
        pr = tmp_path / ("prep%d" % seed)
        sh("stack3d/tools/stack3d_prep.py", "--gpgpusim-config", cfg, "--ranges", rng, "--placement", d / "placement.csv", "--placement-id", cid,
           "--placement-units", d / "placement_units.csv", "--refresh", d / "refresh_per_layer.csv", "--controller", cid,
           "--class-bytes", info["configs"][cid]["class_bytes"], "--layer-capacity", "%.0f" % info["layer_capacity"], "--n-layers", info["n_layers"], "--out", pr)
        local = [l.split() for l in open(pr / "stack3d_placement.map") if " local_kv " in l]
        assert [x[3:].index("1") for x in local] == where and all(sorted(x[3:]) == ["0", "0", "0", "1"] for x in local)   # tensor k on the die of piece k
        glob_sh = [float(r["share"]) for r in shares if r["placement"] == cid and r["class"] == "global_kv"]
        for x in (l.split() for l in open(pr / "stack3d_placement.map") if " global_kv " in l):
            assert [float(v) for v in x[3:]] == pytest.approx(glob_sh, abs=1e-6)                                         # the hot class: by its class shares
        placements.add(tuple(where))
    assert len(placements) == 3                                           # three seeds, three placements
    assert not [u for u in units if u["placement"].startswith(("interleaved", "all_kv_cold", "A"))]


def test_loop_from_a_run(run_dir, tmp_path):
    out = sh("stack3d/controller/controller.py", "loop", "--net", os.path.join(NETS, "N04_kz10_h10000.npz"), "--run-dir", run_dir,
             "--power-params", LOGIC, "--placement", "interleaved,kv_hot_regions", "--controller", "stack_wide,per_region_relaxed",
             "--dt", 0.01, "--out", tmp_path)
    s = read(tmp_path / "loop_summary.csv")
    assert len(s) == 4 and all(float(r["duration_s"]) > 20 for r in s), out
    ts = read(tmp_path / "timeseries_interleaved_stack_wide.csv")
    run = from_run.Run(run_dir, LOGIC)
    assert abs(len(ts) * 0.01 - sum(run.power.bins["seconds"])) < 0.011
