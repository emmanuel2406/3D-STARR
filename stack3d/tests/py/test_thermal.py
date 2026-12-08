"""Tests for workflow steps 2 and 3: stack3d/thermal/sweep.py and stack3d/thermal/thermal_model.py (pytest).

The design files in stack3d/tests/data/nets are small (2 mm grid) outputs of sweep.py. The MFIT re-run test needs the
SuperLU 7 library MFIT's solver links against and is skipped without it.
"""
import csv
import glob
import os
import sys

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
import scipy.linalg as la  # noqa: E402
import scipy.sparse as sp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "stack3d", "thermal"))
import thermal_model as tm  # noqa: E402

NETS = os.path.join(HERE, "..", "data", "nets")


def net(tag):
    return tm.StackModel(os.path.join(NETS, tag + ".npz"))


def exact_modes(m):
    s = 1.0 / np.sqrt(m.C_eff)
    lam, Q = la.eigh(m.G.toarray() * s[:, None] * s[None, :])
    Q *= s[:, None]
    return lam, Q.T @ m.B, Q[m.rows]


# ------------------------------------------------------------------ step 2 files
def test_design_files_are_complete_and_consistent():
    files = sorted(glob.glob(os.path.join(NETS, "*.npz")))
    assert len(files) >= 10
    for f in files:
        m = tm.StackModel(f)
        z = np.load(f)
        assert abs(m.G - m.G.T).max() < 1e-12                      # a thermal network is symmetric ...
        assert (m.C > 0).all() and (np.asarray(m.G.sum(axis=1)).ravel() >= -1e-12).all()   # ... with heat capacity and a path to ambient
        assert np.allclose(m.B.sum(axis=0), 1.0)                   # every source column is one watt
        assert np.allclose(m.G @ m.R_full, m.B, atol=1e-9)          # R really is the response to one watt (G R = B)
        rise = m.R_full @ z["source_watts"]
        assert np.abs(rise - z["T_rise_mfit_all"]).max() < 0.05    # MFIT's own steady run (one 1e5 s implicit step)
        assert len(m.layers) == m.N + 1 and m.N == int(m.params["N"])


def test_sweep_inputs_are_valid_mfit_files():
    pytest.importorskip("yaml")                                    # sweep.py writes MFIT's YAML inputs
    sys.path.insert(0, os.path.join(REPO, "stack3d", "thermal"))
    import sweep
    pts = sweep.design_points()
    assert len(pts) == 392 and len({p["tag"] for p in pts.values()}) == 392
    for tag in ("N04_kz10_h10000", "N16_kz1p5_h2500", "N08_kz10_h10000_logictop", "N08_kz10_h10000_fptwocore", "N04_kz10_h10000_g30"):
        p = pts[tag]
        geom, mat, power, seq = sweep.build_inputs(p)
        lay = list(geom["layers"].values())
        top = lay[-1]
        assert abs(geom["common"]["z_length"] - (top["start_point"]["z"] + top["thickness"])) < 1e-9
        for a, b in zip(lay, lay[1:]):                              # layers touch, no gaps or overlaps
            assert abs(a["start_point"]["z"] + a["thickness"] - b["start_point"]["z"]) < 1e-9
        assert mat["bond"]["thermal_conductivity"]["kz"] == p["kz"]
        assert sum(1 for k in geom["layers"] if k.startswith("dram_")) == p["N"]
        watts = sum(b["max_power"] for b in power["logic"]["stack"]["layout_blocks"].values())
        assert abs(watts - 330.0) < 1e-9 and len(seq) == len(power["logic"]["stack"]["layout_blocks"]) + p["N"]
        names = list(geom["layers"])
        assert (names.index("logic") > names.index("dram_1")) == (p["order"] == "logic_top")


def test_sweep_matches_a_fresh_mfit_run(tmp_path):
    lib = os.environ.get("LD_LIBRARY_PATH", "")
    if not any(os.path.exists(os.path.join(d, "libsuperlu.so.7")) for d in lib.split(":") if d):
        pytest.skip("SuperLU 7 not on LD_LIBRARY_PATH (MFIT's solver needs it)")
    pytest.importorskip("yaml")
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(REPO, "stack3d", "thermal", "sweep.py"), "--out", str(tmp_path),
                        "--only", "^N04_kz10_h10000_g10$"], capture_output=True, text=True, env=dict(os.environ, MPLBACKEND="Agg"))
    assert r.returncode == 0, r.stdout + r.stderr
    a, b = np.load(tmp_path / "net" / "N04_kz10_h10000_g10.npz"), np.load(os.path.join(NETS, "N04_kz10_h10000.npz"))
    assert np.allclose(a["R_per_watt"], b["R_per_watt"], rtol=1e-12, atol=1e-15)


# ------------------------------------------------------------------ step 3 model
def test_steady_is_superposition_and_regions_partition_the_dies():
    m = net("N08_kz10_h10000")
    w1, w2 = m.watts(300, 30, 2.0), m.watts(150, 10, [0.5] * 8)
    assert np.allclose(m.steady(w1 + w2) - m.ambient_C, (m.steady(w1) - m.ambient_C) + (m.steady(w2) - m.ambient_C))
    for scheme in ("die", "hotcool", "tiles4"):
        reg = m.regions(scheme)
        for l in m.layers:
            idx = np.concatenate([i for ll, _, i in reg if ll == l])
            assert sorted(idx.tolist()) == list(range(m.layers.index(l) * m.nd, (m.layers.index(l) + 1) * m.nd))
    with pytest.raises(ValueError):
        m.watts(300, 30, [1.0] * 4)                                 # 4 DRAM numbers for an 8-high stack


def test_any_floorplan_by_direct_solve():
    m = net("N04_kz10_h10000")
    g = m.grid
    pm = np.zeros((g, g)); lg = m.slices["logic"]
    flat = np.where(m.hot, 300.0 / m.hot.sum(), 30.0 / (~m.hot).sum())
    pm[:] = flat.reshape(g, g)
    assert np.allclose(m.steady_floorplan(pm, dram=2.0), m.steady(m.watts(300, 30, 2.0)), atol=1e-9)
    assert lg.stop - lg.start == g * g


def test_reduced_model_against_the_exact_network():
    seq = [(100, 10, 0.5), (400, 30, 1.0), (400, 30, 1.0), (300, 30, 2.0), (100, 10, 0.5)]
    for tag, tol in (("N01_kz10_h10000", 0.02), ("N04_kz10_h10000", 0.02), ("N04_kz1p5_h2500", 0.08), ("N08_kz10_h10000_logictop", 0.05)):
        m = net(tag)
        lam, Bm, Lm = exact_modes(m)
        for dt in (0.02, 0.001):
            sim = m.transient(dt)
            a = np.exp(-lam * dt); b = (1 - a) / lam
            xr, xe, err = sim.zero(), np.zeros(len(lam)), 0.0
            for c in seq:
                w = m.watts(*c)
                for _ in range(int(round(0.5 / dt))):
                    xr = sim.step(xr, w); xe = a * xe + b * (Bm @ w)
                    err = max(err, float(np.abs(sim.Lm @ xr - Lm @ xe).max()))
            assert err < tol, (tag, dt, err)
        ss = sim.Lm @ sim.steady_state(m.nominal)
        assert np.abs(ss - m.R @ m.nominal).max() < 1e-6            # the steady state is MFIT's exactly
        assert sim.states < 80


def test_heatsink_capacity_slows_but_does_not_move_the_end_point():
    a, b = net("N04_kz10_h10000"), tm.StackModel(os.path.join(NETS, "N04_kz10_h10000.npz"), heatsink_J_per_K=200.0)
    ts = [0.1, 1.0, 1000.0]
    ya, yb = a.step_response("compute", ts), b.step_response("compute", ts)
    assert (yb[0] <= ya[0] + 1e-9).all() and (yb[1] < ya[1]).any() and np.allclose(ya[-1], yb[-1], rtol=1e-6)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    return str(path)


def test_reads_the_power_model_files(tmp_path):
    names = ["P_compute_W", "P_sram_W"] + ["P_dram_L%d_W" % l for l in range(4)]
    steady = write_csv(tmp_path / "power_steady.csv", ["phase", "time_s", "time_share"] + names + ["P_dram_total_W", "P_total_W"],
                       [["decode", 10, 0.5, 181, 17, 3.9, 3.7, 3.7, 3.6, 14.9, 212.9], ["idle", 10, 0.5, 85, 9, 1.0, 1.0, 1.0, 1.0, 4, 98]])
    cases = tm.read_power_cases(steady)
    assert cases[0] == ("decode", 181.0, 17.0, [3.9, 3.7, 3.7, 3.6]) and cases[1][0] == "idle"
    m = net("N04_kz10_h10000")
    T = m.steady(m.watts(*cases[0][1:]))
    assert np.allclose(T, m.steady(m.watts(181, 17, [3.9, 3.7, 3.7, 3.6])))
    trace = write_csv(tmp_path / "power_trace.csv", ["t_s"] + names, [[0.0, 181, 17, 3, 3, 3, 3], [0.1, 200, 17, 3, 3, 3, 3], [0.2, 85, 9, 1, 1, 1, 1]])
    wl = tm.read_workload(trace)
    assert [round(x[1], 9) for x in wl] == [0.1, 0.1, 0.1] and wl[1][2] == 200.0 and wl[2][4] == [1.0] * 4
    with pytest.raises(ValueError):
        net("N08_kz10_h10000").watts(*cases[0][1:])                 # a 4-die power file on an 8-high stack
    hand = write_csv(tmp_path / "cases.csv", ["case", "compute_W", "sram_W", "dram_W_per_die"], [["decode", 300, 30, 2]])
    assert tm.read_power_cases(hand) == [("decode", 300.0, 30.0, 2.0)]


def test_command_line(tmp_path):
    import subprocess
    exe = [sys.executable, os.path.join(REPO, "stack3d", "thermal", "thermal_model.py")]
    cases = write_csv(tmp_path / "cases.csv", ["case", "compute_W", "sram_W", "dram_W_per_die"], [["decode", 300, 30, 2], ["idle", 100, 10, 0.5]])
    r = subprocess.run(exe + ["tables", "--net", NETS, "--only", "^N0[48]_kz10_h10000.npz", "--out", str(tmp_path / "t"), "--power", cases],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = list(csv.DictReader(open(tmp_path / "t" / "temps_per_layer.csv")))
    assert {x["tag"] for x in rows} == {"N04_kz10_h10000", "N08_kz10_h10000"} and {x["case"] for x in rows} == {"decode", "idle"}
    d1 = [x for x in rows if x["tag"] == "N04_kz10_h10000" and x["case"] == "decode" and x["layer"] == "dram_1" and x["region"] == "die"][0]
    m = net("N04_kz10_h10000"); T = m.steady(m.watts(300, 30, 2.0))[m.nd:2 * m.nd]
    assert abs(float(d1["max_C"]) - T.max()) < 1e-3 and int(d1["refresh_steps"]) == int(max(0, np.ceil((T.max() - 85) / 10 - 1e-9)))
    wl = write_csv(tmp_path / "wl.csv", ["phase", "seconds", "compute_W", "sram_W", "dram_W_per_die"], [["idle", 0.5, 100, 10, 0.5], ["decode", 1.0, 300, 30, 2]])
    r = subprocess.run(exe + ["run", "--net", os.path.join(NETS, "N04_kz10_h10000.npz"), "--workload", wl, "--out", str(tmp_path / "r"), "--dt", "0.01"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    ts = list(csv.DictReader(open(tmp_path / "r" / "timeseries.csv")))
    assert len(ts) == 150 and ts[0]["phase"] == "idle" and ts[-1]["phase"] == "decode" and float(ts[-1]["dram_W_total"]) == 8.0
