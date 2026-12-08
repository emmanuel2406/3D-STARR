"""Tier-0 tests for stack3d/power/power_model.py (pytest; pure Python)."""
import csv
import json
import os
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "power"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))
import power_model as pm  # noqa: E402

DIMS = {"n_params": 2_600_000_000, "embed_params": 600_000_000, "vocab_size": 256000,
        "hidden_size": 2304, "num_layers": 26, "num_attention_heads": 8,
        "num_key_value_heads": 4, "head_dim": 256}
META = {"model_dims": DIMS, "weights_bytes": 5_200_000_000, "time_scale": 1.0,
        "gpu_idle_w": 20.0,
        "kv_groups": [{"cls": "local_kv", "block_bytes": 851968},
                      {"cls": "global_kv", "block_bytes": 851968}]}
PARAMS = pm.merge_params(pm.DEFAULT_PARAMS, {})


def row(phase="decode", t=0.0, dt=0.05, **kw):
    r = dict.fromkeys(pm.INT_FIELDS, 0)
    r.update(phase=phase, t_start_s=t, dt_s=dt, gpu_energy_j=None)
    if phase == "decode":
        r.update(n_reqs=1, decode_seqs=1, weights_read_bytes=5_200_000_000,
                 local_kv_read_bytes=200_000_000, global_kv_read_bytes=400_000_000,
                 local_kv_write_bytes=53248, global_kv_write_bytes=53248,
                 local_kv_live_blocks=257, global_kv_live_blocks=512, attn_pairs=13 * 12288)
    elif phase == "prefill":
        r.update(n_reqs=1, prefill_tokens=1000, weights_read_bytes=5_200_000_000,
                 local_kv_write_bytes=53_248_000, global_kv_write_bytes=53_248_000,
                 local_kv_live_blocks=63, global_kv_live_blocks=63, attn_pairs=26 * 500_500)
    r.update(kw)
    return r


# ------------------------------------------------------------------ activity
def test_step_flops():
    r = row("decode")
    body = 2 * 2_000_000_000 * 1
    head = 2 * 600_000_000 * 1
    attn = 4 * 8 * 256 * 13 * 12288
    assert pm.step_flops(r, DIMS) == body + head + attn
    assert pm.step_flops(row("idle"), DIMS) == 0
    # A 1000-token prefill does about 1000x the body work of one decode token.
    assert pm.step_flops(row("prefill"), DIMS) > 500 * pm.step_flops(r, DIMS)


def test_class_bytes():
    cb = pm.class_bytes_of(row("decode"))
    assert cb == {"weights": 5_200_000_000, "local_kv": 200_053_248, "global_kv": 400_053_248}
    assert pm.step_bytes(row("decode")) == sum(cb.values())


def test_merge_params_rejects_unknown():
    assert pm.merge_params(pm.DEFAULT_PARAMS, {"stack": {"n_layers": 8}})["stack"]["n_layers"] == 8
    assert pm.DEFAULT_PARAMS["stack"]["n_layers"] == 4
    with pytest.raises(pm.PowerError):
        pm.merge_params(pm.DEFAULT_PARAMS, {"stack": {"layers": 8}})
    with pytest.raises(pm.PowerError):
        pm.merge_params(pm.DEFAULT_PARAMS, {"logic": {}})


# --------------------------------------------------------------------- logic
def test_logic_power_idle_active_cap():
    p = {"idle_w": 60, "active_w": 120, "e_flop_j": 1e-12, "e_byte_j": 0.0, "cap_w": 300}
    assert pm.logic_power(row("idle"), 1e15, 0, p) == 60
    assert pm.logic_power(row("decode", dt=1.0), 50e12, 0, p) == pytest.approx(170)
    assert pm.logic_power(row("decode", dt=1.0), 1e15, 0, p) == 300      # clamped
    assert pm.logic_power(row("empty", dt=0.01), 0, 0, p) == 120


# ---------------------------------------------------------------------- DRAM
def test_refresh_power_is_eq5():
    stack, dram = PARAMS["stack"], PARAMS["dram"]
    base = pm.refresh_power(stack, dram, {l: (3900.0, 3900.0) for l in range(4)}, [0.0] * 4)
    per_ref = dram["idd5b_minus_idd3n_a"] * dram["vdd"] * dram["trfc_ns"] * 1e-9
    assert base[0] == pytest.approx(stack["channels_per_layer"] * per_ref / 3.9e-6)
    # Hotter die at half the interval: twice the refresh power (Eq 1 -> Eq 5).
    hot = pm.refresh_power(stack, dram, {0: (1950.0, 1950.0), 1: (3900.0, 3900.0),
                                         2: (3900.0, 3900.0), 3: (3900.0, 3900.0)}, [0.0] * 4)
    assert hot[0] == pytest.approx(2 * base[0]) and hot[1:] == base[1:]
    # Half the rows relaxed back to 3.9 us: halfway between.
    mixed = pm.refresh_power(stack, dram, {l: (1950.0, 3900.0) for l in range(4)}, [0.5] * 4)
    assert mixed[0] == pytest.approx(1.5 * base[0])


def test_dram_idle_is_background_plus_refresh():
    p_ref = [0.1, 0.2, 0.3, 0.4]
    d = pm.dram_power(row("idle"), pm.even_shares(4), PARAMS["stack"], PARAMS["dram"], p_ref)
    bg = 8 * PARAMS["dram"]["idd3n_a"] * PARAMS["dram"]["vdd"]
    assert d["rw"] == [0.0] * 4 and d["act"] == [0.0] * 4
    assert d["total"] == pytest.approx([bg + x for x in p_ref])


def test_placement_moves_dram_power_but_keeps_the_total():
    r = row("decode")
    even = pm.dram_power(r, pm.even_shares(4), PARAMS["stack"], PARAMS["dram"], [0.0] * 4)
    shares = pm.resolve_shares({"weights": [0, 0, 0.5, 0.5], "local_kv": [0, 1, 0, 0],
                                "global_kv": [1, 0, 0, 0], "other": None}, 4)
    placed = pm.dram_power(r, shares, PARAMS["stack"], PARAMS["dram"], [0.0] * 4)
    assert sum(placed["rw"]) == pytest.approx(sum(even["rw"]))
    assert sum(placed["act"]) == pytest.approx(sum(even["act"]))
    assert placed["rw"][2] == pytest.approx(placed["rw"][3])
    assert placed["rw"][2] > even["rw"][2] > placed["rw"][1]        # weights dominate
    e_bit = PARAMS["dram"]["e_rw_per_bit_j"]
    assert placed["rw"][0] == pytest.approx(8 * 400_053_248 * e_bit / r["dt_s"])


def test_compute_steps_relaxed_fraction_lowers_refresh():
    rows = [row("decode", t=i * 0.05) for i in range(4)]
    hot = {l: (1950.0, 1950.0) for l in range(4)}
    relaxed = {l: (1950.0, 3900.0) for l in range(4)}
    shares = {"weights": [0, 0, 0.5, 0.5], "local_kv": [0, 1, 0, 0],
              "global_kv": [1, 0, 0, 0]}
    _, strict = pm.compute_steps(rows, META, PARAMS, shares, hot)
    _, relax = pm.compute_steps(rows, META, PARAMS, shares, relaxed)
    assert strict["relaxed_frac"] == [0.0] * 4
    f = relax["relaxed_frac"]
    assert f[0] == pytest.approx(512 * 851968 / 4e9) and f[2] == f[3] == 0
    assert relax["refresh_w_per_die"][0] < strict["refresh_w_per_die"][0]
    assert relax["refresh_w_per_die"][2] == pytest.approx(strict["refresh_w_per_die"][2])


# ------------------------------------------------------------------- binning
def fake_steps():
    rows = [row("idle", t=0.0, dt=0.23), row("prefill", t=0.23, dt=0.31),
            row("decode", t=0.54, dt=0.04), row("decode", t=0.58, dt=0.04),
            row("idle", t=0.62, dt=1.0), row("decode", t=1.62, dt=0.05)]
    steps, _ = pm.compute_steps(rows, META, PARAMS)
    return steps


def test_bin_trace_conserves_energy():
    steps = fake_steps()
    trace = pm.bin_trace(steps, 4, 0.1)
    assert len(trace) == 17 and trace[0][0] == 0.0
    for k in range(6):
        e_steps = sum(pm.flat(s, 4)[k] * s["dt_s"] for s in steps)
        e_bins = sum(p[k] * 0.1 for _, p, _ in trace)
        assert e_bins == pytest.approx(e_steps, rel=1e-9)
    # A bin inside the long idle gap is exactly idle power.
    assert trace[10][1][0] == pytest.approx(PARAMS["compute"]["idle_w"])


def test_steady_is_time_weighted():
    st = {name: (t, share, avg) for name, t, share, avg in pm.steady(fake_steps(), 4)}
    assert st["all"][0] == pytest.approx(1.67)
    assert st["idle"][1] == pytest.approx(1.23 / 1.67)
    assert st["busy"][0] == pytest.approx(0.44)
    assert "mixed" not in st
    assert st["idle"][2][0] == PARAMS["compute"]["idle_w"]
    assert st["decode"][2][2] > st["idle"][2][2]                  # DRAM busier in decode
    busy = (st["prefill"][2][0] * 0.31 + st["decode"][2][0] * 0.13) / 0.44
    assert st["busy"][2][0] == pytest.approx(busy)


# --------------------------------------------------------------- calibration
def test_nnls_recovers_coefficients_and_clamps():
    xs = [(1.0, 2.0, 0.5), (2.0, 1.0, 3.0), (1.5, 4.0, 1.0), (3.0, 0.5, 2.0), (0.5, 3.0, 4.0)]
    ys = [50 * a + 3 * b + 7 * c for a, b, c in xs]
    coef, sse = pm.nnls(xs, ys)
    assert coef == pytest.approx([50, 3, 7]) and sse < 1e-12
    ys = [50 * a - 3 * b for a, b, c in xs]          # a negative term cannot be fitted
    coef, _ = pm.nnls(xs, ys)
    assert min(coef) >= 0 and coef[1] == 0


def synthetic_run(active=80.0, e_flop=2e-12, e_byte=3e-10):
    rows = []
    t = 0.0
    for i in range(400):
        kind = "prefill" if i % 9 == 0 else "decode"
        r = row(kind, t=t, dt=0.2 if kind == "prefill" else 0.03 + 0.002 * (i % 5))
        r["decode_seqs"] = 1 + i % 4 if kind == "decode" else 0
        r["gpu_energy_j"] = (active * r["dt_s"] + e_flop * pm.step_flops(r, DIMS)
                             + e_byte * pm.step_bytes(r))
        rows.append(r)
        t += r["dt_s"]
    return rows


def test_calibrate_recovers_gpu_fit_and_scales_to_design():
    rows = synthetic_run()
    logic, rep = pm.calibrate([(rows, META)], PARAMS, window_s=0.5)
    fit = rep["gpu_fit"]
    assert fit["active_w"] == pytest.approx(80.0, rel=1e-6)
    assert fit["e_flop_j"] == pytest.approx(2e-12, rel=1e-6)
    assert fit["e_byte_j"] == pytest.approx(3e-10, rel=1e-6)
    assert rep["r2"] == pytest.approx(1.0)
    k = rep["scale_to_design"]
    assert k == pytest.approx(330.0 / rep["gpu_peak_w"])
    # Static power splits 300:30; all FLOP energy goes to the compute block.
    assert logic["compute"]["active_w"] + logic["sram"]["active_w"] == pytest.approx(k * 80.0)
    assert logic["sram"]["active_w"] / logic["compute"]["active_w"] == pytest.approx(0.1)
    assert logic["compute"]["e_flop_j"] == pytest.approx(k * 2e-12, rel=1e-6)
    assert logic["sram"]["e_flop_j"] == 0
    assert logic["compute"]["e_byte_j"] + logic["sram"]["e_byte_j"] == pytest.approx(k * 3e-10, rel=1e-6)
    assert logic["compute"]["idle_w"] + logic["sram"]["idle_w"] == pytest.approx(k * 20.0)
    # The calibrated groups are valid `run --params` input.
    pm.merge_params(pm.DEFAULT_PARAMS, logic)


def test_calibrate_needs_measured_energy():
    rows = [row("decode", t=i * 0.05) for i in range(100)]       # gpu_energy_j is None
    with pytest.raises(pm.PowerError):
        pm.calibrate([(rows, META)], PARAMS)


# ----------------------------------------------------------------------- CLI
def write_run(tmp_path, rows):
    run = tmp_path / "run"
    run.mkdir()
    fields = list(pm.INT_FIELDS) + ["phase", "t_start_s", "dt_s", "gpu_energy_j"]
    with open(run / "traffic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in fields})
    (run / "meta.json").write_text(json.dumps(META))
    return run


def test_cli_run_with_placement_and_refresh(tmp_path, capsys):
    run = write_run(tmp_path, synthetic_run()[:60])
    (tmp_path / "placement.csv").write_text(textwrap.dedent("""\
        placement,class,layer,share
        C,weights,2,0.5
        C,weights,3,0.5
        C,local_kv,1,1
        C,global_kv,0,1
        """))
    (tmp_path / "refresh.csv").write_text(textwrap.dedent("""\
        controller,layer,trefi_strong_ns,trefi_relaxed_ns
        per-layer-relaxed,0,975,3900
        per-layer-relaxed,1,1950,3900
        per-layer-relaxed,2,3900,3900
        per-layer-relaxed,3,3900,3900
        """))
    out = tmp_path / "power"
    rc = pm.main(["run", "--run-dir", str(run), "--out", str(out),
                  "--placement", str(tmp_path / "placement.csv"), "--placement-id", "C",
                  "--refresh", str(tmp_path / "refresh.csv"),
                  "--controller", "per-layer-relaxed"])
    assert rc == 0
    with open(out / "power_steady.csv") as f:
        steady = {r["phase"]: r for r in csv.DictReader(f)}
    assert {"prefill", "decode", "busy", "all"} <= set(steady)
    # Die 0 refreshes 4x as often as die 3 (only partly relaxed by the global KV).
    summary = json.loads((out / "power_summary.json").read_text())
    ref = summary["refresh_w_per_die"]
    assert ref[0] > ref[1] > ref[2] == pytest.approx(ref[3])
    assert 0 < summary["relaxed_frac"][0] < 1 and summary["placement_id"] == "C"
    with open(out / "power_trace.csv") as f:
        trace = list(csv.DictReader(f))
    assert list(trace[0]) == ["t_s", "P_compute_W", "P_sram_W", "P_dram_L0_W",
                              "P_dram_L1_W", "P_dram_L2_W", "P_dram_L3_W"]
    with open(out / "power_steps.csv") as f:
        assert len(list(csv.DictReader(f))) == 60


def test_cli_reports_bad_input(tmp_path, capsys):
    run = write_run(tmp_path, [row("decode")])
    bad = tmp_path / "p.json"
    bad.write_text('{"stack": {"nope": 1}}')
    assert pm.main(["run", "--run-dir", str(run), "--out", str(tmp_path / "o"),
                    "--params", str(bad)]) == 2
    assert "unknown parameter" in capsys.readouterr().err


def test_cli_takes_channel_count_from_the_simulator_config(tmp_path):
    run = write_run(tmp_path, synthetic_run()[:20])
    cfg = tmp_path / "gpgpusim.config"
    cfg.write_text("-gpgpu_n_mem 48\n-gpgpu_clock_domains 1980:3960:3960:3106\n")
    out = tmp_path / "power"
    assert pm.main(["run", "--run-dir", str(run), "--out", str(out),
                    "--gpgpusim-config", str(cfg)]) == 0
    summary = json.loads((out / "power_summary.json").read_text())
    assert summary["params"]["stack"]["channels_per_layer"] == 12   # 48 channels / 4 dies
    dram = pm.DEFAULT_PARAMS["dram"]
    assert summary["dram_breakdown_w"]["bg"][0] == pytest.approx(
        12 * dram["idd3n_a"] * dram["vdd"], abs=1e-4)
    # 48 channels do not split evenly over 5 dies
    assert pm.main(["run", "--run-dir", str(run), "--out", str(out), "--n-layers", "5",
                    "--gpgpusim-config", str(cfg)]) == 2


def jumpy_run(period=0.065, pause=0.002, **kw):
    """synthetic_run as an A100 logs it: the energy counter only moves every
    `period` seconds, and each step is followed by `pause` seconds of scheduling."""
    rows = synthetic_run(**kw)
    wall = true_e = 0.0
    jumps = []                      # (time, counter value) at each counter update

    def counter(t):
        return max((e for tj, e in jumps if tj <= t), default=0.0)

    def advance(dt, power):
        nonlocal wall, true_e
        end = wall + dt
        nxt = (int(wall / period) + 1) * period
        while nxt <= end:
            jumps.append((nxt, true_e + power * (nxt - wall)))
            nxt += period
        true_e += power * dt
        wall = end

    for r in rows:
        r["exec_s"] = r["dt_s"]
        before = counter(wall)
        advance(r["dt_s"], r["gpu_energy_j"] / r["dt_s"])
        r["gpu_energy_j"] = counter(wall) - before       # what one step sees
        r["wall_s"], r["gpu_energy_total_j"] = wall, counter(wall)
        advance(pause, 80.0)
    return rows


def test_calibrate_uses_the_running_energy_total():
    rows = jumpy_run()
    assert sum(r["gpu_energy_j"] == 0 for r in rows) > len(rows) / 4   # most steps see no jump
    ws = pm.windows(rows, DIMS, 2.0)
    # nothing is lost: the windows hold the energy of the time they span (one jump of slack)
    _, rep = pm.calibrate([(rows, META)], PARAMS, window_s=2.0)
    assert rep["windows"] == len(ws) and rep["mean_abs_error_w"] < 15
    # The design point is matched to the power while executing, which is above the
    # wall-clock average because the pauses between steps only draw the static power.
    assert 0.9 < rep["exec_share"] < 1.0
    assert rep["gpu_peak_w"] == pytest.approx(rep["gpu_exec_power_w"]["max"])
    assert rep["gpu_exec_power_w"]["mean"] > rep["gpu_window_power_w"]["mean"]
    span = sum(w["dt"] for w in ws)
    truth = sum(80.0 * r["exec_s"] + 2e-12 * pm.step_flops(r, DIMS)
                + 3e-10 * pm.step_bytes(r) for r in rows)
    total_wall = rows[-1]["wall_s"]
    assert sum(w["e"] for w in ws) / span == pytest.approx(
        (truth + 80.0 * 0.002 * len(rows)) / (total_wall + 0.002), rel=0.03)
    # the per-step changes miss every jump that lands in a pause between two steps
    assert sum(r["gpu_energy_j"] for r in rows) < rows[-1]["gpu_energy_total_j"] - 1.0
    # logs without the running total still calibrate, from the per-step changes
    for r in rows:
        r["gpu_energy_total_j"] = r["wall_s"] = None
    assert len(pm.windows(rows, DIMS, 2.0)) >= 4


def test_windows_break_at_long_pauses():
    rows = jumpy_run()
    for r in rows[200:]:
        r["wall_s"] += 5.0            # the driver stalled for 5 s before step 200
    ws = pm.windows(rows, DIMS, 1.0)
    assert all(w["dt"] < 1.5 for w in ws)       # the stall is in no window
