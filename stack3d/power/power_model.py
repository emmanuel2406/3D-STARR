#!/usr/bin/env python3
"""Step 5: power per heat source from the step 4a traffic log. Pure Python.

  power_model.py run --run-dir RUN/ --out POWER/ [--params p.json] [--n-layers 4]
        [--gpgpusim-config gpgpusim.config]
        [--placement placement.csv --placement-id A]
        [--refresh refresh_per_layer.csv --controller per-layer] [--dt 0.1]
  power_model.py calibrate --run-dir RUN/ [RUN2/ ...] --out logic_params.json

RUN/ holds traffic.csv and meta.json from stack3d/workload/serve_trace.py.

Heat sources (what MFIT takes): the compute block and the SRAM strip of the
logic die, and each DRAM die.

DRAM die l, same constants as tools/collect_results.py (per channel):
    P = background + activations + read/write + refresh
    background = channels * IDD3N * VDD
    read/write = 8 * D_l * e_rw_per_bit / dt
    activations = (D_l / bytes_per_act) * e_act_pre / dt
    refresh    = channels * ((1-f)/tREFI_strong + f/tREFI_relaxed)
                          * (IDD5B - IDD3N) * VDD * tRFC            (Eq 5)
  D_l = bytes of each class in the step * the share of that class placed on
  die l. Placement and refresh intervals are inputs; the defaults are
  interleaved data (every die gets 1/N) and 3.9 us everywhere.

Logic die, from the work the step did:
    idle:     P = idle_w
    running:  P = active_w + e_flop * FLOPs / dt + e_byte * bytes / dt  (<= cap_w)
  FLOPs = 2 * body_params * tokens + 2 * output_layer_params * requests
          + 4 * heads * head_dim * attention_pairs
  THE DEFAULT LOGIC COEFFICIENTS ARE PLACEHOLDERS. `calibrate` fits them to the
  GPU energy NVML measured during the run (traffic.csv columns
  gpu_energy_total_j and wall_s; see windows()) and rescales the result to the
  design point (compute cap + SRAM cap).

Outputs of `run`:
  power_steps.csv    one row per traffic row: power of every source in that step
  power_trace.csv    the same, averaged into --dt bins (0.1 s = the thermal
                     model's time step); energy is conserved
  power_steady.csv   time-weighted average per phase (prefill/decode/mixed/idle/
                     busy/all), for steady-state temperatures
  power_summary.json parameters used and the DRAM breakdown per die
"""
import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import stack3d_prep as prep  # noqa: E402
from collect_results import DEFAULT_ENERGY  # noqa: E402

KV_CLASSES = ("local_kv", "global_kv")
BUSY_PHASES = ("prefill", "decode", "mixed", "empty")

DEFAULT_PARAMS = {
    "stack": {
        "n_layers": 4,
        "channels_per_layer": 8,
        "layer_capacity_bytes": 4e9,
        "bytes_per_act": 2048.0,    # 64 B bursts at a 0.969 row-buffer hit rate
        "unused_rows": "strong",
        "trefi_ns": 3900.0,         # default refresh interval, every die
    },
    "dram": dict(DEFAULT_ENERGY),   # per channel; placeholders of HBM magnitude
    # PLACEHOLDERS until `calibrate` is run on a real GPU log.
    "compute": {"idle_w": 60.0, "active_w": 120.0, "e_flop_j": 1.0e-12,
                "e_byte_j": 10.0e-12, "cap_w": 300.0},
    "sram": {"idle_w": 6.0, "active_w": 12.0, "e_flop_j": 0.0,
             "e_byte_j": 10.0e-12, "cap_w": 30.0},
}


class PowerError(ValueError):
    pass


def merge_params(base, override):
    out = {k: dict(v) for k, v in base.items()}
    for k, v in (override or {}).items():
        if k not in out:
            raise PowerError(f"unknown parameter group {k!r}")
        unknown = set(v) - set(out[k])
        if unknown:
            raise PowerError(f"unknown parameter(s) in {k}: {sorted(unknown)}")
        out[k].update(v)
    return out


# ------------------------------------------------------------------ inputs
INT_FIELDS = ("step", "n_reqs", "prefill_tokens", "decode_seqs", "weights_read_bytes",
              "local_kv_read_bytes", "global_kv_read_bytes", "local_kv_write_bytes",
              "global_kv_write_bytes", "local_kv_live_blocks", "global_kv_live_blocks",
              "attn_pairs")


def read_traffic(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            row = {k: int(float(r.get(k) or 0)) for k in INT_FIELDS}
            row["phase"] = r["phase"]
            row["t_start_s"] = float(r["t_start_s"])
            row["dt_s"] = float(r["dt_s"])
            for k in ("gpu_energy_j", "wall_s", "gpu_energy_total_j"):
                v = r.get(k, "")
                row[k] = float(v) if v not in ("", None) else None
            row["exec_s"] = float(r.get("exec_s") or row["dt_s"])
            rows.append(row)
    if not rows:
        raise PowerError(f"{path}: no rows")
    return rows


def load_run(run_dir):
    with open(os.path.join(run_dir, "meta.json")) as f:
        meta = json.load(f)
    return read_traffic(os.path.join(run_dir, "traffic.csv")), meta


# ---------------------------------------------------------------- activity
def step_flops(row, dims):
    """Floating-point operations of one step (see the module docstring)."""
    tokens = row["prefill_tokens"] + row["decode_seqs"]
    body = 2.0 * (dims["n_params"] - dims["embed_params"]) * tokens
    head = 2.0 * dims["embed_params"] * row["n_reqs"]
    attn = 4.0 * dims["num_attention_heads"] * dims["head_dim"] * row["attn_pairs"]
    return body + head + attn


def class_bytes_of(row):
    """Bytes moved to or from memory in one step, per data class."""
    return {
        "weights": row["weights_read_bytes"],
        "local_kv": row["local_kv_read_bytes"] + row["local_kv_write_bytes"],
        "global_kv": row["global_kv_read_bytes"] + row["global_kv_write_bytes"],
    }


def step_bytes(row):
    return sum(class_bytes_of(row).values())


# ------------------------------------------------------------------- logic
def logic_power(row, flops, nbytes, p):
    """Power of one logic block (compute or SRAM) during a traffic row, in W."""
    if row["phase"] == "idle" or row["dt_s"] <= 0:
        return p["idle_w"]
    dyn = (p["e_flop_j"] * flops + p["e_byte_j"] * nbytes) / row["dt_s"]
    return min(p["cap_w"], p["active_w"] + dyn)


# -------------------------------------------------------------------- DRAM
def even_shares(n_layers):
    return {c: [1.0 / n_layers] * n_layers for c in ("weights",) + KV_CLASSES}


def resolve_shares(placement, n_layers):
    """stack3d_prep placement (None = identity) -> explicit share lists."""
    out = even_shares(n_layers)
    for cls, sh in (placement or {}).items():
        if cls in out and sh is not None:
            out[cls] = list(sh)
    return out


def refresh_power(stack, dram, trefi, relaxed_frac):
    """Refresh power per die in W (Eq 5 as a rate).

    trefi: {layer: (strong_ns, relaxed_ns)}; relaxed_frac: per-die fraction of
    rows that follow the relaxed interval."""
    e_ref = dram["idd5b_minus_idd3n_a"] * dram["vdd"] * dram["trfc_ns"] * 1e-9
    out = []
    for l in range(stack["n_layers"]):
        strong, relaxed = trefi[l]
        f = relaxed_frac[l]
        rate = (1.0 - f) / (strong * 1e-9) + f / (relaxed * 1e-9)   # REFs per second
        out.append(stack["channels_per_layer"] * rate * e_ref)
    return out


def dram_power(row, shares, stack, dram, p_ref):
    """Per-die DRAM power during a traffic row: dict of lists (W)."""
    n = stack["n_layers"]
    bg = stack["channels_per_layer"] * dram["idd3n_a"] * dram["vdd"]
    out = {"bg": [bg] * n, "ref": list(p_ref), "rw": [0.0] * n, "act": [0.0] * n}
    if row["phase"] != "idle" and row["dt_s"] > 0:
        cb = class_bytes_of(row)
        for l in range(n):
            d = sum(cb[c] * shares[c][l] for c in cb)
            out["rw"][l] = 8.0 * d * dram["e_rw_per_bit_j"] / row["dt_s"]
            out["act"][l] = d / stack["bytes_per_act"] * dram["e_act_pre_j"] / row["dt_s"]
    out["total"] = [out["bg"][l] + out["ref"][l] + out["rw"][l] + out["act"][l]
                    for l in range(n)]
    return out


def peak_class_bytes(rows, meta):
    """Largest footprint of each class during the run (for relaxed-row fractions)."""
    block_bytes = {}
    for g in meta.get("kv_groups", []):
        block_bytes[g["cls"]] = max(block_bytes.get(g["cls"], 0), g["block_bytes"])
    out = {"weights": float(meta.get("weights_bytes", 0))}
    for c in KV_CLASSES:
        out[c] = float(max(r[f"{c}_live_blocks"] for r in rows) * block_bytes.get(c, 0))
    return out


# --------------------------------------------------------------------- run
def compute_steps(rows, meta, params, placement=None, trefi=None, class_bytes=None):
    """Power of every source for every traffic row."""
    stack, dram = params["stack"], params["dram"]
    n = stack["n_layers"]
    dims = meta["model_dims"]
    shares = resolve_shares(placement, n)
    if trefi is None:
        trefi = {l: (stack["trefi_ns"], stack["trefi_ns"]) for l in range(n)}
    if any(s != r for s, r in trefi.values()):
        cb = class_bytes or peak_class_bytes(rows, meta)
        relaxed = prep.relaxed_fractions(shares, cb, stack["layer_capacity_bytes"], n,
                                         stack["unused_rows"])
    else:
        relaxed = [0.0] * n
    p_ref = refresh_power(stack, dram, trefi, relaxed)

    out = []
    for r in rows:
        flops, nbytes = step_flops(r, dims), step_bytes(r)
        d = dram_power(r, shares, stack, dram, p_ref)
        out.append({
            "t_start_s": r["t_start_s"], "dt_s": r["dt_s"], "phase": r["phase"],
            "flops": flops, "bytes": nbytes,
            "P_compute_W": logic_power(r, flops, nbytes, params["compute"]),
            "P_sram_W": logic_power(r, flops, nbytes, params["sram"]),
            "dram": d,
        })
    return out, {"shares": shares, "trefi_ns": {l: list(v) for l, v in trefi.items()},
                 "relaxed_frac": relaxed, "refresh_w_per_die": p_ref}


def source_names(n_layers):
    return ["P_compute_W", "P_sram_W"] + [f"P_dram_L{l}_W" for l in range(n_layers)]


def flat(step, n_layers):
    return [step["P_compute_W"], step["P_sram_W"]] + list(step["dram"]["total"][:n_layers])


def bin_trace(steps, n_layers, dt):
    """Average power per fixed time bin. A step's energy is spread evenly over
    its own duration, so the sum of P*dt over bins equals the sum over steps.
    The run usually ends partway through the last bin: that bin's power is its
    energy over the full bin width, so it reads low (the third item of each
    result is the time the bin really covers)."""
    if dt <= 0:
        raise PowerError("--dt must be > 0")
    t_end = max(s["t_start_s"] + s["dt_s"] for s in steps)
    n_bins = max(1, int(math.ceil(t_end / dt - 1e-9)))
    energy = [[0.0] * (2 + n_layers) for _ in range(n_bins)]
    covered = [0.0] * n_bins
    for s in steps:
        a, b = s["t_start_s"], s["t_start_s"] + s["dt_s"]
        if b <= a:
            continue
        p = flat(s, n_layers)
        i = min(n_bins - 1, int(a / dt))
        while i < n_bins and i * dt < b:
            overlap = min(b, (i + 1) * dt) - max(a, i * dt)
            if overlap > 0:
                covered[i] += overlap
                for k, pk in enumerate(p):
                    energy[i][k] += pk * overlap
            i += 1
    return [(i * dt, [e / dt for e in energy[i]], covered[i]) for i in range(n_bins)]


def steady(steps, n_layers):
    """Time-weighted average power per phase."""
    groups = {"prefill": [], "decode": [], "mixed": [], "idle": [], "busy": [], "all": []}
    for s in steps:
        if s["dt_s"] <= 0:
            continue
        groups["all"].append(s)
        if s["phase"] == "idle":
            groups["idle"].append(s)
        else:
            groups["busy"].append(s)
            if s["phase"] in groups:
                groups[s["phase"]].append(s)
    total = sum(s["dt_s"] for s in groups["all"]) or 1.0
    rows = []
    for name, ss in groups.items():
        t = sum(s["dt_s"] for s in ss)
        if t <= 0:
            continue
        avg = [sum(flat(s, n_layers)[k] * s["dt_s"] for s in ss) / t
               for k in range(2 + n_layers)]
        rows.append((name, t, t / total, avg))
    return rows


def dram_breakdown(steps, n_layers):
    """Time-averaged DRAM power per die, split by cause."""
    t = sum(s["dt_s"] for s in steps if s["dt_s"] > 0) or 1.0
    return {part: [sum(s["dram"][part][l] * s["dt_s"] for s in steps) / t
                   for l in range(n_layers)]
            for part in ("bg", "ref", "rw", "act", "total")}


def write_outputs(out_dir, steps, info, params, dt):
    n = params["stack"]["n_layers"]
    names = source_names(n)
    os.makedirs(out_dir, exist_ok=True)

    def fmt(x):
        return round(x, 4)

    with open(os.path.join(out_dir, "power_steps.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_start_s", "dt_s", "phase", "flops", "bytes"] + names)
        for s in steps:
            w.writerow([s["t_start_s"], s["dt_s"], s["phase"], f"{s['flops']:.6g}",
                        s["bytes"]] + [fmt(x) for x in flat(s, n)])
    trace = bin_trace(steps, n, dt)
    with open(os.path.join(out_dir, "power_trace.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s"] + names)
        for t, p, _ in trace:
            w.writerow([round(t, 6)] + [fmt(x) for x in p])
    st = steady(steps, n)
    with open(os.path.join(out_dir, "power_steady.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["phase", "time_s", "time_share"] + names + ["P_dram_total_W", "P_total_W"])
        for name, t, share, avg in st:
            w.writerow([name, round(t, 4), round(share, 4)] + [fmt(x) for x in avg]
                       + [fmt(sum(avg[2:])), fmt(sum(avg))])
    summary = {
        "params": params, "dt_s": dt, **info,
        "dram_breakdown_w": {k: [fmt(x) for x in v]
                             for k, v in dram_breakdown(steps, n).items()},
        "energy_j": {name: fmt(sum(flat(s, n)[k] * s["dt_s"] for s in steps))
                     for k, name in enumerate(names)},
    }
    with open(os.path.join(out_dir, "power_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return st, summary


# --------------------------------------------------------------- calibrate
def solve(a, b):
    """Solve the square system a x = b (Gaussian elimination, partial pivoting)."""
    n = len(b)
    m = [list(a[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-300:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(n):
            if r != c:
                k = m[r][c] / m[c][c]
                for j in range(c, n + 1):
                    m[r][j] -= k * m[c][j]
    return [m[i][n] / m[i][i] for i in range(n)]


def nnls(xs, ys):
    """Least squares with coefficients >= 0, by trying every subset of columns."""
    k = len(xs[0])
    scale = [max(abs(x[j]) for x in xs) or 1.0 for j in range(k)]
    best = None
    for mask in range(1, 1 << k):
        cols = [j for j in range(k) if mask >> j & 1]
        ata = [[sum(x[i] / scale[i] * x[j] / scale[j] for x in xs) for j in cols] for i in cols]
        aty = [sum(x[i] / scale[i] * y for x, y in zip(xs, ys)) for i in cols]
        sol = solve(ata, aty)
        if sol is None or min(sol) < 0:
            continue
        coef = [0.0] * k
        for j, v in zip(cols, sol):
            coef[j] = v / scale[j]
        sse = sum((y - sum(c * xj for c, xj in zip(coef, x))) ** 2 for x, y in zip(xs, ys))
        if best is None or sse < best[0] - 1e-12:
            best = (sse, coef)
    if best is None:
        raise PowerError("calibration found no non-negative fit")
    return best[1], best[0]


MAX_GAP_S = 0.05   # a pause between steps longer than this ends a calibration window


def windows(rows, dims, min_s):
    """Calibration windows of at least min_s seconds: time, FLOPs, bytes, energy.

    The NVML energy counter moves in jumps (about every 65 ms on an A100), so one
    step's change is mostly 0 and now and then a whole jump. With the counter's
    running total in the log (gpu_energy_total_j, wall_s) a window is the
    difference of two readings over the wall-clock time between them, which
    loses nothing. Logs without those columns fall back to summing the per-step
    changes, which drops every jump that lands between two steps.

    "dt" is the window's wall-clock length and "exec" the part of it the GPU
    spent inside steps; the rest is the driver scheduling the next step (about
    a quarter of the time for 20 ms decode steps)."""
    if any(r.get("gpu_energy_total_j") is not None for r in rows):
        return _windows_total(rows, dims, min_s)
    return _windows_per_step(rows, dims, min_s)


def _windows_total(rows, dims, min_s):
    out, cur, prev = [], None, None
    for r in rows:
        # Simulated idle gaps are skipped on the wall clock: the next step follows at once.
        if (r["phase"] == "idle" or r.get("gpu_energy_total_j") is None
                or r.get("wall_s") is None):
            continue
        if prev is not None:
            pause = r["wall_s"] - prev["wall_s"] - r["exec_s"]
            if pause > MAX_GAP_S:      # no reading at the start of this step: skip it
                cur = None
            else:
                if cur is None:
                    cur = {"t0": prev["wall_s"], "e0": prev["gpu_energy_total_j"],
                           "flops": 0.0, "bytes": 0.0, "exec": 0.0}
                cur["flops"] += step_flops(r, dims)
                cur["bytes"] += step_bytes(r)
                cur["exec"] += r["exec_s"]
                if r["wall_s"] - cur["t0"] >= min_s:
                    out.append({"dt": r["wall_s"] - cur["t0"], "exec": cur["exec"],
                                "flops": cur["flops"], "bytes": cur["bytes"],
                                "e": r["gpu_energy_total_j"] - cur["e0"]})
                    cur = None
        prev = r
    return out


def _windows_per_step(rows, dims, min_s):
    out, cur = [], None
    for r in rows:
        if r["phase"] == "idle" or r["gpu_energy_j"] is None or r["dt_s"] <= 0:
            cur = None
            continue
        if cur is None:
            cur = {"dt": 0.0, "exec": 0.0, "flops": 0.0, "bytes": 0.0, "e": 0.0}
        cur["dt"] += r["dt_s"]
        cur["exec"] += r["dt_s"]
        cur["flops"] += step_flops(r, dims)
        cur["bytes"] += step_bytes(r)
        cur["e"] += r["gpu_energy_j"]
        if cur["dt"] >= min_s:
            out.append(cur)
            cur = None
    return out


def calibrate(runs, params, window_s=2.0, gpu_peak_w=None, sram_byte_share=None):
    """Fit E = active*dt + e_flop*FLOPs + e_byte*bytes to the measured GPU energy
    and rescale to the design point. `runs` is a list of (rows, meta).

    dt is wall-clock time, so `active` is the power the GPU draws all the time
    while serving, between steps too, and the other two terms are the energy a
    step adds. `run` applies them to back-to-back steps (dt = GPU time of the
    step), so the design point is matched to the GPU's power WHILE EXECUTING:
    a window's energy minus `active` over its pauses, divided by its GPU time.

    Returns (logic parameter groups, report)."""
    ws, idle = [], []
    for rows, meta in runs:
        scale = meta.get("time_scale", 1.0) or 1.0
        if scale != 1.0:
            raise PowerError("calibrate needs runs made with --time-scale 1")
        ws += windows(rows, meta["model_dims"], window_s)
        if meta.get("gpu_idle_w") is not None:
            idle.append(meta["gpu_idle_w"])
    if len(ws) < 4:
        raise PowerError(f"only {len(ws)} windows with measured GPU energy: need a longer "
                         "run (or a GPU whose NVML reports energy)")
    xs = [(w["dt"], w["flops"], w["bytes"]) for w in ws]
    ys = [w["e"] for w in ws]
    (active, e_flop, e_byte), sse = nnls(xs, ys)
    mean = sum(ys) / len(ys)
    sst = sum((y - mean) ** 2 for y in ys) or 1.0
    powers = [w["e"] / w["dt"] for w in ws]
    exec_powers = [active + (w["e"] - active * w["dt"]) / w["exec"] for w in ws if w["exec"] > 0]
    if idle:
        gpu_idle = min(sum(idle) / len(idle), active)
    else:   # no idle measurement: keep the default idle-to-active ratio
        gpu_idle = active * params["compute"]["idle_w"] / params["compute"]["active_w"]
    peak = gpu_peak_w or max(exec_powers)
    comp_cap, sram_cap = params["compute"]["cap_w"], params["sram"]["cap_w"]
    k = (comp_cap + sram_cap) / peak          # GPU watts -> design-point watts
    r = sram_cap / (comp_cap + sram_cap)      # SRAM share of the static power
    if sram_byte_share is None:
        # Same share for the per-byte energy. A larger share (0.5) pinned SRAM at its
        # cap on A100 decode steps and lost about a fifth of the measured power.
        sram_byte_share = r
    logic = {
        "compute": {"idle_w": k * gpu_idle * (1 - r), "active_w": k * active * (1 - r),
                    "e_flop_j": k * e_flop, "e_byte_j": k * e_byte * (1 - sram_byte_share),
                    "cap_w": comp_cap},
        "sram": {"idle_w": k * gpu_idle * r, "active_w": k * active * r,
                 "e_flop_j": 0.0, "e_byte_j": k * e_byte * sram_byte_share,
                 "cap_w": sram_cap},
    }
    report = {
        "windows": len(ws), "window_s": window_s,
        "gpu_fit": {"active_w": active, "e_flop_j": e_flop, "e_byte_j": e_byte},
        "gpu_idle_w": gpu_idle, "gpu_peak_w": peak,
        "gpu_window_power_w": {"min": min(powers), "mean": sum(powers) / len(powers),
                               "max": max(powers)},
        "gpu_exec_power_w": {"min": min(exec_powers),
                             "mean": sum(exec_powers) / len(exec_powers),
                             "max": max(exec_powers)},
        "exec_share": sum(w["exec"] for w in ws) / sum(w["dt"] for w in ws),
        "r2": 1.0 - sse / sst,
        "mean_abs_error_w": sum(abs(y - sum(c * x for c, x in zip((active, e_flop, e_byte), xr)))
                                / xr[0] for xr, y in zip(xs, ys)) / len(ws),
        "scale_to_design": k, "sram_byte_share": sram_byte_share,
    }
    return logic, report


# --------------------------------------------------------------------- CLI
def cmd_run(a):
    override = json.load(open(a.params)) if a.params else {}
    if a.n_layers:
        override.setdefault("stack", {})["n_layers"] = a.n_layers
    params = merge_params(DEFAULT_PARAMS, override)
    n = params["stack"]["n_layers"]
    if a.gpgpusim_config:
        # Same channel count as the simulator, whose energy report
        # (collect_results.py) charges background and refresh per channel.
        n_mem = int(prep.read_config_option(a.gpgpusim_config, "-gpgpu_n_mem"))
        if n_mem % n:
            raise PowerError(f"-gpgpu_n_mem {n_mem} is not divisible by {n} layers")
        params["stack"]["channels_per_layer"] = n_mem // n
    rows, meta = load_run(a.run_dir)
    placement = prep.read_placement(a.placement, a.placement_id, n) if a.placement else None
    trefi = prep.read_refresh(a.refresh, a.controller, n) if a.refresh else None
    cb = prep.parse_class_bytes(a.class_bytes) if a.class_bytes else None
    steps, info = compute_steps(rows, meta, params, placement, trefi, cb)
    info.update(run_dir=a.run_dir, placement_id=a.placement_id if a.placement else "interleaved",
                controller=a.controller if a.refresh else "uniform")
    st, _ = write_outputs(a.out, steps, info, params, a.dt)
    for name, t, share, avg in st:
        print(f"{name:8s} {t:9.2f} s ({share:5.1%})  compute {avg[0]:6.1f} W  sram {avg[1]:5.1f} W"
              f"  dram/die " + " ".join(f"{x:5.2f}" for x in avg[2:]))
    return 0


def cmd_calibrate(a):
    params = merge_params(DEFAULT_PARAMS, json.load(open(a.params)) if a.params else {})
    logic, report = calibrate([load_run(d) for d in a.run_dir], params, a.window,
                              a.gpu_peak_w, a.sram_byte_share)
    with open(a.out, "w") as f:
        json.dump(logic, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"wrote {a.out}: pass it to `run --params`")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--run-dir", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--params", help="JSON overriding DEFAULT_PARAMS groups")
    r.add_argument("--n-layers", type=int)
    r.add_argument("--gpgpusim-config",
                   help="the simulator's gpgpusim.config for step 9: sets channels per die "
                        "to its -gpgpu_n_mem / layers (default: channels_per_layer = 8)")
    r.add_argument("--placement", help="placement.csv (stack3d_prep format)")
    r.add_argument("--placement-id", default="A")
    r.add_argument("--refresh", help="refresh_per_layer.csv (stack3d_prep format)")
    r.add_argument("--controller", default="per-layer")
    r.add_argument("--class-bytes", help="weights=..,local_kv=..,global_kv=.. (relaxed-row "
                   "fractions; default: peak footprint in the run)")
    r.add_argument("--dt", type=float, default=0.1, help="power_trace.csv bin, seconds")
    c = sp.add_parser("calibrate")
    c.add_argument("--run-dir", required=True, nargs="+")
    c.add_argument("--out", required=True)
    c.add_argument("--params")
    c.add_argument("--window", type=float, default=2.0,
                   help="seconds per fit window (the NVML energy counter moves about every "
                        "65 ms, so short windows are noisy)")
    c.add_argument("--gpu-peak-w", type=float,
                   help="GPU power that maps to the design-point cap (default: the highest "
                        "power while executing over the fit windows)")
    c.add_argument("--sram-byte-share", type=float,
                   help="share of the per-byte energy given to the SRAM strip "
                        "(default: SRAM's share of the power caps)")
    a = p.parse_args(argv)
    try:
        return {"run": cmd_run, "calibrate": cmd_calibrate}[a.cmd](a)
    except (PowerError, prep.PrepError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
