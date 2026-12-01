#!/usr/bin/env python3
"""Per-HBM-stack refresh experiments on a real Llama-3.1-8B layer (H200).

The pre-collected trace is a ~256-token PREFILL layer (rotary over 255 tokens).

Refresh domain = one HBM stack. The SM90_H200 config has 48 channels; with
-stack3d_n_layers 6 and the 'block' map, stack s owns channels 8s..8s+7.

Stack temperatures are ASSUMED (an illustrative gradient, see STACK_TEMPS_C);
the closed loop with MFIT replaces them later. tREFI per stack follows Eq 1:
    tREFI(T) = 3.9 us / 2^k,  k = ceil((T - 85) / 10), k >= 0
Relaxed (KV) rows are capped at 3.9 us. tRFC = 280 ns. Real, unscaled times.

  hbm_stacks.py --list
  hbm_stacks.py -j 9 [--only perstack,stackwide] [--work DIR]
  hbm_stacks.py --collect            (results.csv + summary.md from finished runs)

Runs are resumable: finished segments and scenarios are not redone.

--parallel-kernels   one process per kernel (needs a passing run_trace.py validate
                     record for this trace + config, or --force)
--layer-simulation   simulate one layer per layer class and scale (multi-layer traces)
"""
import argparse
import math
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "stack3d", "tools"))
import collect_results as cr  # noqa: E402
import run_trace as rt  # noqa: E402

BUILD = os.environ.get("STACK3D_BUILD", os.path.join(REPO, "..", "3D-STARR-build"))
SIM = os.path.join(BUILD, "patched", "accel-sim-framework", "gpu-simulator")
WORK_DEFAULT = os.path.join(BUILD, "hbm-stacks")

N_STACKS = 6
DRAM_MHZ = 3106.0                       # SM90_H200 -gpgpu_clock_domains, 4th field
TREFI_NS = 3900.0
TRFC_NS = 280.0
STACK_TEMPS_C = [97, 91, 88, 84, 80, 78]  # ASSUMED gradient: stack 0 hottest
KV_RELAXED_FRAC = 0.30                    # assumed share of rows holding KV (identity placement)


def cyc(ns):
    return int(round(ns * DRAM_MHZ / 1000.0))


def eq1_trefi_ns(t_c):
    k = max(0, math.ceil((t_c - 85) / 10))
    return TREFI_NS / (2 ** k)


PER_STACK_NS = [eq1_trefi_ns(t) for t in STACK_TEMPS_C]   # [975, 1950, 1950, 3900, 3900, 3900]
RHO = [TRFC_NS / x for x in PER_STACK_NS]


def refresh_rows(strong_ns, relaxed_frac):
    """Per-stack (trefi_s, trefi_r, f) in DRAM cycles; relaxed rows capped at 3.9 us."""
    return [(cyc(s), cyc(max(s, TREFI_NS)), f) for s, f in zip(strong_ns, relaxed_frac)]


def norm(v):
    s = sum(v)
    return [x / s for x in v]


# ---------------------------------------------------------------- scenarios
# placement: dict class -> shares (None = identity)
BW_WEIGHTED = norm([1 - r for r in RHO])        # stripe weights by bandwidth left
SCENARIOS = {
    "off": dict(refresh=None, placement={},
                about="no refresh (stock DRAM timing)"),
    "uniform39": dict(refresh=refresh_rows([TREFI_NS] * 6, [0] * 6), placement={},
                      about="every stack at 3.9 us (ignores temperature; reference)"),
    "stackwide": dict(refresh=refresh_rows([min(PER_STACK_NS)] * 6, [0] * 6), placement={},
                      about="one controller: every stack at the hottest stack's rate"),
    "perstack": dict(refresh=refresh_rows(PER_STACK_NS, [0] * 6), placement={},
                     about="each stack at its own Eq 1 rate"),
    "perstack_pb": dict(refresh=refresh_rows(PER_STACK_NS, [0] * 6), placement={}, mode=2,
                        about="per-stack, per-bank REF (REFpb, tRFCpb = tRFC/2)"),
    "perstack_relaxed": dict(refresh=refresh_rows(PER_STACK_NS, [KV_RELAXED_FRAC] * 6),
                             placement={},
                             about=f"per-stack + KV rows ({KV_RELAXED_FRAC:.0%}) capped at 3.9 us"),
    "perstack_w_cool": dict(refresh=refresh_rows(PER_STACK_NS, [0] * 6),
                            placement={"weights": [0, 0, 0, 1 / 3, 1 / 3, 1 / 3]},
                            about="per-stack + weights only on the 3 cool stacks"),
    "perstack_w_bw": dict(refresh=refresh_rows(PER_STACK_NS, [0] * 6),
                          placement={"weights": BW_WEIGHTED},
                          about="per-stack + weights striped by bandwidth left (1-rho)"),
    "perstack_kv_hot": dict(
        refresh=refresh_rows(PER_STACK_NS, [2 * KV_RELAXED_FRAC] * 3 + [0] * 3),
        placement={"global_kv": [1 / 3, 1 / 3, 1 / 3, 0, 0, 0], "weights": BW_WEIGHTED},
        about="per-stack + KV (relaxed) on hot stacks, weights by bandwidth left"),
}


# ---------------------------------------------------------------- running
def run_dir(work, name):
    return os.path.join(work, "runs", name)


def finished(d):
    log = os.path.join(d, "aggregate.log")
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        f.seek(max(0, os.path.getsize(log) - 4096))
        return b"*** exit detected ***" in f.read()


def write_placement(path, ranges_csv, placement):
    n = 0
    with open(path, "w") as f:
        for line in open(ranges_csv).read().splitlines()[1:]:
            s, e, cls, _ = line.split(",")
            sh = placement.get(cls)
            tail = "*" if sh is None else " ".join(f"{x:.6f}" for x in sh)
            f.write(f"0x{s} 0x{e} {cls} {tail}\n")
            n += sh is not None
    return n


def scenario_inputs(work, name, sc, ranges_csv):
    """Simulator option lines and support files for one scenario."""
    d = run_dir(work, name)
    os.makedirs(d, exist_ok=True)
    opts = ["-gpgpu_simple_dram_model 0", "-gpgpu_n_chiplet_partition 1",
            f"-stack3d_n_layers {N_STACKS}", "-stack3d_layer_map block"]
    files = {}
    if sc["refresh"]:
        path = os.path.join(d, "refresh.cfg")
        with open(path, "w") as f:
            f.write("# stack trefi_strong trefi_relaxed relaxed_frac (DRAM cycles)\n")
            for s, (a, b, fr) in enumerate(sc["refresh"]):
                f.write(f"{s} {a} {b} {fr}\n")
        files["refresh.cfg"] = path
        opts += [f"-stack3d_refresh_mode {sc.get('mode', 1)}", "-stack3d_refresh_file refresh.cfg",
                 f"-stack3d_tRFC {cyc(TRFC_NS)}", f"-stack3d_tRFCpb {cyc(TRFC_NS / 2)}"]
    if sc["placement"]:
        if not os.path.exists(ranges_csv):
            raise SystemExit(f"{name}: needs {ranges_csv} (make_variant_traces.py ranges)")
        path = os.path.join(d, "placement.map")
        if write_placement(path, ranges_csv, sc["placement"]):
            files["placement.map"] = path
            opts.append("-stack3d_placement_file placement.map")
    return opts, files


def run_one(work, name, trace_dir, ranges_csv, segs, pool, mode_note):
    d = run_dir(work, name)
    if finished(d):
        return name, "cached"
    opts, files = scenario_inputs(work, name, SCENARIOS[name], ranges_csv)
    agg = rt.execute(segs, trace_dir, os.path.join(d, "segments"), "SM90_H200", opts, files,
                     None, N_STACKS, "block", mode_note, pool=pool)
    shutil.copy(os.path.join(d, "segments", "aggregate.log"), os.path.join(d, "aggregate.log"))
    return name, f"cycles={agg['tot_cycles']}"


def collect(work):
    rows = []
    for name in SCENARIOS:
        d = run_dir(work, name)
        if not finished(d):
            continue
        r = cr.parse_log(os.path.join(d, "aggregate.log"), N_STACKS, "block")
        e = cr.dram_energy(r, N_STACKS, "block", DRAM_MHZ,
                           refresh_mode=SCENARIOS[name].get("mode", 1))
        rows.append((name, r, e))
    if not rows:
        print("no finished runs")
        return
    base = {n: r["tot_cycles"] for n, r, _ in rows}
    out_csv = os.path.join(work, "results.csv")
    with open(out_csv, "w") as f:
        hdr = ["scenario", "cycles", "slowdown_vs_off", "speedup_vs_stackwide",
               "E_ref_uJ", "E_ref_rel_stackwide", "E_dram_uJ", "translated"]
        hdr += [f"rho_S{s}" for s in range(N_STACKS)] + [f"share_S{s}" for s in range(N_STACKS)]
        f.write(",".join(hdr) + "\n")
        for name, r, e in rows:
            tot_b = sum(r["bytes_layer"]) or 1
            ref = sum(e["ref"])
            sw_ref = next((sum(ee["ref"]) for n, _, ee in rows if n == "stackwide"), None)
            vals = [name, r["tot_cycles"],
                    f"{r['tot_cycles'] / base['off']:.4f}" if "off" in base else "",
                    f"{base['stackwide'] / r['tot_cycles']:.4f}" if "stackwide" in base else "",
                    f"{ref * 1e6:.2f}",
                    f"{ref / sw_ref:.3f}" if sw_ref else "",
                    f"{sum(e['total']) * 1e6:.1f}",
                    (r["placement"] or (0,))[0]]
            vals += [f"{x:.4f}" for x in r.get("rho_layer", [0] * N_STACKS)]
            vals += [f"{b / tot_b:.3f}" for b in r["bytes_layer"]]
            f.write(",".join(str(v) for v in vals) + "\n")
    with open(os.path.join(work, "summary.md"), "w") as f:
        f.write("# Per-HBM-stack refresh on one Llama-3.1-8B prefill layer (~256 tokens, H200 config)\n\n")
        f.write(f"Assumed stack temperatures (C): {STACK_TEMPS_C}; Eq 1 tREFI (ns): "
                f"{PER_STACK_NS}; tRFC {TRFC_NS} ns; DRAM {DRAM_MHZ} MHz.\n\n")
        f.write("| scenario | what | cycles | vs off | vs stack-wide | refresh energy vs stack-wide | "
                "measured rho per stack | byte share per stack |\n|---|---|---|---|---|---|---|---|\n")
        for name, r, e in rows:
            tot_b = sum(r["bytes_layer"]) or 1
            sw_ref = next((sum(ee["ref"]) for n, _, ee in rows if n == "stackwide"), None)
            f.write(f"| {name} | {SCENARIOS[name]['about']} | {r['tot_cycles']} | "
                    f"{r['tot_cycles'] / base['off']:.3f}x | "
                    f"{base['stackwide'] / r['tot_cycles'] if 'stackwide' in base else float('nan'):.3f}x | "
                    f"{(sum(e['ref']) / sw_ref) if sw_ref else float('nan'):.2f} | "
                    f"{' '.join(f'{x:.3f}' for x in r.get('rho_layer', []))} | "
                    f"{' '.join(f'{b / tot_b:.2f}' for b in r['bytes_layer'])} |\n")
    print(open(os.path.join(work, "summary.md")).read())
    print(f"wrote {out_csv}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work", default=WORK_DEFAULT)
    p.add_argument("--trace-dir", default=None, help="default: <work>/traces/layer0")
    p.add_argument("--ranges", default=None, help="default: <work>/layer0_ranges.csv")
    p.add_argument("-j", type=int, default=4)
    p.add_argument("--only", default="")
    p.add_argument("--list", action="store_true")
    p.add_argument("--collect", action="store_true")
    p.add_argument("--parallel-kernels", action="store_true")
    p.add_argument("--layer-simulation", action="store_true")
    p.add_argument("--layer-classes", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--validate", action="store_true",
                   help="validate --parallel-kernels on this trace (refresh off and per-stack)")
    a = p.parse_args()
    trace_dir = a.trace_dir or os.path.join(a.work, "traces", "layer0")
    ranges = a.ranges or os.path.join(a.work, "layer0_ranges.csv")
    names = [n for n in SCENARIOS if not a.only or n in a.only.split(",")]
    if a.list:
        print(f"stack temps {STACK_TEMPS_C} -> tREFI ns {PER_STACK_NS} -> rho {[round(r, 3) for r in RHO]}")
        for n in names:
            print(f"{n:18s} {SCENARIOS[n]['about']}")
        return
    if a.collect:
        collect(a.work)
        return
    if a.validate:
        def one(name):
            opts, files = scenario_inputs(a.work, f"validate_{name}", SCENARIOS[name], ranges)
            argv = ["validate", "--trace-dir", trace_dir, "--work", os.path.join(a.work, "validate"),
                    "--name", name, "-j", str(max(2, a.j // 2)), "--n-layers", str(N_STACKS)]
            for o in opts:
                argv += ["--opt", o]
            for k, v in files.items():
                argv += ["--file", f"{k}={v}"]
            return name, rt.main(argv)
        with ThreadPoolExecutor(max_workers=2) as ex:
            codes = dict(ex.map(one, ["off", "perstack"]))
        recs, ok = rt.validation_status(trace_dir, "SM90_H200")
        print(f"validation exit codes {codes}; parallel kernels allowed: {ok}")
        sys.exit(0 if ok else 2)
    if a.parallel_kernels and not a.force:
        recs, ok = rt.validation_status(trace_dir, "SM90_H200")
        if not ok:
            raise SystemExit("--parallel-kernels needs a passing `run_trace.py validate` for "
                             f"{trace_dir} (records: {len(recs)}); or pass --force")
    segs, info = rt.plan(trace_dir, a.layer_simulation, a.layer_classes, a.parallel_kernels)
    note = f"{info} parallel_kernels={a.parallel_kernels} layer_simulation={a.layer_simulation}"
    print(f"{len(names)} scenarios x {len(segs)} segments, {a.j} processes; {note}", flush=True)
    with ThreadPoolExecutor(max_workers=a.j) as pool, \
            ThreadPoolExecutor(max_workers=len(names)) as outer:
        futs = {n: outer.submit(run_one, a.work, n, trace_dir, ranges, segs, pool, note)
                for n in names}
        for n, f in futs.items():
            print(f"{n}: {f.result()[1]}", flush=True)
    collect(a.work)


if __name__ == "__main__":
    main()
