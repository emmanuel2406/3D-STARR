#!/usr/bin/env python3
"""Step 9 on Modal, the part that runs inside a container. stack3d/scripts/step9_modal.py calls it through
`modal run stack3d/modal_app/starr.py::cpu`; run that one, not this file.

  survey    step 6 on many designs, to choose one: die temperatures of every design, hottest first
  prep      step 6 on one design, then the simulator inputs of every placement x controller, and a manifest
  progress  how far every simulation of a design is, read from the simulator logs on the volume
  collect   collect_results.py over every finished run of a design, then slowdown and energy per run

Everything is written under /data/runs/<tag>/ (inputs, manifest, results CSV); the simulations themselves are
in /data/runs/sim/<tag>/<design>/<run>/.

Runs of one design (prep writes them to the manifest):
  baseline                       refresh off, data where the trace has it
  <placement>__<controller>      refresh intervals from step 6
  <placement>__stack_wide_<k>x   the stack-wide inputs with every die fixed at k times the base rate. These are
                                 reference points: step 6 did not choose the rate, so a hot die may be refreshed
                                 too rarely.
"""
import argparse
import collections
import csv
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "stack3d", "tools"))
from stack3d_prep import dram_mhz, ns_to_cycles  # noqa: E402

RUNS = "/data/runs"
TRACES = "/data/traces"
BUILD = os.environ.get("STACK3D_BUILD", "/build")
PLACEMENTS = "interleaved,all_kv_hot,all_kv_cold,global_kv_hot_local_random,local_kv_hot_global_random"
CONTROLLERS = "stack_wide,per_layer,per_layer_relaxed"
BEGIN, END = "==== step9 begin", "==== step9 end"       # step9_modal.py prints what is between these lines


def sim_config(name):
    return f"{BUILD}/patched/accel-sim-framework/gpu-simulator/gpgpu-sim/configs/tested-cfgs/{name}/gpgpusim.config"


def controller(args):
    """Run controller.py steady; print its last lines without the warnings."""
    r = subprocess.run([sys.executable, "stack3d/controller/controller.py", "steady", *args], cwd=REPO,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = [l for l in r.stdout.splitlines() if not l.startswith("warning")]
    print("\n".join(lines[-3:] if r.returncode == 0 else lines[-40:]), flush=True)
    if r.returncode:
        sys.exit("controller.py failed")


# ------------------------------------------------------------------------- survey
def cmd_survey(a):
    out = a.out or f"{RUNS}/{a.tag}/step6_survey"
    args = ["--net", a.net, "--run-dir", a.run_dir, "--power-params", a.power_params, "--phases", a.phase,
            "--placements", a.placements, "--controllers", a.controllers, "--out", out,
            "--gpgpusim-config", sim_config(a.config)]
    if a.only:
        args += ["--only", a.only]
    if a.seeds:
        args += ["--seeds", a.seeds]
    controller(args)
    temps = collections.defaultdict(list)      # design -> temperature of each die: stock placement, stack-wide refresh
    with open(f"{out}/refresh_per_layer.csv") as f:
        for r in csv.DictReader(f):
            if r["placement"] == "interleaved" and r["controller"] == "stack_wide":
                temps[r["tag"]].append(float(r["hottest_C"]))
    order = sorted(temps, key=lambda d: -max(temps[d]))
    print(f"{len(temps)} designs, {sum(max(t) > 85 for t in temps.values())} with a die above 85 C "
          f"(interleaved data, stack-wide refresh, phase {a.phase}); die temperatures in C, in the order of the dies:")
    for d in order[:a.top]:
        print("  %-22s %s" % (d, " ".join("%.1f" % t for t in temps[d])))
    if len(order) > a.top:
        print("  ...\n  %-22s %s   (coolest)" % (order[-1], " ".join("%.1f" % t for t in temps[order[-1]])))
    with open(f"{out}/skipped.csv") as f:
        skipped = list(csv.DictReader(f))
    print(f"skipped cases: {len(skipped)}", skipped[:2] if skipped else "")
    print("step 6 output:", out)


# --------------------------------------------------------------------------- prep
def cmd_prep(a):
    root = f"{RUNS}/{a.tag}"
    cfg = sim_config(a.config)
    s6 = f"{root}/step6_{a.design}"
    controller(["--net", f"{a.net}/{a.design}.npz", "--run-dir", a.run_dir, "--power-params", a.power_params,
                "--phases", a.phase, "--placements", a.placements, "--controllers", a.controllers,
                "--out", s6, "--stack3d", "--gpgpusim-config", cfg])
    d = f"{s6}/stack3d/{a.design}/{a.phase}"
    with open(f"{d}/args.json") as f:
        s = json.load(f)
    n = s["n_layers"]
    mhz = dram_mhz(cfg)
    print("dies", n, "channels per die", s["channels_per_layer"], "bytes per die", s["layer_capacity"],
          "tRFC ns", s["tRFC_ns"], "unused rows", s["unused_rows"], "DRAM MHz", mhz)
    key = {(c["placement"], c["controller"]): k for k, c in s["configs"].items()}
    man = {"design": a.design, "tag": a.tag, "config": a.config, "trace": a.trace, "n_layers": n, "dram_mhz": mhz,
           "phase": a.phase, "run_dir": a.run_dir, "power_params": a.power_params,
           "layer_args": f"--layer-simulation --layer-classes {a.layer_classes}", "layer_classes": a.layer_classes,
           "runs": {"baseline": {"opts": [f"-stack3d_n_layers {n}", "-stack3d_refresh_mode 0"], "files": []}}}
    for pl in a.placements.split(","):
        for ct in a.controllers.split(","):
            k = key[(pl, ct)]
            c = s["configs"][k]
            name = f"{pl}__{ct}"
            out = f"{root}/inputs/{a.design}/{name}"
            os.makedirs(out, exist_ok=True)
            cmd = [sys.executable, "stack3d/tools/stack3d_prep.py", "--gpgpusim-config", cfg,
                   "--ranges", f"{TRACES}/{a.trace}/ranges.csv", "--placement", f"{d}/placement.csv", "--placement-id", k,
                   "--refresh", f"{d}/refresh_per_layer.csv", "--controller", k, "--class-bytes", c["class_bytes"],
                   "--layer-capacity", str(int(s["layer_capacity"])), "--n-layers", str(n),
                   "--unused-rows", s["unused_rows"], "--tRFC-ns", str(s["tRFC_ns"]), "--out", out]
            if c.get("placement_units"):
                cmd += ["--placement-units", f"{d}/placement_units.csv"]
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
            if r.returncode:
                sys.exit(f"stack3d_prep.py failed for {name}:\n{r.stdout[-400:]}\n{r.stderr[-400:]}")
            man["runs"][name] = entry(out, n, key=k, keeps_up=c["refresh_keeps_up"], units=c.get("placement_units", []),
                                      refresh_W=round(sum(c["refresh_W_per_layer"]), 3))
    for pl in a.placements.split(","):
        src = man["runs"].get(f"{pl}__stack_wide")
        for rate in [int(x) for x in a.fixed_rates.split(",") if x] if src else []:
            name = f"{pl}__stack_wide_{rate}x"
            out = f"{root}/inputs/{a.design}/{name}"
            if os.path.isdir(out):
                shutil.rmtree(out)
            shutil.copytree(src["dir"], out)
            cyc = ns_to_cycles(a.base_trefi_ns / rate, mhz)
            lines = []
            with open(f"{src['dir']}/stack3d_refresh.cfg") as f:
                for l in f:
                    x = l.split()
                    if l[:1].isdigit():
                        if x[1] != x[2]:
                            sys.exit(f"{src['dir']}: stack-wide refresh has two rates on a die")
                        l = f"{x[0]} {cyc} {cyc} {x[3]}\n"
                    lines.append(l)
            with open(f"{out}/stack3d_refresh.cfg", "w") as f:
                f.write("".join(lines))
            man["runs"][name] = entry(out, n, key=src["key"], keeps_up=None, units=src["units"], fixed_rate=rate)
    with open(f"{root}/manifest_{a.design}.json", "w") as f:
        json.dump(man, f, indent=1)
    print(f"{len(man['runs'])} runs -> {root}/manifest_{a.design}.json")
    for k, v in man["runs"].items():
        if k != "baseline":
            print("%-46s keeps_up=%-5s tREFI per die (strong, relaxed, relaxed share)=%s pieces=%s kv per die=%s" % (
                k, v["keeps_up"], v["trefi"], v["units"], v["kv_ranges_per_die"]))


def entry(out, n_layers, **more):
    """Manifest entry of one prepared run: the simulator options and files, and what the files say."""
    with open(f"{out}/stack3d.config") as f:
        opts = [l.strip() for l in f if l.startswith("-")]
    files = [f for f in ("stack3d_refresh.cfg", "stack3d_placement.map")
             if os.path.exists(f"{out}/{f}") and any(f in o for o in opts)]
    with open(f"{out}/stack3d_refresh.cfg") as f:
        trefi = [[int(x[1]), int(x[2]), float(x[3])] for x in (l.split() for l in f if l[:1].isdigit())]
    per_die = collections.defaultdict(lambda: [0.0] * n_layers)     # class -> address ranges on each die
    if os.path.exists(f"{out}/stack3d_placement.map"):
        with open(f"{out}/stack3d_placement.map") as f:
            for l in f:
                x = l.split()
                if l.startswith("#") or len(x) < 4 or x[3] == "*":
                    continue
                for i, v in enumerate(x[3:]):
                    per_die[x[2]][i] += float(v)
    return dict(more, opts=opts, files=files, dir=out, trefi=trefi,
                kv_ranges_per_die={c: [round(v, 2) for v in vs] for c, vs in per_die.items()})


# ----------------------------------------------------------------------- progress
def read_segment(seg_dir):
    """One segment's sim.log: kernels in its list, simulator wall time (s) at the end of each finished kernel,
    and thread blocks started / grid size of the kernel that is running."""
    log = f"{seg_dir}/sim.log"
    if not os.path.exists(log):
        return None
    klist = f"{seg_dir}/trace/kernelslist.g"
    n = sum(1 for l in open(klist) if "kernel-" in l) if os.path.exists(klist) else 0
    t_re = re.compile(rb"gpgpu_simulation_time = .*\((\d+) sec\)")
    g_re = re.compile(rb"-grid dim = \((\d+),(\d+),(\d+)\)")
    fin, ended, pending, grid, blocks = [], False, False, 0, 0
    with open(log, "rb") as f:
        for line in f:
            if line.startswith(b"thread block = "):
                blocks += 1
            elif line.startswith(b"Processing kernel"):
                blocks = grid = 0
            elif line.startswith(b"-grid dim"):
                m = g_re.search(line)
                if m:
                    grid = int(m.group(1)) * int(m.group(2)) * int(m.group(3))
            elif line.startswith(b"kernel_launch_uid = "):
                pending = True
            elif pending and line.startswith(b"gpgpu_simulation_time"):
                m = t_re.search(line)
                if m:
                    fin.append(int(m.group(1)))
                    pending = False
            elif b"exit detected" in line:
                ended = True
    cfgs = glob.glob(f"{seg_dir}/*.config")
    start = min(os.path.getmtime(p) for p in cfgs) if cfgs else os.path.getmtime(log)
    return dict(n=n, fin=fin, ended=ended, grid=grid, blocks=blocks, start=start, last=os.path.getmtime(log))


def cmd_progress(a):
    root = f"{RUNS}/sim/{a.tag}/{a.design}"
    segs = ["prologue"] + [f"layer_class{i}" for i in range(a.layer_classes)] + ["epilogue"]
    print("now", time.strftime("%H:%M:%S", time.gmtime()), "UTC;", root)
    runs = {}
    for run in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        d = f"{root}/{run}"
        s = {x: read_segment(f"{d}/{x}") for x in segs}
        if any(v is None for v in s.values()):
            runs[run] = None
            continue
        runs[run] = dict(segs=s, done=os.path.exists(f"{d}/aggregate.log"), now=max(v["last"] for v in s.values()))
    ref = runs.get("baseline")          # when the baseline has finished, its kernel times scale the other runs
    res = []
    for run, r in runs.items():
        if r is None:
            print(f"{run:46s} not started")
            continue
        est, txt = [], []
        for x in segs[1:]:
            g = r["segs"][x]
            k = len(g["fin"])
            tag = x.replace("layer_class", "L")[:3]
            if g["ended"]:
                e = g["fin"][-1] if g["fin"] else 0
                est.append(e)
                txt.append(f"{tag} end {e / 60:.0f}m")
                continue
            elapsed = r["now"] - g["start"]
            t_fin = g["fin"][-1] if g["fin"] else 0
            G, B = g["grid"], g["blocks"]
            # share of the running kernel that is done, for a big kernel only: about 54 "thread block" lines
            # are printed as a kernel starts on SM80_A100, before any block has finished
            f = min(max((B - 54) / G, 0.01), 1.0) if G > 216 else None
            rg = ref["segs"][x] if ref else None
            if rg and rg["ended"] and len(rg["fin"]) > k:
                dk = rg["fin"][k] - (rg["fin"][k - 1] if k else 0)
                prog = (rg["fin"][k - 1] if k else 0) + (f if f is not None else 0.5) * dk
                e = elapsed * rg["fin"][-1] / max(prog, 1.0)
            elif f is not None and k >= g["n"] - 2:
                e = t_fin + (elapsed - t_fin) / f
            else:
                e = float("nan")
            est.append(e)
            txt.append(f"{tag} {k}/{g['n']}" + (f" blk {B}/{G} {(elapsed - t_fin) / 60:.0f}m" if G > 216 else ""))
        el = (r["now"] - min(v["start"] for v in r["segs"].values())) / 3600
        ok = [e for e in est if e == e]
        total = max(ok) / 3600 if ok else float("nan")
        unsure = "+?" if len(ok) < len(est) else ""
        res.append((run, el, total, r["done"]))
        cyc = ""
        if r["done"]:
            for line in open(f"{root}/{run}/aggregate.log", "rb"):
                if line.startswith(b"gpu_tot_sim_cycle"):
                    cyc = " cycles=" + line.split(b"=")[1].strip().decode()
        print(f"{run:46s} {'DONE' if r['done'] else '    '} el={el:4.2f}h est={total:4.1f}h{unsure:2s}{cyc} | " + " | ".join(txt))
    ok = sorted(x[2] for x in res if x[2] == x[2])
    print(f"SUMMARY done {sum(x[3] for x in res)}/{len(runs)} started {len(res)}"
          + (f" est_total min/median/max = {ok[0]:.1f}/{ok[len(ok) // 2]:.1f}/{ok[-1]:.1f} h" if ok else "")
          + (f" elapsed {max(x[1] for x in res):.2f} h" if res else ""))


# ------------------------------------------------------------------------ collect
def cmd_collect(a):
    root = f"{RUNS}/{a.tag}"
    logs = sorted(glob.glob(f"{RUNS}/sim/{a.tag}/{a.design}/*/aggregate.log"))
    if not logs:
        sys.exit("no finished run")
    with open(f"{root}/manifest_{a.design}.json") as f:
        man = json.load(f)
    n = man.get("n_layers") or int(re.match(r"N(\d+)", a.design).group(1))
    mhz = man.get("dram_mhz") or dram_mhz(sim_config(man["config"]))
    out = f"{root}/sim_results_{a.design}.csv"
    r = subprocess.run([sys.executable, "stack3d/tools/collect_results.py", "--n-layers", str(n), "--layer-map", "block",
                        "--dram-mhz", str(mhz), *logs, "--csv", out], cwd=REPO, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"collect_results.py failed:\n{r.stdout[-800:]}\n{r.stderr[-800:]}")
    with open(out) as f:
        rows = list(csv.DictReader(f))
    name = lambda r: r["log"].split("/")[-2]
    num = lambda v: float(v) if v not in ("", None) else 0.0
    base = next((r for r in rows if name(r) == "baseline"), None)
    missing = sorted(set(man["runs"]) - {name(r) for r in rows})
    print(f"{len(rows)} runs, all finished: {all(r['finished'] == 'True' for r in rows)} -> {out}")
    if missing:
        print("no aggregate.log yet:", " ".join(missing))
    print("%-46s %12s %10s %12s %10s  %s" % ("run", "cycles", "slowdown", "memory mJ", "refresh mJ", "refreshes per die"))
    for r in rows:
        slow = "%9.2f%%" % (100.0 * (int(r["tot_cycles"]) / int(base["tot_cycles"]) - 1)) if base else ""
        print("%-46s %12s %10s %12.1f %10.2f  %s" % (
            name(r), r["tot_cycles"], slow, num(r.get("E_total_uJ")) / 1e3, num(r.get("E_ref_uJ")) / 1e3,
            "/".join(r.get(f"n_ref_L{l}") or "0" for l in range(n))))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, design=True):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        q.add_argument("--tag", default="step9_gemma3", help="folder under /data/runs and /data/runs/sim")
        if design:
            q.add_argument("--design", required=True, help="step 2 design name, e.g. N04_kz1p5_h2500")
        return q

    for q in (add("survey", cmd_survey, design=False), add("prep", cmd_prep)):
        q.add_argument("--net", default=f"{RUNS}/thermal/sweep/net", help="step 2 design files")
        q.add_argument("--run-dir", default=f"{RUNS}/cal_gemma3_270m/chat", help="step 4a serving run")
        q.add_argument("--power-params", default="stack3d/power/logic_params_a100.json", help="step 5 logic fit")
        q.add_argument("--phase", default="decode")
        q.add_argument("--placements", default=PLACEMENTS)
        q.add_argument("--controllers", default=CONTROLLERS)
        q.add_argument("--config", default="SM80_A100", help="simulator config (tested-cfgs/<name>)")
    q = sub.choices["survey"]
    q.add_argument("--only", default="^N04_", help="regex on design names")
    q.add_argument("--seeds", default="", help="seeds of the random placements, e.g. 0,1,2,3,4")
    q.add_argument("--top", type=int, default=12, help="designs to print")
    q.add_argument("--out", default="", help="default /data/runs/<tag>/step6_survey")
    q = sub.choices["prep"]
    q.add_argument("--trace", default="trace_gemma3_270m_b1_c2048", help="step 4b trace on starr-traces")
    q.add_argument("--layer-classes", type=int, default=3, help="run_trace.py --layer-classes")
    q.add_argument("--fixed-rates", default="1,2", help="also stack-wide at these multiples of the base rate ('' = none)")
    q.add_argument("--base-trefi-ns", type=float, default=3900.0, help="refresh interval at 1x (DDR5: 3.9 us)")
    add("progress", cmd_progress).add_argument("--layer-classes", type=int, default=3)
    add("collect", cmd_collect)
    a = p.parse_args(argv)
    print(BEGIN, a.cmd, flush=True)
    a.fn(a)
    print(END, flush=True)


if __name__ == "__main__":
    main()
