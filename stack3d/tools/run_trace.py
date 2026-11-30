#!/usr/bin/env python3
"""Run an Accel-Sim trace with optional layer deduplication and per-kernel parallelism.

  run_trace.py run      --trace-dir D --work W [--config SM90_H200] [--opt '-x 1']...
                        [--file refresh.cfg=PATH]... [--layer-simulation [--layer-classes 2]]
                        [--parallel-kernels] [-j 8]
  run_trace.py validate --trace-dir D --work W [same options]   (sequential vs per-kernel)
  run_trace.py plan     --trace-dir D [--layer-simulation ...]  (show what would run)

--layer-simulation
    Finds the repeating layer structure in kernelslist.g (kernel name + grid +
    block signature), simulates the prologue, ONE layer per layer class and the
    epilogue, then scales each layer's cycles and DRAM counters by how many
    layers of that class the pass has. --layer-classes N forces N alternating
    classes (Gemma 2: 2 = local / global attention) when signatures are equal.

--parallel-kernels
    Simulates each kernel in its own process. In trace-driven mode a kernel's
    instructions and addresses come from its own trace, so kernels do not need
    their predecessors' results; only microarchitectural state (L2 contents,
    DRAM row buffers, refresh phase) is lost at kernel boundaries. Cycles add
    up because kernels on one stream run back to back. `validate` measures the
    error against a sequential run; `run --parallel-kernels` refuses to run on a
    trace/config without a passing validation record unless --force is given.

Every mode writes <work>/<name>/aggregate.log in the simulator's own stats
format (gpu_tot_sim_cycle, DRAM[c] and STACK3D_REF lines), so collect_results.py
and the experiment scripts read it like a normal sim.log.
"""
import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import collect_results as cr  # noqa: E402
import make_variant_traces as mvt  # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
BUILD = os.environ.get("STACK3D_BUILD", os.path.join(REPO, "..", "3D-STARR-build"))
EXIT_MARK = b"*** exit detected ***"
DEFAULT_TOL = 0.01  # 1 % on total cycles


# ----------------------------------------------------------------- planning
def read_commands(trace_dir):
    """[(kind, payload)], kind in {memcpy, kernel}; kernels carry their signature."""
    cmds = []
    with open(os.path.join(trace_dir, "kernelslist.g")) as f:
        for line in f:
            line = line.strip()
            if line.startswith("MemcpyHtoD"):
                cmds.append(("memcpy", line))
            elif line.startswith("kernel"):
                _, info = mvt.read_header(os.path.join(trace_dir, line))
                sig = (info.get("name", line), info.get("grid"), info.get("block"))
                cmds.append(("kernel", {"file": line, "sig": sig}))
    return cmds


def detect_layers(sigs, min_repeats=2):
    """Smallest period P and offset o such that sigs[o:o+R*P] is R >= 2 identical
    blocks of length P, maximising covered kernels (R*P), then smallest P, then o."""
    n = len(sigs)
    best = None  # (coverage, -P, -o, P, o, R)
    for p in range(1, n // min_repeats + 1):
        for o in range(0, n - min_repeats * p + 1):
            r = 1
            while o + (r + 1) * p <= n and sigs[o + r * p:o + (r + 1) * p] == sigs[o:o + p]:
                r += 1
            if r >= min_repeats:
                key = (r * p, -p, -o)
                if best is None or key > best[:3]:
                    best = (r * p, -p, -o, p, o, r)
    if best is None:
        return None
    _, _, _, p, o, r = best
    return {"period": p, "offset": o, "repeats": r}


class Segment:
    """Kernels simulated together in one process, with a scale weight."""

    def __init__(self, name, cmds, weight):
        self.name, self.cmds, self.weight = name, cmds, weight

    def kernels(self):
        return [c[1]["file"] for c in self.cmds if c[0] == "kernel"]


def plan(trace_dir, layer_sim=False, layer_classes=1, parallel=False):
    cmds = read_commands(trace_dir)
    kidx = [i for i, c in enumerate(cmds) if c[0] == "kernel"]
    sigs = [cmds[i][1]["sig"] for i in kidx]
    info = {"n_kernels": len(kidx)}
    if layer_sim:
        lay = detect_layers(sigs)
        if lay is None:
            raise SystemExit("--layer-simulation: no repeating layer structure found")
        p, o, r = lay["period"], lay["offset"], lay["repeats"]
        if r % layer_classes:
            raise SystemExit(f"{r} layers are not divisible into {layer_classes} classes")
        info.update(lay, layer_classes=layer_classes)
        # cmd index ranges for prologue / each layer / epilogue (memcpys travel with
        # the kernel that follows them)
        def cmd_range(k0, k1):  # kernels [k0, k1)
            start = 0 if k0 == 0 else kidx[k0 - 1] + 1
            end = kidx[k1 - 1] + 1 if k1 > 0 else 0
            return cmds[start:end]
        segs = []
        if o:
            segs.append(Segment("prologue", cmd_range(0, o), 1))
        for c in range(layer_classes):
            segs.append(Segment(f"layer_class{c}", cmd_range(o + c * p, o + (c + 1) * p),
                                r // layer_classes))
        if o + r * p < len(kidx):
            segs.append(Segment("epilogue", cmd_range(o + r * p, len(kidx)), 1))
        # memcpys inside skipped layers still warm L2: put them all in front
        skipped = [c for c in cmds if c[0] == "memcpy" and
                   not any(c in s.cmds for s in segs)]
        if skipped:
            segs[0].cmds = skipped + segs[0].cmds
    else:
        segs = [Segment("all", cmds, 1)]
    if parallel:
        out = []
        for s in segs:
            pending = []
            for c in s.cmds:
                pending.append(c)
                if c[0] == "kernel":
                    out.append(Segment(f"{s.name}.{c[1]['file'].split('-ctx')[0]}",
                                       pending, s.weight))
                    pending = []
            if pending and out:
                out[-1].cmds += pending
        segs = out
    return segs, info


# --------------------------------------------------------------- execution
def sim_dir():
    return os.path.join(BUILD, "patched", "accel-sim-framework", "gpu-simulator")


def finished(d):
    log = os.path.join(d, "sim.log")
    if not os.path.exists(log):
        return False
    with open(log, "rb") as f:
        f.seek(max(0, os.path.getsize(log) - 4096))
        return EXIT_MARK in f.read()


def prepare_segment(seg, trace_dir, run_root, config, opts, files):
    d = os.path.join(run_root, seg.name)
    if finished(d):
        return d, False
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(os.path.join(d, "trace"))
    sd = sim_dir()
    cfg = os.path.join(sd, "gpgpu-sim", "configs", "tested-cfgs", config)
    for f in os.listdir(cfg):
        shutil.copy(os.path.join(cfg, f), d)
    shutil.copy(os.path.join(sd, "configs", "tested-cfgs", config, "trace.config"), d)
    with open(os.path.join(d, "extra.config"), "w") as f:
        f.write("\n".join(opts) + "\n")
    for name, src in files.items():
        shutil.copy(src, os.path.join(d, name))
    with open(os.path.join(d, "trace", "kernelslist.g"), "w") as f:
        for kind, payload in seg.cmds:
            if kind == "memcpy":
                f.write(payload + "\n")
            else:
                os.symlink(os.path.abspath(os.path.join(trace_dir, payload["file"])),
                           os.path.join(d, "trace", payload["file"]))
                f.write(payload["file"] + "\n")
    return d, True


def run_segment(d):
    cmd = [os.path.join(sim_dir(), "bin", "release", "accel-sim.out"),
           "-trace", os.path.join(d, "trace", "kernelslist.g"),
           "-config", "gpgpusim.config", "-config", "trace.config", "-config", "extra.config"]
    with open(os.path.join(d, "sim.log"), "w") as f:
        p = subprocess.run(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT)
    return p.returncode


# ------------------------------------------------------------- aggregation
DRAM_KEYS = ("n_cmd", "n_nop", "n_act", "n_pre", "n_ref", "n_req", "n_rd", "n_rd_L2_A",
             "n_write", "n_wr_bk")
REF_KEYS = ("n_cmd", "n_ref", "ref_bank_busy", "ref_wait", "ref_blocked_cmds", "n_rd",
            "n_rd_L2_A", "n_wr", "n_wr_WB")


def aggregate(results):
    """results: [(weight, parse_log result)] -> combined result (weighted sums)."""
    agg = {"tot_cycles": 0, "kernels": [], "dram": {}, "ref": {}, "placement": None,
           "finished": True}
    trans = ident = 0
    for w, r in results:
        agg["finished"] &= r["finished"]
        agg["tot_cycles"] += w * (r["tot_cycles"] or 0)
        agg["kernels"] += [(n, c, w) for n, c in r["kernels"]]
        for c, d in r["dram"].items():
            a = agg["dram"].setdefault(c, {k: d[k] for k in ("nbk", "busW", "BL")})
            for k in DRAM_KEYS:
                a[k] = a.get(k, 0) + w * d.get(k, 0)
        for c, d in r["ref"].items():
            a = agg["ref"].setdefault(c, {k: d[k] for k in ("ch", "layer", "nbk", "atom")})
            for k in REF_KEYS:
                a[k] = a.get(k, 0) + w * d.get(k, 0)
        if r["placement"]:
            trans += w * r["placement"][0]
            ident += w * r["placement"][1]
            chunk = r["placement"][2]
            agg["placement"] = (trans, ident, chunk)
    return agg


def write_aggregate_log(path, agg, note):
    """Same line formats collect_results.parse_log reads from a real sim.log."""
    with open(path, "w") as f:
        f.write(f"# stack3d aggregate: {note}\n")
        for name, cyc, w in agg["kernels"]:
            f.write(f"kernel_name = {name}\ngpu_sim_cycle = {cyc * w}\n")
        f.write(f"gpu_tot_sim_cycle = {agg['tot_cycles']}\n")
        for c in sorted(agg["dram"]):
            d = agg["dram"][c]
            f.write(f"DRAM[{c}]: {d['nbk']} bks, busW={d['busW']} BL={d['BL']} CL=0, \n")
            f.write("n_cmd={n_cmd} n_nop={n_nop} n_act={n_act} n_pre={n_pre} "
                    "n_ref_event={n_ref} n_req={n_req} n_rd={n_rd} n_rd_L2_A={n_rd_L2_A} "
                    "n_write={n_write} n_wr_bk={n_wr_bk} bw_util=0\n".format(**d))
        for c in sorted(agg["ref"]):
            d = agg["ref"][c]
            f.write("STACK3D_REF " + " ".join(
                f"{k}={d[k]}" for k in ("ch", "layer", "nbk", "n_cmd", "n_ref",
                                        "ref_bank_busy", "ref_wait", "ref_blocked_cmds",
                                        "n_rd", "n_rd_L2_A", "n_wr", "n_wr_WB", "atom")) + "\n")
        if agg["placement"]:
            t, i, ch = agg["placement"]
            f.write(f"STACK3D_PLACEMENT translated={t} identity={i} chunk={ch}\n")
        if agg["finished"]:
            f.write("GPGPU-Sim: *** exit detected ***\n")


def execute(segs, trace_dir, run_root, config, opts, files, jobs, n_layers, layer_map,
            note, pool=None):
    run_root = os.path.abspath(run_root)  # the simulator runs inside each segment dir
    trace_dir = os.path.abspath(trace_dir)
    os.makedirs(run_root, exist_ok=True)
    dirs = [prepare_segment(s, trace_dir, run_root, config, opts, files) for s in segs]
    todo = [d for d, need in dirs if need]
    if todo:
        if pool is None:
            with ThreadPoolExecutor(max_workers=jobs) as ex:
                list(ex.map(run_segment, todo))
        else:
            list(pool.map(run_segment, todo))
    results = []
    for s, (d, _) in zip(segs, dirs):
        if not finished(d):
            raise SystemExit(f"segment {s.name} did not finish; see {d}/sim.log")
        results.append((s.weight, cr.parse_log(os.path.join(d, "sim.log"), n_layers, layer_map)))
    agg = aggregate(results)
    write_aggregate_log(os.path.join(run_root, "aggregate.log"), agg, note)
    return agg


# --------------------------------------------------------------- validation
def validation_key(trace_dir, config):
    """Validation is per trace and hardware config; options (refresh, placement)
    are recorded with each validation entry, and every entry must pass."""
    h = hashlib.sha1()
    h.update(os.path.realpath(trace_dir).encode())
    h.update(config.encode())
    return h.hexdigest()[:16]


def validation_status(trace_dir, config):
    recs = load_db().get(validation_key(trace_dir, config), [])
    return recs, bool(recs) and all(r["pass"] for r in recs)


def validation_db():
    return os.path.join(BUILD, "parallel_kernels_validation.json")


def load_db():
    try:
        return json.load(open(validation_db()))
    except (OSError, ValueError):
        return {}


def compare(seq, par):
    out = {"cycles_seq": seq["tot_cycles"], "cycles_par": par["tot_cycles"],
           "cycles_rel_err": (par["tot_cycles"] - seq["tot_cycles"]) / seq["tot_cycles"]}
    bs = sum((d["n_rd"] + d["n_rd_L2_A"] + d["n_write"] + d["n_wr_bk"]) for d in seq["dram"].values())
    bp = sum((d["n_rd"] + d["n_rd_L2_A"] + d["n_write"] + d["n_wr_bk"]) for d in par["dram"].values())
    out["dram_accesses_rel_err"] = (bp - bs) / bs if bs else 0.0
    if seq["ref"]:
        rs = sum(d["n_ref"] for d in seq["ref"].values())
        rp = sum(d["n_ref"] for d in par["ref"].values())
        out["n_ref_rel_err"] = (rp - rs) / rs if rs else 0.0
    ks = [c for _, c, _ in seq["kernels"]]
    kp = [c for _, c, _ in par["kernels"]]
    out["per_kernel_rel_err"] = [round((b - a) / a, 4) if a else 0.0 for a, b in zip(ks, kp)]
    return out


# --------------------------------------------------------------------- CLI
def parse_files(items):
    out = {}
    for it in items or []:
        name, path = it.split("=", 1)
        out[name] = os.path.abspath(path)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("run", "validate", "plan"))
    p.add_argument("--trace-dir", required=True)
    p.add_argument("--work", default=os.path.join(BUILD, "runs"))
    p.add_argument("--name", default="run")
    p.add_argument("--config", default="SM90_H200")
    p.add_argument("--opt", action="append", default=[], help="one simulator option line")
    p.add_argument("--file", action="append", default=[], help="name=path copied into run dirs")
    p.add_argument("--layer-simulation", action="store_true")
    p.add_argument("--layer-classes", type=int, default=1)
    p.add_argument("--parallel-kernels", action="store_true")
    p.add_argument("--force", action="store_true", help="skip the validation requirement")
    p.add_argument("--tolerance", type=float, default=DEFAULT_TOL)
    p.add_argument("-j", type=int, default=8)
    p.add_argument("--n-layers", type=int, default=4, help="refresh domains, for stats")
    p.add_argument("--layer-map", default="block")
    a = p.parse_args(argv)
    files = parse_files(a.file)

    if a.cmd == "plan":
        segs, info = plan(a.trace_dir, a.layer_simulation, a.layer_classes, a.parallel_kernels)
        print(json.dumps(info))
        for s in segs:
            print(f"{s.name:40s} weight={s.weight} kernels={len(s.kernels())} "
                  f"memcpys={sum(1 for c in s.cmds if c[0] == 'memcpy')}")
        return 0

    if a.cmd == "validate":
        segs_s, _ = plan(a.trace_dir, a.layer_simulation, a.layer_classes, False)
        segs_p, _ = plan(a.trace_dir, a.layer_simulation, a.layer_classes, True)
        root = os.path.join(a.work, a.name)
        with ThreadPoolExecutor(max_workers=a.j) as pool:
            from concurrent.futures import wait
            f_seq = pool.submit(execute, segs_s, a.trace_dir, os.path.join(root, "sequential"),
                                a.config, a.opt, files, 1, a.n_layers, a.layer_map, "sequential")
            f_par = pool.submit(execute, segs_p, a.trace_dir, os.path.join(root, "parallel"),
                                a.config, a.opt, files, max(1, a.j - 1), a.n_layers,
                                a.layer_map, "parallel-kernels")
            wait([f_seq, f_par])
            seq, par = f_seq.result(), f_par.result()
        res = compare(seq, par)
        res["pass"] = abs(res["cycles_rel_err"]) <= a.tolerance
        res["tolerance"] = a.tolerance
        with open(validation_db() + ".lock", "w") as lk:  # concurrent validations
            fcntl.flock(lk, fcntl.LOCK_EX)
            db = load_db()
            recs = [r for r in db.get(validation_key(a.trace_dir, a.config), [])
                    if r["opts"] != a.opt]
            recs.append(dict(res, trace_dir=os.path.realpath(a.trace_dir), config=a.config,
                             opts=a.opt, layer_simulation=a.layer_simulation))
            db[validation_key(a.trace_dir, a.config)] = recs
            with open(validation_db() + ".tmp", "w") as f:
                json.dump(db, f, indent=1)
            os.replace(validation_db() + ".tmp", validation_db())
        print(json.dumps(res, indent=1))
        return 0 if res["pass"] else 2

    # run
    if a.parallel_kernels and not a.force:
        recs, ok = validation_status(a.trace_dir, a.config)
        if not recs:
            raise SystemExit("--parallel-kernels: no validation for this trace/config; "
                             "run `run_trace.py validate` first (or pass --force)")
        if not ok:
            worst = max(recs, key=lambda r: abs(r["cycles_rel_err"]))
            raise SystemExit(f"--parallel-kernels: validation failed (cycle error "
                             f"{worst['cycles_rel_err']:+.2%}); use sequential mode")
    segs, info = plan(a.trace_dir, a.layer_simulation, a.layer_classes, a.parallel_kernels)
    note = json.dumps(dict(info, parallel_kernels=a.parallel_kernels,
                           layer_simulation=a.layer_simulation))
    agg = execute(segs, a.trace_dir, os.path.join(a.work, a.name), a.config, a.opt, files,
                  a.j, a.n_layers, a.layer_map, note)
    print(f"{a.name}: total cycles {agg['tot_cycles']} ({note})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
