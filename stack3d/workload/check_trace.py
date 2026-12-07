#!/usr/bin/env python3
"""Check a step 4b trace against its ranges.csv.

  check_trace.py <out_dir> [--jobs 16] [--max-kernels N]

<out_dir> is what trace_decode.sh wrote: ranges.csv, step.json, traces/kernelslist.g
and the kernel traces. Every memory instruction of every traced kernel is looked up
in ranges.csv, and per class the script reports

  range bytes     size of the class in ranges.csv
  touched bytes   distinct 4 KiB pages of the class the trace reads or writes
  read / written  bytes moved by the traced instructions (width x active threads)

next to what trace_decode.py predicted in step.json. Accesses outside every range
(activations, scratch, stack) are counted as "unlisted". Writes check.json.

Needs traceDsm for .tracez traces (STACK3D_TRACEDSM or on PATH, see
accel-sim-framework/util/tracer_nvbit/others/traceDsm_tool). Each worker expands
one kernel at a time into --tmp and deletes it afterwards.
"""
import argparse
import bisect
import json
import multiprocessing
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))

import make_variant_traces as mvt  # noqa: E402
import stack3d_prep  # noqa: E402

PAGE_SHIFT = 12
UNLISTED = "unlisted"

_STARTS, _ENDS, _CLS = [], [], []


def _init(ranges, tmp):
    global _STARTS, _ENDS, _CLS
    _STARTS = [r[0] for r in ranges]
    _ENDS = [r[1] for r in ranges]
    _CLS = [r[2] for r in ranges]
    if tmp:
        os.environ["STACK3D_TMP"] = tmp


def classify(addr):
    k = bisect.bisect_right(_STARTS, addr) - 1
    if k >= 0 and addr < _ENDS[k]:
        return _CLS[k]
    return UNLISTED


def mem_lines(path):
    """Memory-instruction lines of one kernel trace; temp files are removed."""
    src = None
    if path.endswith(".tracez"):
        src = mvt.tracez_to_traceg(path)
        cmd = ["grep", "-E", mvt.MEM_LINE.pattern, src]
        p1 = None
    elif path.endswith(".xz"):
        p1 = subprocess.Popen(["xz", "-dc", path], stdout=subprocess.PIPE)
        cmd = ["grep", "-E", mvt.MEM_LINE.pattern]
    else:
        p1 = None
        cmd = ["grep", "-E", mvt.MEM_LINE.pattern, path]
    p2 = subprocess.Popen(cmd, stdin=p1.stdout if p1 else None,
                          stdout=subprocess.PIPE, text=True, errors="replace")
    try:
        for line in p2.stdout:
            yield line
    finally:
        p2.stdout.close()
        p2.wait()
        if p1:
            p1.wait()
        if src:
            for f in (src, src[:-len(".traceg")] + ".tracez"):
                try:
                    os.remove(f)
                except OSError:
                    pass


def scan_kernel(path):
    """-> (kernel name, #mem lines, {class: [read bytes, written bytes]}, {class: pages})."""
    _, info = mvt.read_header(path)
    version, lineinfo = info.get("version", 4), info.get("lineinfo", 0)
    moved, pages = {}, {}
    n = bad = 0
    for s in mem_lines(path):
        try:
            il = mvt.InstLine(s, version, lineinfo)
        except (ValueError, IndexError):
            bad += 1
            continue
        addrs = il.addrs
        if not addrs:
            continue
        rd, wr = il.is_read(), il.is_write()
        if not (rd or wr):
            continue
        n += 1
        lo, hi = addrs[0], addrs[-1]
        c_lo = classify(lo)
        if c_lo == classify(hi) and abs(hi - lo) < (1 << 20):
            groups = ((c_lo, addrs),)
        else:
            by = {}
            for a in addrs:
                by.setdefault(classify(a), []).append(a)
            groups = by.items()
        for cls, aa in groups:
            m = moved.setdefault(cls, [0, 0])
            b = il.width * len(aa)
            if rd:
                m[0] += b
            if wr:
                m[1] += b
            pg = pages.setdefault(cls, set())
            first, last = aa[0] >> PAGE_SHIFT, (aa[-1] + il.width - 1) >> PAGE_SHIFT
            if first == last:
                pg.add(first)
            else:
                for a in aa:
                    pg.add(a >> PAGE_SHIFT)
                    pg.add((a + il.width - 1) >> PAGE_SHIFT)
    return info.get("name", "?"), n, bad, moved, pages


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir")
    p.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    p.add_argument("--max-kernels", type=int, help="only the first N kernels (quick look)")
    p.add_argument("--tmp", default=os.environ.get("STACK3D_TMP") or tempfile.gettempdir())
    a = p.parse_args(argv)

    ranges = stack3d_prep.read_ranges(os.path.join(a.out_dir, "ranges.csv"))
    range_bytes = {}
    for s, e, cls, _ in ranges:
        range_bytes[cls] = range_bytes.get(cls, 0) + e - s
    tdir = os.path.join(a.out_dir, "traces")
    kernels = [os.path.join(tdir, k[1]) for k in mvt.read_kernelslist(tdir) if k[0] == "kernel"]
    if a.max_kernels:
        kernels = kernels[:a.max_kernels]
    step = {}
    sp = os.path.join(a.out_dir, "step.json")
    if os.path.exists(sp):
        with open(sp) as f:
            step = json.load(f).get("traffic_row", {})

    moved, pages, by_kernel = {}, {}, {}
    lines = bad = 0
    with multiprocessing.Pool(a.jobs, _init, (ranges, a.tmp)) as pool:
        for i, (name, n, b, mv, pg) in enumerate(pool.imap_unordered(scan_kernel, kernels), 1):
            lines += n
            bad += b
            k = by_kernel.setdefault(name, {"launches": 0, "mem_lines": 0})
            k["launches"] += 1
            k["mem_lines"] += n
            for cls, (r, w) in mv.items():
                m = moved.setdefault(cls, [0, 0])
                m[0] += r
                m[1] += w
                k[cls] = k.get(cls, 0) + r + w
            for cls, s in pg.items():
                pages.setdefault(cls, set()).update(s)
            if i % 100 == 0 or i == len(kernels):
                print(f"[{i}/{len(kernels)} kernels] {lines:,} memory lines", flush=True)

    predicted = {
        "weights": (step.get("weights_read_bytes"), None),
        "local_kv": (step.get("local_kv_read_bytes"), step.get("local_kv_write_bytes")),
        "global_kv": (step.get("global_kv_read_bytes"), step.get("global_kv_write_bytes")),
    }
    out = {"kernels": len(kernels), "memory_lines": lines, "unparsed_lines": bad, "classes": {}}
    print(f"\n{'class':10} {'range bytes':>15} {'touched bytes':>15} {'cover':>6} "
          f"{'read bytes':>15} {'written':>13} {'predicted read':>15} {'pred. written':>13}")
    for cls in sorted(set(range_bytes) | set(moved)):
        touched = len(pages.get(cls, ())) << PAGE_SHIFT
        rb = range_bytes.get(cls, 0)
        r, w = moved.get(cls, (0, 0))
        pr, pw = predicted.get(cls, (None, None))
        cover = f"{min(touched, rb) / rb:6.1%}" if rb else "     -"
        print(f"{cls:10} {rb:15,} {touched:15,} {cover} {r:15,} {w:13,} "
              f"{'' if pr is None else format(pr, ','):>15} {'' if pw is None else format(pw, ','):>13}")
        out["classes"][cls] = {"range_bytes": rb, "touched_bytes": touched, "read_bytes": r,
                               "written_bytes": w, "predicted_read_bytes": pr,
                               "predicted_written_bytes": pw}
    top = sorted(by_kernel.items(), key=lambda kv: -kv[1]["mem_lines"])[:12]
    out["top_kernels"] = [{"name": n, **v} for n, v in top]
    print("\nkernels with the most memory instructions:")
    for n, v in top:
        print(f"  {v['mem_lines']:>13,} lines  x{v['launches']:<4} {n[:90]}")
    with open(os.path.join(a.out_dir, "check.json"), "w") as f:
        json.dump(out, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
