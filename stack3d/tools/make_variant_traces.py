#!/usr/bin/env python3
"""Make small, deterministic trace variants from pre-collected Accel-Sim traces.

Subcommands
  inspect  <trace_dir>                       list kernels (name, grid, block, #TB) and memcpys
  stream   <trace_dir> --out D --range-base 0x.. --ctas N --warps W --loads K
           synthetic DRAM-bound kernel: every warp-load reads 512 new bytes, nothing is
           reused. Header, LDG and EXIT lines are copied from a real kernel; only the
           address fields (and the destination register) are rewritten.
  truncate <trace_dir> --out D --kernels REGEX [--max-kernels M] [--tbs N]
           keep the first N thread blocks of matching kernels (+ all memcpys)
  ranges   <trace_dir> --out ranges.csv [--region-mb 2]
           test-only ranges.csv: global-memory regions touched by the kernels,
           classified weights (read-only, read by gemv/gemm kernels) / other.

Only reads .traceg / .traceg.xz; never modifies the input directory.
"""
import argparse
import atexit
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict

WARP = 32
TMA_OPS = ("UTMALDG", "UTMASTG", "UTMAPF", "UTMAREDG", "UBLKCP", "UBLKPF", "UBLKRED")


# --------------------------------------------------------------------------- io
_TMP = None


def _tmpdir():
    global _TMP
    if _TMP is None:
        base = os.environ.get("STACK3D_TMP")
        if base:
            os.makedirs(base, exist_ok=True)
        _TMP = tempfile.mkdtemp(prefix="stack3d_tracez_", dir=base)
        atexit.register(shutil.rmtree, _TMP, True)
    return _TMP


def tracedsm():
    exe = os.environ.get("STACK3D_TRACEDSM") or shutil.which("traceDsm")
    if not exe:
        here = os.path.dirname(os.path.abspath(__file__))
        cand = os.path.join(here, "..", "..", "..", "3D-STARR-build", "tools", "traceDsm")
        exe = cand if os.path.exists(cand) else None
    if not exe:
        raise SystemExit("need traceDsm for .tracez (see stack3d/scripts/build.sh) or "
                         "set STACK3D_TRACEDSM")
    return exe


def tracez_to_traceg(path):
    """Decompress a .tracez into a temp .traceg (traceDsm writes next to its input)."""
    d = _tmpdir()
    link = os.path.join(d, os.path.basename(path))
    out = link[:-len(".tracez")] + ".traceg"
    if not os.path.exists(out):
        if not os.path.exists(link):
            os.symlink(os.path.abspath(path), link)
        subprocess.run([tracedsm(), link], check=True, stdout=subprocess.DEVNULL)
    return out


def open_trace(path):
    if path.endswith(".tracez"):
        return open(tracez_to_traceg(path), errors="replace")
    if path.endswith(".xz"):
        p = subprocess.Popen(["xz", "-dc", path], stdout=subprocess.PIPE, text=True,
                             errors="replace")
        return p.stdout
    return open(path, errors="replace")


def read_kernelslist(trace_dir):
    out = []
    with open(os.path.join(trace_dir, "kernelslist.g")) as f:
        for line in f:
            line = line.strip()
            if line.startswith("MemcpyHtoD"):
                _, a, n = line.split(",")
                out.append(("memcpy", int(a, 16), int(n)))
            elif line.startswith("kernel"):
                out.append(("kernel", line))
    return out


def read_header(path):
    """Header lines (start with '-') and parsed fields, up to the first #BEGIN_TB."""
    hdr, info = [], {}
    if path.endswith(".tracez"):  # header is plain text, NUL-terminated
        raw = b""
        with open(path, "rb") as fb:
            while b"\0" not in raw:
                chunk = fb.read(4096)
                if not chunk:
                    break
                raw += chunk
        f = iter(raw.split(b"\0")[0].decode(errors="replace").splitlines(True))
    else:
        f = open_trace(path)
    for line in f:
        if line.startswith("#BEGIN_TB"):
            break
        hdr.append(line.rstrip("\n"))
        if line.startswith("-kernel name"):
            pass
        m = re.match(r"-kernel name = (\S+)", line)
        if m:
            info["name"] = m.group(1)
        m = re.match(r"-grid dim = \((\d+),(\d+),(\d+)\)", line)
        if m:
            info["grid"] = tuple(map(int, m.groups()))
        m = re.match(r"-block dim = \((\d+),(\d+),(\d+)\)", line)
        if m:
            info["block"] = tuple(map(int, m.groups()))
        m = re.match(r"-accelsim tracer version = (\d+)", line)
        if m:
            info["version"] = int(m.group(1))
        m = re.match(r"-enable lineinfo = (\d+)", line)
        if m:
            info["lineinfo"] = int(m.group(1))
    if hasattr(f, "close"):
        f.close()
    return hdr, info


# ------------------------------------------------------- instruction-line parsing
class InstLine:
    """Token-level view of one trace instruction line (mirrors trace_parser.cc)."""

    def __init__(self, line, version, lineinfo):
        self.t = line.split()
        i = 0
        if version < 3:
            i += 4  # tb x y z + warp id
        if lineinfo:
            i += 1
        self.i_pc, self.i_mask = i, i + 1
        i += 2
        ndst = int(self.t[i]); self.i_dst = i + 1; i += 1 + ndst
        self.ndst = ndst
        self.i_op = i; self.opcode = self.t[i]; i += 1
        nsrc = int(self.t[i]); self.i_src = i + 1; i += 1 + nsrc
        if "GMMA" in self.opcode:
            i += 1
        self.i_width = i
        self.width = int(self.t[i]); i += 1
        self.i_addr = i
        self.addr_end = i
        self.is_tma = any(op in self.opcode for op in TMA_OPS)
        if self.width > 0 and not self.is_tma:
            mode = int(self.t[i]); i += 1
            mask = int(self.t[self.i_mask], 16)
            active = [b for b in range(WARP) if mask >> b & 1]
            if mode == 0:
                self.addrs = [int(x, 16) for x in self.t[i:i + len(active)]]
                i += len(active)
            elif mode == 1:
                base, stride = int(self.t[i], 16), int(self.t[i + 1])
                i += 2
                self.addrs = [base + stride * k for k in range(len(active))]
            elif mode == 2:
                base = int(self.t[i], 16); i += 1
                deltas = [int(x) for x in self.t[i:i + max(0, len(active) - 1)]]
                i += len(deltas)
                self.addrs = [base]
                for d in deltas:
                    self.addrs.append(self.addrs[-1] + d)
            else:
                raise ValueError(f"unsupported address mode {mode}")
            self.addr_end = i
        elif self.is_tma:
            # mbar multicast [mcast_mask] byte_count oob_bytes mode ...
            i += 1
            mcast = int(self.t[i]); i += 1
            if mcast:
                i += 1
            i += 2
            mode = int(self.t[i]); i += 1
            mask = int(self.t[self.i_mask], 16)
            if mode == 3:
                n = int(self.t[i]); i += 1
                self.addrs = [int(x, 16) for x in self.t[i:i + n]]
                i += n
            elif mode == 4:
                base = int(self.t[i], 16); n = int(self.t[i + 1]); i += 2
                self.addrs = []
                if n > 0 and mask:
                    self.addrs = [base]
                    for d in self.t[i:i + n - 1]:
                        self.addrs.append(self.addrs[-1] + int(d))
                    i += n - 1
            else:
                raise ValueError(f"unsupported TMA address mode {mode}")
            self.addr_end = i
        else:
            self.addrs = []

    def is_read(self):
        return self.opcode.startswith(("LDG", "LD.", "UTMALDG", "UBLKCP"))  # LDGSTS too

    def is_write(self):
        return self.opcode.startswith(("STG", "ST.", "UTMASTG", "UTMAREDG", "UBLKRED", "RED", "ATOM"))

    def with_stream_addr(self, pc, base, stride, dst_reg):
        t = list(self.t)
        t[self.i_pc] = f"{pc:04x}"
        t[self.i_mask] = "ffffffff"
        if self.ndst:
            t[self.i_dst] = f"R{dst_reg}"
        t[self.i_addr:self.addr_end] = ["1", f"0x{base:016x}", str(stride)]
        return " ".join(t)


def iter_inst_lines(path):
    """Yield (kernel-relative) instruction lines with TB/warp context."""
    tb = None
    f = open_trace(path)
    for line in f:
        s = line.strip()
        if not s or s.startswith("-") or s.startswith("#"):
            if s.startswith("#BEGIN_TB"):
                tb = None
            continue
        if s.startswith("thread block") or s.startswith("cluster"):
            tb = s
            continue
        if s.startswith("warp =") or s.startswith("insts ="):
            continue
        yield tb, s
    f.close()


def find_templates(trace_dir, kernels):
    """First plain global vector load (LDG.E.128 preferred) and EXIT line."""
    ldg = exit_ = None
    hdr_info = None
    for k in kernels:
        path = os.path.join(trace_dir, k)
        hdr, info = read_header(path)
        v, li = info.get("version", 4), info.get("lineinfo", 0)
        for _, s in iter_inst_lines(path):
            try:
                il = InstLine(s, v, li)
            except (ValueError, IndexError):
                continue
            if exit_ is None and il.opcode.startswith("EXIT"):
                exit_ = il
            if il.opcode.startswith("LDG") and il.width > 0 and il.addrs and il.ndst:
                if ldg is None or (".128" in il.opcode and ".128" not in ldg.opcode):
                    ldg = il
            if ldg is not None and ".128" in ldg.opcode and exit_ is not None:
                return (hdr_info or (hdr, info))[0], (hdr_info or (hdr, info))[1], ldg, exit_
        if ldg is not None and exit_ is not None and hdr_info is None:
            hdr_info = (hdr, info)  # keep scanning the listed kernels for a .128 load
    if ldg is None or exit_ is None:
        raise SystemExit("no LDG/EXIT template found in the given kernels")
    return hdr_info[0], hdr_info[1], ldg, exit_


# ------------------------------------------------------------------- commands
def cmd_inspect(a):
    for item in read_kernelslist(a.trace_dir):
        if item[0] == "memcpy":
            print(f"memcpy 0x{item[1]:x} {item[2]}")
        else:
            hdr, info = read_header(os.path.join(a.trace_dir, item[1]))
            print(f"{item[1]} grid={info.get('grid')} block={info.get('block')} "
                  f"v={info.get('version')} {info.get('name', '?')[:90]}")


def write_kernelslist(out, entries):
    with open(os.path.join(out, "kernelslist.g"), "w") as f:
        for e in entries:
            f.write(e + "\n")


def cmd_stream(a):
    ks = [e[1] for e in read_kernelslist(a.trace_dir) if e[0] == "kernel"]
    if a.template_kernels:
        ks = [k for k in ks if re.search(a.template_kernels,
                                         read_header(os.path.join(a.trace_dir, k))[1].get("name", ""))] or ks
    hdr, info, ldg, exit_ = find_templates(a.trace_dir, ks)
    width = 16 if ".128" in ldg.opcode else (8 if ".64" in ldg.opcode else 4)
    per_warp = WARP * width
    src_regs = {int(r[1:]) for r in ldg.t[ldg.i_src:ldg.i_src + 8] if re.fullmatch(r"R\d+", r)}
    dst_pool = [r for r in range(16, 128, 4) if not any(r <= s < r + 4 for s in src_regs)][:16]
    os.makedirs(a.out, exist_ok=True)
    total_warps = a.ctas * a.warps
    base = int(a.range_base, 0)
    size = total_warps * a.loads * per_warp
    name = "kernel-1.traceg"
    with open(os.path.join(a.out, name), "w") as f:
        for h in hdr:
            if h.startswith("-grid dim"):
                h = f"-grid dim = ({a.ctas},1,1)"
            elif h.startswith("-block dim"):
                h = f"-block dim = ({a.warps * WARP},1,1)"
            elif h.startswith("-shmem ="):
                h = "-shmem = 0"
            elif h.startswith("-kernel name"):
                h = "-kernel name = stack3d_stream"
            elif h.startswith("-kernel id"):
                h = "-kernel id = 1"
            f.write(h + "\n")
        for c in range(a.ctas):
            f.write(f"\n#BEGIN_TB\n\nthread block = {c},0,0\n\n")
            for w in range(a.warps):
                gw = c * a.warps + w
                f.write(f"warp = {w}\ninsts = {a.loads + 1}\n")
                for i in range(a.loads):
                    n = i * total_warps + gw
                    f.write(ldg.with_stream_addr(0x100 + 16 * i, base + n * per_warp,
                                                 width, dst_pool[i % len(dst_pool)]) + "\n")
                t = list(exit_.t)
                t[exit_.i_pc] = f"{0x100 + 16 * a.loads:04x}"
                t[exit_.i_mask] = "ffffffff"
                f.write(" ".join(t) + "\n")
            f.write("\n#END_TB\n")
    write_kernelslist(a.out, [name])
    with open(os.path.join(a.out, "stream_range.csv"), "w") as f:
        f.write("start_hex,end_hex,class,tensor_name\n")
        f.write(f"{base:x},{base + size:x},weights,stream\n")
    print(f"stream kernel: {a.ctas} CTAs x {a.warps} warps x {a.loads} loads x "
          f"{per_warp} B = {size / 2**20:.1f} MiB from 0x{base:x} (template {ldg.opcode})")


def cmd_truncate(a):
    os.makedirs(a.out, exist_ok=True)
    entries, n_k = [], 0
    for item in read_kernelslist(a.trace_dir):
        if item[0] == "memcpy":
            entries.append(f"MemcpyHtoD,0x{item[1]:016x},{item[2]}")
            continue
        k = item[1]
        hdr, info = read_header(os.path.join(a.trace_dir, k))
        if not re.search(a.kernels, info.get("name", "")):
            continue
        if a.max_kernels and n_k >= a.max_kernels:
            break
        n_k += 1
        out_name = re.sub(r"\.xz$", "", re.sub(r"\.tracez$", ".traceg", k))
        src = open_trace(os.path.join(a.trace_dir, k))
        tbs, kept = 0, []
        in_hdr = True
        for line in src:
            if in_hdr and not line.startswith("#BEGIN_TB"):
                kept.append(line)
                continue
            in_hdr = False
            if line.startswith("#BEGIN_TB"):
                if tbs >= a.tbs:
                    break
                tbs += 1
            kept.append(line)
        src.close()
        # TB ids are kept as recorded; grid must cover them, so use a 1-D grid of
        # the kept count and renumber the ids.
        out, tb_i = [], 0
        for line in kept:
            if line.startswith("-grid dim"):
                line = f"-grid dim = ({tbs},1,1)\n"
            elif line.startswith("thread block ="):
                line = f"thread block = {tb_i},0,0\n"
                tb_i += 1
            out.append(line)
        with open(os.path.join(a.out, out_name), "w") as f:
            f.writelines(out)
        entries.append(out_name)
        print(f"{out_name}: kept {tbs} TBs of {info.get('grid')} ({info.get('name', '?')[:60]})")
    write_kernelslist(a.out, entries)


MEM_LINE = re.compile(r" (LDGSTS|LDG|STG|UTMALDG|UTMASTG|UTMAREDG|UBLKCP|UBLKRED|RED|ATOMG|LD|ST)[. ]")


def iter_mem_lines(path):
    """Only memory instructions, pre-filtered with grep (much faster than Python)."""
    src = tracez_to_traceg(path) if path.endswith(".tracez") else None
    if src is None and path.endswith(".xz"):
        p1 = subprocess.Popen(["xz", "-dc", path], stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["grep", "-E", MEM_LINE.pattern], stdin=p1.stdout,
                              stdout=subprocess.PIPE, text=True, errors="replace")
    else:
        p2 = subprocess.Popen(["grep", "-E", MEM_LINE.pattern, src or path],
                              stdout=subprocess.PIPE, text=True, errors="replace")
    for line in p2.stdout:
        yield line.strip()
    p2.wait()


def cmd_ranges(a):
    """Classify fixed-size regions of global memory by who reads/writes them.

    weights   : never written in the trace, read by --weight-kernels (GEMMs)
    global_kv : written by --kv-writer kernels (vLLM reshape_and_cache) and read
                by --kv-reader kernels (flash attention)
    other     : everything else (activations, scratch)
    Test-only heuristic; step 4 produces the real ranges.csv."""
    region = a.region_mb << 20
    writes = defaultdict(int)
    w_reads, kv_w, kv_r = defaultdict(int), defaultdict(int), defaultdict(int)
    seen = set()
    for item in read_kernelslist(a.trace_dir):
        if item[0] != "kernel":
            continue
        path = os.path.join(a.trace_dir, item[1])
        hdr, info = read_header(path)
        name = info.get("name", "")
        v, li = info.get("version", 4), info.get("lineinfo", 0)
        is_w = bool(re.search(a.weight_kernels, name, re.I))
        is_kvw = bool(re.search(a.kv_writer, name, re.I))
        is_kvr = bool(re.search(a.kv_reader, name, re.I))
        for s in iter_mem_lines(path):
            try:
                il = InstLine(s, v, li)
            except (ValueError, IndexError):
                continue
            if not il.addrs:
                continue
            rd, wr = il.is_read(), il.is_write()
            if not (rd or wr):
                continue
            for r in {x // region for x in (il.addrs[0], il.addrs[-1])}:
                seen.add(r)
                if wr:
                    writes[r] += 1
                    if is_kvw:
                        kv_w[r] += 1
                if rd:
                    if is_w:
                        w_reads[r] += 1
                    if is_kvr:
                        kv_r[r] += 1
    counts = defaultdict(int)
    with open(a.out, "w") as f:
        f.write("start_hex,end_hex,class,tensor_name\n")
        for r in sorted(seen):
            if kv_w.get(r) and kv_r.get(r):
                cls = "global_kv"
            elif r not in writes and w_reads.get(r):
                cls = "weights"
            else:
                cls = "other"
            counts[cls] += 1
            f.write(f"{r * region:x},{(r + 1) * region:x},{cls},region_{r:x}\n")
    print(f"{len(seen)} regions of {a.region_mb} MiB: " +
          ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("inspect"); s.add_argument("trace_dir")
    s = sp.add_parser("stream"); s.add_argument("trace_dir"); s.add_argument("--out", required=True)
    s.add_argument("--range-base", default="0x7e0000000000")
    s.add_argument("--ctas", type=int, default=264)
    s.add_argument("--warps", type=int, default=8)
    s.add_argument("--loads", type=int, default=64)
    s.add_argument("--template-kernels", default="act_and_mul|rotary|reshape_and_cache")
    s = sp.add_parser("truncate"); s.add_argument("trace_dir"); s.add_argument("--out", required=True)
    s.add_argument("--kernels", default=".")
    s.add_argument("--max-kernels", type=int, default=0)
    s.add_argument("--tbs", type=int, default=64)
    s = sp.add_parser("ranges"); s.add_argument("trace_dir"); s.add_argument("--out", required=True)
    s.add_argument("--region-mb", type=int, default=2)
    s.add_argument("--weight-kernels", default="nvjet|gemv|gemm|matmul")
    s.add_argument("--kv-writer", default="reshape_and_cache")
    s.add_argument("--kv-reader", default="FlashAttn|flash|attention")
    a = p.parse_args(argv)
    {"inspect": cmd_inspect, "stream": cmd_stream, "truncate": cmd_truncate,
     "ranges": cmd_ranges}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
