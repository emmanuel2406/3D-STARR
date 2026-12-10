#!/usr/bin/env python3
"""Turn step-4/step-6 files into the inputs the stack3d simulator reads.

Inputs
  ranges.csv             start_hex,end_hex,class,tensor_name   (step 4)
  placement.csv          placement,class,layer,share           (step 6; share may be '*')
  placement_units.csv    placement,class,unit,layer            (step 6, optional: --placement-units)
  refresh_per_layer.csv  controller,layer,trefi_strong_ns,trefi_relaxed_ns   (step 6)
  gpgpusim.config        for -gpgpu_clock_domains (DRAM clock) and -gpgpu_n_mem

Outputs (in --out)
  stack3d_placement.map  <start> <end> <class> <share_L0> ... | *
  stack3d_refresh.cfg    <layer> <trefi_strong_cyc> <trefi_relaxed_cyc> <relaxed_frac>
  stack3d.config         option lines to append to gpgpusim.config

With --placement-units, a class that step 6 placed piece by piece (the *_random placements) is not spread by
its class shares: every tensor of the class goes whole to the layer of its piece. Piece u is the class's u-th
tensor name in model order (kv.model.layers.2... before kv.model.layers.10...).

The C++ side only reads cycles and shares; every modelling choice lives here.
"""
import argparse
import csv
import math
import os
import re
import sys

CLASSES = ("weights", "local_kv", "global_kv", "other")
RELAXED_CLASSES = ("local_kv", "global_kv")
CONTROLLERS_WITHOUT_RELAXED = ("stack-wide", "per-layer")


class PrepError(ValueError):
    pass


def read_config_option(path, name):
    """Last value of a GPGPU-Sim option in a config file (comments stripped)."""
    val = None
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if line.startswith(name + " ") or line.startswith(name + "\t"):
                val = line[len(name):].strip()
    if val is None:
        raise PrepError(f"{name} not found in {path}")
    return val


def dram_mhz(config_path):
    doms = read_config_option(config_path, "-gpgpu_clock_domains").split(":")
    if len(doms) != 4:
        raise PrepError("-gpgpu_clock_domains must have 4 fields")
    return float(doms[3])


def ns_to_cycles(ns, mhz):
    return int(round(ns * mhz / 1000.0))


def read_ranges(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            s, e = int(r["start_hex"], 16), int(r["end_hex"], 16)
            cls = r["class"].strip()
            if cls not in CLASSES:
                raise PrepError(f"unknown class {cls!r} in {path}")
            if e <= s:
                raise PrepError(f"empty range {r}")
            rows.append((s, e, cls, r.get("tensor_name", "")))
    rows.sort()
    for a, b in zip(rows, rows[1:]):
        if b[0] < a[1]:
            raise PrepError(f"overlapping ranges: {a[3]} and {b[3]}")
    return rows


def read_placement(path, placement_id, n_layers):
    """class -> list of shares (len n_layers) or None for identity."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["placement"].strip() != placement_id:
                continue
            cls = r["class"].strip()
            if cls not in CLASSES:
                raise PrepError(f"unknown class {cls!r} in {path}")
            share = r["share"].strip()
            if share == "*":
                out[cls] = None
                continue
            layer = int(r["layer"])
            if not 0 <= layer < n_layers:
                raise PrepError(f"layer {layer} out of range")
            if cls in out and out[cls] is None:
                raise PrepError(f"class {cls} mixes '*' and numeric shares")
            out.setdefault(cls, [0.0] * n_layers)[layer] += float(share)
    if not out:
        raise PrepError(f"placement {placement_id!r} not found in {path}")
    for cls, sh in out.items():
        if sh is not None and abs(sum(sh) - 1.0) > 1e-6:
            raise PrepError(f"shares for {placement_id}/{cls} sum to {sum(sh)}, not 1")
        if sh is not None and min(sh) < 0:
            raise PrepError(f"negative share for {placement_id}/{cls}")
    out.setdefault("other", None)  # unplaced data interleaves like the stock model
    return out


def read_placement_units(path, placement_id, n_layers):
    """class -> [layer of piece 0, layer of piece 1, ...]; -1 = the piece is spread by the class shares.
    Empty if the file has no rows for this placement (it places nothing piece by piece)."""
    got = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["placement"].strip() != placement_id:
                continue
            cls = r["class"].strip()
            if cls not in CLASSES:
                raise PrepError(f"unknown class {cls!r} in {path}")
            unit, layer = int(r["unit"]), int(r["layer"])
            if not -1 <= layer < n_layers:
                raise PrepError(f"layer {layer} out of range in {path}")
            if unit in got.setdefault(cls, {}):
                raise PrepError(f"piece {unit} of {placement_id}/{cls} is listed twice")
            got[cls][unit] = layer
    out = {}
    for cls, d in got.items():
        if sorted(d) != list(range(len(d))):
            raise PrepError(f"pieces of {placement_id}/{cls} must be numbered 0..{len(d)-1}")
        out[cls] = [d[u] for u in range(len(d))]
    return out


def natural_key(name):
    """Sort key that compares the numbers inside a name as numbers."""
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", name)]


def tensor_layers(ranges, placement, units, n_layers):
    """tensor name -> layer, for the tensors of the classes placed piece by piece.

    Checks that the pieces match the trace (one per tensor name) and that they add up to the class shares of
    placement.csv, so the two step 6 files cannot come from different runs."""
    out = {}
    for cls, where in units.items():
        names = sorted({name for _, _, c, name in ranges if c == cls}, key=natural_key)
        if len(names) != len(where):
            raise PrepError(f"{cls}: the placement has {len(where)} pieces but ranges.csv has {len(names)} tensors")
        sh = placement.get(cls)
        if sh is not None and all(l >= 0 for l in where):
            for l in range(n_layers):
                if abs(where.count(l) / len(where) - sh[l]) > 1e-6:
                    raise PrepError(f"{cls}: pieces on layer {l} do not add up to its share {sh[l]:.6g} in placement.csv")
        for name, l in zip(names, where):
            if l >= 0:
                out[(cls, name)] = l
    return out


def read_refresh(path, controller, n_layers):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["controller"].strip() != controller:
                continue
            l = int(r["layer"])
            if not 0 <= l < n_layers or l in out:
                raise PrepError(f"bad or repeated layer {l} for {controller}")
            s, rl = float(r["trefi_strong_ns"]), float(r["trefi_relaxed_ns"])
            if s <= 0 or rl < s:
                raise PrepError(f"need 0 < trefi_strong <= trefi_relaxed (layer {l})")
            out[l] = (s, rl)
    if sorted(out) != list(range(n_layers)):
        raise PrepError(f"controller {controller!r} must list layers 0..{n_layers-1}")
    if controller in CONTROLLERS_WITHOUT_RELAXED:
        out = {l: (s, s) for l, (s, _) in out.items()}
    return out


def relaxed_fractions(placement, class_bytes, capacity, n_layers, unused_rows):
    """Fraction of each layer's rows holding relaxed (KV) data.

    Uses FULL-MODEL class sizes, not the traced ranges. unused_rows='relaxed'
    also counts empty rows as relaxed (they hold nothing to lose)."""
    used = [0.0] * n_layers
    relaxed = [0.0] * n_layers
    for cls, nbytes in class_bytes.items():
        sh = placement.get(cls)
        if sh is None:
            sh = [1.0 / n_layers] * n_layers
        for l in range(n_layers):
            used[l] += nbytes * sh[l]
            if cls in RELAXED_CLASSES:
                relaxed[l] += nbytes * sh[l]
    f = []
    for l in range(n_layers):
        if used[l] > capacity * (1 + 1e-9):
            raise PrepError(f"layer {l} holds {used[l]:.3g} B > capacity {capacity:.3g} B")
        r = relaxed[l] + (capacity - used[l] if unused_rows == "relaxed" else 0.0)
        f.append(min(1.0, r / capacity))
    return f


def parse_class_bytes(s):
    out = {}
    for item in s.split(","):
        k, v = item.split("=")
        k = k.strip()
        if k not in CLASSES:
            raise PrepError(f"unknown class {k!r} in --class-bytes")
        out[k] = float(v)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpgpusim-config", required=True)
    p.add_argument("--ranges", required=True)
    p.add_argument("--placement", required=True)
    p.add_argument("--placement-id", required=True)
    p.add_argument("--placement-units", help="placement_units.csv of step 6: one layer per KV tensor "
                                             "for the classes a *_random placement puts down piece by piece")
    p.add_argument("--refresh", help="refresh_per_layer.csv (omit for refresh off)")
    p.add_argument("--controller")
    p.add_argument("--class-bytes", default="weights=0",
                   help="full-model bytes per class, e.g. weights=5.2e9,local_kv=1e9")
    p.add_argument("--layer-capacity", type=float, default=0.0, help="bytes per DRAM layer")
    p.add_argument("--unused-rows", choices=("strong", "relaxed"), default="strong")
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--layer-map", default="block")
    p.add_argument("--refresh-mode", type=int, choices=(1, 2), default=1)
    p.add_argument("--tRFC-ns", type=float, default=280.0)
    p.add_argument("--tRFCpb-ns", type=float, default=0.0)
    p.add_argument("--phase-seed", type=int, default=0)
    p.add_argument("--h100-overrides", action="store_true",
                   help="add -gpgpu_simple_dram_model 0 -gpgpu_n_chiplet_partition 1")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    n_mem = int(read_config_option(a.gpgpusim_config, "-gpgpu_n_mem"))
    if a.layer_map == "block" and n_mem % a.n_layers:
        raise PrepError(f"-gpgpu_n_mem {n_mem} is not divisible by {a.n_layers} layers")
    mhz = dram_mhz(a.gpgpusim_config)
    ranges = read_ranges(a.ranges)
    placement = read_placement(a.placement, a.placement_id, a.n_layers)
    units = read_placement_units(a.placement_units, a.placement_id, a.n_layers) if a.placement_units else {}
    on_layer = tensor_layers(ranges, placement, units, a.n_layers)
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.out, "stack3d_placement.map"), "w") as f:
        f.write(f"# placement {a.placement_id}; start end class shares(L0..L{a.n_layers-1}) | *\n")
        for s, e, cls, name in ranges:
            sh = placement.get(cls)
            if (cls, name) in on_layer:       # the whole tensor on one layer
                sh = [1.0 if l == on_layer[(cls, name)] else 0.0 for l in range(a.n_layers)]
            tail = "*" if sh is None else " ".join(f"{x:.6g}" for x in sh)
            f.write(f"0x{s:x} 0x{e:x} {cls} {tail}\n")

    lines = [f"-stack3d_n_layers {a.n_layers}", f"-stack3d_layer_map {a.layer_map}"]
    if all(v is None for v in placement.values()):
        lines.append("# placement is identity for every class: no placement file")
    else:
        lines.append("-stack3d_placement_file stack3d_placement.map")

    if a.refresh:
        if not a.controller:
            raise PrepError("--controller is required with --refresh")
        ref = read_refresh(a.refresh, a.controller, a.n_layers)
        cb = parse_class_bytes(a.class_bytes)
        if a.layer_capacity <= 0:
            raise PrepError("--layer-capacity is required with --refresh")
        f_rel = relaxed_fractions(placement, cb, a.layer_capacity, a.n_layers, a.unused_rows)
        with open(os.path.join(a.out, "stack3d_refresh.cfg"), "w") as f:
            f.write(f"# controller {a.controller}; DRAM clock {mhz} MHz\n")
            f.write("# layer trefi_strong trefi_relaxed relaxed_frac   (DRAM cycles)\n")
            for l in range(a.n_layers):
                s, r = ref[l]
                f.write(f"{l} {ns_to_cycles(s, mhz)} {ns_to_cycles(r, mhz)} {f_rel[l]:.6f}\n")
        lines += [f"-stack3d_refresh_mode {a.refresh_mode}",
                  "-stack3d_refresh_file stack3d_refresh.cfg",
                  f"-stack3d_tRFC {ns_to_cycles(a.tRFC_ns, mhz)}",
                  f"-stack3d_refresh_phase_seed {a.phase_seed}"]
        if a.refresh_mode == 2:
            if a.tRFCpb_ns <= 0:
                raise PrepError("--tRFCpb-ns is required with --refresh-mode 2")
            lines.append(f"-stack3d_tRFCpb {ns_to_cycles(a.tRFCpb_ns, mhz)}")
    else:
        lines.append("-stack3d_refresh_mode 0")
    if a.h100_overrides:
        lines += ["-gpgpu_simple_dram_model 0", "-gpgpu_n_chiplet_partition 1"]
    with open(os.path.join(a.out, "stack3d.config"), "w") as f:
        f.write("# generated by stack3d_prep.py; append to gpgpusim.config\n")
        f.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except PrepError as e:
        sys.exit(f"stack3d_prep: {e}")
