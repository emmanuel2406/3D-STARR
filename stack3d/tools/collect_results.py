#!/usr/bin/env python3
"""Parse Accel-Sim stdout logs into per-run and per-layer numbers.

  collect_results.py --n-layers 4 --layer-map block run1.log run2.log ... [--csv out.csv]

Per run: total cycles, per-kernel cycles, DRAM bytes per layer (from the
DRAM[c] lines, so stock runs work too), refresh counts and measured busy
fraction per layer (from STACK3D_REF lines), placement counters.
"""
import argparse
import csv
import re
import sys

RE_DRAM_HDR = re.compile(r"^DRAM\[(\d+)\]: (\d+) bks, busW=(\d+) BL=(\d+)")
RE_DRAM_CNT = re.compile(
    r"n_cmd=(\d+) n_nop=(\d+) n_act=(\d+) n_pre=(\d+) n_ref_event=(\d+) n_req=(\d+) "
    r"n_rd=(\d+) n_rd_L2_A=(\d+) n_write=(\d+) n_wr_bk=(\d+)")
RE_REF = re.compile(r"^STACK3D_REF (.*)$")
RE_PLACE = re.compile(r"^STACK3D_PLACEMENT translated=(\d+) identity=(\d+) chunk=(\d+)")
RE_KCYC = re.compile(r"^gpu_sim_cycle = (\d+)")
RE_TOT = re.compile(r"^gpu_tot_sim_cycle = (\d+)")
RE_KNAME = re.compile(r"^kernel_name = (\S+)")
RE_PRED = re.compile(r"stack3d: L(\d+) refresh .* predicted_rho=([0-9.]+)")


def layer_map(spec, n_mem, n_layers):
    if spec == "block":
        return [c // (n_mem // n_layers) for c in range(n_mem)]
    if spec == "interleave":
        return [c % n_layers for c in range(n_mem)]
    m = [int(x) for x in spec.split(",")]
    assert len(m) == n_mem
    return m


def parse_log(path, n_layers=4, map_spec="block", n_mem_per_ctrlr=1):
    dram = {}      # ch -> dict (last occurrence wins: counters are cumulative)
    ref = {}       # ch -> dict
    kernels = []   # (name, cycles)
    tot = None
    place = None
    pred = {}
    cur = None
    cur_name = None
    done = False
    with open(path, errors="replace") as f:
        for line in f:
            m = RE_DRAM_HDR.match(line)
            if m:
                cur = int(m.group(1))
                dram[cur] = {"nbk": int(m.group(2)), "busW": int(m.group(3)),
                             "BL": int(m.group(4))}
                continue
            if cur is not None:
                m = RE_DRAM_CNT.search(line)
                if m:
                    keys = ("n_cmd n_nop n_act n_pre n_ref n_req n_rd n_rd_L2_A "
                            "n_write n_wr_bk").split()
                    dram[cur].update({k: int(v) for k, v in zip(keys, m.groups())})
                    cur = None
                    continue
            m = RE_REF.match(line)
            if m:
                d = dict(kv.split("=") for kv in m.group(1).split())
                ref[int(d["ch"])] = {k: int(v) for k, v in d.items()}
                continue
            m = RE_KNAME.match(line)
            if m:
                cur_name = m.group(1)
                continue
            m = RE_KCYC.match(line)
            if m:
                kernels.append((cur_name, int(m.group(1))))
                continue
            m = RE_TOT.match(line)
            if m:
                tot = int(m.group(1))
                continue
            m = RE_PLACE.match(line)
            if m:
                place = tuple(int(x) for x in m.groups())
                continue
            m = RE_PRED.search(line)
            if m:
                pred[int(m.group(1))] = float(m.group(2))
                continue
            if "GPGPU-Sim: *** exit detected ***" in line:
                done = True
    n_mem = len(dram)
    res = {"log": path, "finished": done, "tot_cycles": tot, "kernels": kernels,
           "n_mem": n_mem, "dram": dram, "ref": ref, "placement": place,
           "predicted_rho": pred}
    if not n_mem:
        return res
    lm = layer_map(map_spec, n_mem, n_layers)
    bytes_l = [0] * n_layers
    for c, d in dram.items():
        atom = d["BL"] * d["busW"] * n_mem_per_ctrlr
        bytes_l[lm[c]] += (d.get("n_rd", 0) + d.get("n_rd_L2_A", 0) +
                           d.get("n_write", 0) + d.get("n_wr_bk", 0)) * atom
    res["bytes_layer"] = bytes_l
    if ref:
        nref = [0] * n_layers
        busy = [0] * n_layers
        cyc = [0] * n_layers
        for c, r in ref.items():
            l = r["layer"]
            nref[l] += r["n_ref"]
            busy[l] += r["ref_bank_busy"]
            cyc[l] += r["nbk"] * r["n_cmd"]
        res["n_ref_layer"] = nref
        res["rho_layer"] = [b / c if c else 0.0 for b, c in zip(busy, cyc)]
    return res


# ---------------------------------------------------------------- energy model
# Per-channel DRAM energy from simulator counters. The numbers are PLACEHOLDERS
# of HBM2/HBM3 magnitude (O'Connor et al. MICRO'17 for ACT and access energy;
# Eq 5 of the workflow for refresh). Comparisons between scenarios depend on
# the counters (n_ref, n_act, bytes), not on these constants, except for how
# refresh trades against background power. Override with --energy-params.
DEFAULT_ENERGY = {
    "vdd": 1.1,                 # V
    "idd3n_a": 0.10,            # A per channel, active standby (background)
    "idd5b_minus_idd3n_a": 0.25,  # A per channel during an all-bank REF (Eq 5)
    "trfc_ns": 280.0,           # ns per all-bank REF (Eq 5)
    "e_act_pre_j": 0.909e-9,    # J per ACT+PRE pair
    "e_rw_per_bit_j": 3.0e-12,  # J per bit read or written (core + IO)
}


def dram_energy(r, n_layers, map_spec, dram_mhz, params=None, refresh_mode=1):
    """Per-domain energy [J] split into background, activate, read/write, refresh.

    refresh_mode 2 (per-bank REF): each REFpb refreshes 1/nbk of the rows an
    all-bank REF does, so it is charged 1/nbk of the all-bank energy (Eq 5)."""
    p = dict(DEFAULT_ENERGY, **(params or {}))
    lm = layer_map(map_spec, r["n_mem"], n_layers)
    out = {k: [0.0] * n_layers for k in ("bg", "act", "rw", "ref", "time_s")}
    for c, d in r["dram"].items():
        l = lm[c]
        t = d.get("n_cmd", 0) / (dram_mhz * 1e6)
        atom = d["BL"] * d["busW"]
        bits = (d.get("n_rd", 0) + d.get("n_rd_L2_A", 0) + d.get("n_write", 0) +
                d.get("n_wr_bk", 0)) * atom * 8
        n_ref = r["ref"].get(c, {}).get("n_ref", 0)
        if refresh_mode == 2:
            n_ref = n_ref / d["nbk"]  # all-bank-equivalent refreshes
        out["bg"][l] += p["idd3n_a"] * p["vdd"] * t
        out["act"][l] += d.get("n_act", 0) * p["e_act_pre_j"]
        out["rw"][l] += bits * p["e_rw_per_bit_j"]
        out["ref"][l] += n_ref * p["idd5b_minus_idd3n_a"] * p["vdd"] * p["trfc_ns"] * 1e-9
        out["time_s"][l] = max(out["time_s"][l], t)
    out["total"] = [out["bg"][l] + out["act"][l] + out["rw"][l] + out["ref"][l]
                    for l in range(n_layers)]
    out["power_w"] = [out["total"][l] / out["time_s"][l] if out["time_s"][l] else 0.0
                      for l in range(n_layers)]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("logs", nargs="+")
    p.add_argument("--n-layers", type=int, default=4)
    p.add_argument("--layer-map", default="block")
    p.add_argument("--csv")
    p.add_argument("--dram-mhz", type=float, default=3106.0,
                   help="4th field of -gpgpu_clock_domains (H200: 3106)")
    p.add_argument("--energy-params", help="JSON file overriding DEFAULT_ENERGY")
    p.add_argument("--refresh-mode", type=int, default=1, help="2 = per-bank REF energy")
    a = p.parse_args(argv)
    params = None
    if a.energy_params:
        import json
        params = json.load(open(a.energy_params))
    rows = []
    for path in a.logs:
        r = parse_log(path, a.n_layers, a.layer_map)
        row = {"log": path, "finished": r["finished"], "tot_cycles": r["tot_cycles"],
               "n_kernels": len(r["kernels"])}
        tot_b = sum(r.get("bytes_layer", [])) or 1
        for l, b in enumerate(r.get("bytes_layer", [])):
            row[f"bytes_L{l}"] = b
            row[f"share_L{l}"] = round(b / tot_b, 4)
        for l, x in enumerate(r.get("rho_layer", [])):
            row[f"rho_L{l}"] = round(x, 5)
            row[f"n_ref_L{l}"] = r["n_ref_layer"][l]
        if r["placement"]:
            row["translated"], row["identity"], row["chunk"] = r["placement"]
        if r["n_mem"]:
            e = dram_energy(r, a.n_layers, a.layer_map, a.dram_mhz, params, a.refresh_mode)
            row["E_total_uJ"] = round(sum(e["total"]) * 1e6, 3)
            row["E_ref_uJ"] = round(sum(e["ref"]) * 1e6, 3)
            for l in range(a.n_layers):
                row[f"E_ref_L{l}_uJ"] = round(e["ref"][l] * 1e6, 4)
                row[f"P_L{l}_W"] = round(e["power_w"][l], 4)
        rows.append(row)
    keys = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    out = open(a.csv, "w", newline="") if a.csv else sys.stdout
    w = csv.DictWriter(out, fieldnames=keys)
    w.writeheader()
    w.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
