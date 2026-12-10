#!/usr/bin/env python3
"""Read a step 4a serving run (traffic.csv, kv_idle.csv, meta.json) through the step 5 power model, in the form the
step 6 controller needs.

    from_run.py summary --run-dir RUN/ [--params logic_params.json] [--out DIR]

What the controller takes from the run:

  Power per phase (prefill / decode / mixed / idle / busy / all), from stack3d/power/power_model.py with the same
  parameters (--params, as for `power_model.py run`):
    compute and SRAM block of the logic die           (power_model.logic_power, time-weighted per phase)
    DRAM background per die                           channels * IDD3N * VDD
    DRAM read/write + activation power per class      the power one die would draw if it held all of that class;
                                                      a die holding the share s of a class draws s times that
                                                      (this is power_model.dram_power, split by class)
  Refresh power is NOT taken from the power model: the controller sets the refresh rates and adds refresh power with
  the power model's own Eq 5 constants (power_model.refresh_power).

  Data per class (weights, local_kv, global_kv):
    stored bytes          power_model.peak_class_bytes (the same sizes power_model.py and stack3d_prep.py use for
                          relaxed-row fractions)
    bytes per decode step power_model.class_bytes_of averaged over decode steps (Eq 4, time per token)
    attention layers      how many of the model's layers keep their KV in the class (meta.json kv_groups); the *_random
                          placements put each layer's KV whole on one die
    read-gap histogram    for every byte read, how long it sat since its previous read. Rows read in consecutive
                          steps: the step time. Rows read after a pause: kv_idle.csv rows with ended_by = reread.
                          Evicted and end-of-run rows are never read again, so they cannot turn a bit flip into a
                          wrong answer and are left out (Eq 6 is a rate per bit read).
"""
import argparse
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(HERE, '..', 'power'), os.path.join(HERE, '..', 'tools')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import power_model as pm  # noqa: E402

CLASSES = ('weights', 'local_kv', 'global_kv')
PHASES = ('prefill', 'decode', 'mixed', 'idle', 'busy', 'all')


def power_params(path=''):
    """power_model.py parameters (DEFAULT_PARAMS overridden by a --params JSON such as logic_params_a100.json)."""
    return pm.merge_params(pm.DEFAULT_PARAMS, json.load(open(path)) if path else {})


def class_dram_energy_j(row, dram, stack):
    """Read/write + activation energy of each class in one traffic row, if one die held all of it (power_model.dram_power)."""
    if row['phase'] == 'idle' or row['dt_s'] <= 0:
        return {c: 0.0 for c in CLASSES}
    cb = pm.class_bytes_of(row)
    return {c: 8.0 * cb[c] * dram['e_rw_per_bit_j'] + cb[c] / stack['bytes_per_act'] * dram['e_act_pre_j'] for c in CLASSES}


def _phase_of(name, r):
    if name == 'all': return r['dt_s'] > 0
    if name == 'busy': return r['dt_s'] > 0 and r['phase'] != 'idle'
    return r['dt_s'] > 0 and r['phase'] == name


class RunPower:
    """Power of a serving run, per phase (steady) and per time bin (loop), with DRAM read/write power kept per class."""

    def __init__(self, run_dir, params, bin_s=0.1):
        self.run_dir = run_dir
        self.params = params
        self.rows, self.meta = pm.load_run(run_dir)
        stack, dram = params['stack'], params['dram']
        self.bg_w = stack['channels_per_layer'] * dram['idd3n_a'] * dram['vdd']
        steps, _ = pm.compute_steps(self.rows, self.meta, params)          # logic power does not depend on placement
        self.phases = {}
        for name in PHASES:
            idx = [i for i, r in enumerate(self.rows) if _phase_of(name, r)]
            t = sum(self.rows[i]['dt_s'] for i in idx)
            if t <= 0: continue
            e = {c: 0.0 for c in CLASSES}
            for i in idx:
                for c, v in class_dram_energy_j(self.rows[i], dram, stack).items(): e[c] += v
            self.phases[name] = {
                'time_s': t,
                'compute_W': sum(steps[i]['P_compute_W'] * steps[i]['dt_s'] for i in idx) / t,
                'sram_W': sum(steps[i]['P_sram_W'] * steps[i]['dt_s'] for i in idx) / t,
                'class_W': {c: e[c] / t for c in CLASSES},
            }
        # time bins for the loop: the same binning as power_model.bin_trace (a step's energy spread over its own duration)
        trace = pm.bin_trace(steps, 1, bin_s)
        nb = len(trace)
        self.bin_s = bin_s
        self.bins = {'t_s': [b[0] for b in trace], 'compute_W': [b[1][0] for b in trace], 'sram_W': [b[1][1] for b in trace],
                     'seconds': [bin_s] * nb, 'class_W': {c: [0.0] * nb for c in CLASSES}}
        for r in self.rows:
            a, b = r['t_start_s'], r['t_start_s'] + r['dt_s']
            if b <= a: continue
            ec = class_dram_energy_j(r, dram, stack)
            i = min(nb - 1, int(a / bin_s))
            while i < nb and i * bin_s < b:
                ov = min(b, (i + 1) * bin_s) - max(a, i * bin_s)
                if ov > 0:
                    for c in CLASSES: self.bins['class_W'][c][i] += ec[c] * ov / (b - a) / bin_s
                i += 1
        # the run ends partway through the last bin: power_model.bin_trace spreads that bin's energy over the full width
        # (so it reads low). For the thermal loop the last bin lasts only as long as the run did, at its real power.
        last = trace[-1][2]
        if 0 < last < bin_s * (1 - 1e-9):
            f = bin_s / last
            self.bins['seconds'][-1] = last
            for k in ('compute_W', 'sram_W'): self.bins[k][-1] *= f
            for c in CLASSES: self.bins['class_W'][c][-1] *= f

    def dram_nonrefresh_w(self, class_w, layer_shares):
        """Per-die DRAM power without refresh: background + each class's read/write power times its share on the die."""
        n = len(next(iter(layer_shares.values())))
        return [self.bg_w + sum(class_w[c] * layer_shares[c][l] for c in CLASSES) for l in range(n)]


def read_gap_histogram(rows, meta, idle_rows, bins_per_decade=8):
    """For each KV class: list of (seconds since the previous read, share of bytes read). See the module docstring."""
    block = {}
    for g in meta.get('kv_groups', []):
        block[g['cls']] = max(block.get(g['cls'], 0), g['block_bytes'])
    out = {}
    for c in ('local_kv', 'global_kv'):
        acc = {}

        def add(gap, nbytes):
            if nbytes <= 0 or gap <= 0: return
            k = int(math.floor(math.log10(gap) * bins_per_decade))
            s = acc.setdefault(k, [0.0, 0.0]); s[0] += nbytes; s[1] += nbytes * gap

        reread = [(float(r['idle_s']), float(r['bytes'])) for r in idle_rows if r['class'] == c and r['ended_by'] == 'reread']
        live = sum(r['%s_live_blocks' % c] * block.get(c, 0) for r in rows if r['phase'] != 'idle' and r['dt_s'] > 0)
        consecutive = live - sum(b for _, b in reread)                 # the rest was read in the step before as well
        if consecutive < -1e-6 * max(live, 1):
            raise ValueError('%s: more %s bytes reread after a pause than read in all steps' % (meta.get('model', 'run'), c))
        steps = [r for r in rows if r['phase'] != 'idle' and r['dt_s'] > 0 and r['%s_live_blocks' % c] > 0]
        w = sum(r['%s_live_blocks' % c] for r in steps)
        for r in steps:                                                # consecutive reads: gap = step time, weighted by live bytes
            add(r['dt_s'], max(consecutive, 0.0) * r['%s_live_blocks' % c] / w if w else 0.0)
        for gap, b in reread:
            add(gap, b)
        tot = sum(v[0] for v in acc.values())
        out[c] = [(v[1] / v[0], v[0] / tot) for _, v in sorted(acc.items())] if tot > 0 else []
    return out


def traffic_from_run(rows, meta, idle_rows):
    """The controller's data description (sizes in GB = 1e9 bytes)."""
    size = pm.peak_class_bytes(rows, meta)
    dec = [r for r in rows if r['phase'] == 'decode' and r['dt_s'] > 0] or [r for r in rows if r['phase'] != 'idle' and r['dt_s'] > 0]
    if not dec:
        raise ValueError('the run has no busy steps')
    per_step = {c: sum(pm.class_bytes_of(r)[c] for r in dec) / len(dec) for c in CLASSES}
    gaps = read_gap_histogram(rows, meta, idle_rows)
    mean_dt = sum(r['dt_s'] for r in dec) / len(dec)
    layers = {}
    for g in meta.get('kv_groups', []):
        layers[g['cls']] = layers.get(g['cls'], 0) + int(g.get('n_layers', 0))
    T = {}
    for c in CLASSES:
        T[c] = {'stored_GB': size[c] / 1e9, 'bytes_per_step_GB': per_step[c] / 1e9,
                'idle': gaps.get(c) or [(mean_dt, 1.0)], 'attn_layers': layers.get(c, 0)}
    return T


def read_idle(run_dir):
    p = os.path.join(run_dir, 'kv_idle.csv')
    if not os.path.exists(p):
        return []
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


class Run:
    """Everything the controller reads from one step 4a run directory."""

    def __init__(self, run_dir, params_path='', bin_s=0.1):
        self.params = power_params(params_path)
        self.power = RunPower(run_dir, self.params, bin_s)
        self.traffic = traffic_from_run(self.power.rows, self.power.meta, read_idle(run_dir))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest='cmd', required=True)
    s = sp.add_parser('summary', help='print (and optionally write) what the controller reads from a run')
    s.add_argument('--run-dir', required=True)
    s.add_argument('--params', default='', help='power_model.py --params JSON, e.g. stack3d/power/logic_params_a100.json')
    s.add_argument('--out', default='')
    a = p.parse_args(argv)
    run = Run(a.run_dir, a.params)
    print('phase      time_s   compute_W  sram_W  DRAM per die at an even split of every class (W)')
    for name, ph in run.power.phases.items():
        print('%-8s %8.2f %10.1f %7.1f   %.3f' % (name, ph['time_s'], ph['compute_W'], ph['sram_W'],
                                                 run.power.bg_w + sum(ph['class_W'].values()) / run.params['stack']['n_layers']))
    for c, t in run.traffic.items():
        print('%-9s stored %.3f GB, %.3f GB per decode step, %d read-gap bins' % (c, t['stored_GB'], t['bytes_per_step_GB'], len(t['idle'])))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'traffic_summary.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['class', 'stored_GB', 'bytes_per_step_GB', 'gap_s', 'share'])
            for c, t in run.traffic.items():
                for g, sh in t['idle']: w.writerow([c, '%.6g' % t['stored_GB'], '%.6g' % t['bytes_per_step_GB'], '%.6g' % g, '%.6g' % sh])
        with open(os.path.join(a.out, 'power_cases.csv'), 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['phase', 'time_s', 'compute_W', 'sram_W', 'dram_bg_W'] + ['%s_rw_act_W' % c for c in CLASSES])
            for name, ph in run.power.phases.items():
                w.writerow([name, '%.4f' % ph['time_s'], '%.4f' % ph['compute_W'], '%.4f' % ph['sram_W'], '%.4f' % run.power.bg_w] +
                           ['%.4f' % ph['class_W'][c] for c in CLASSES])
        print('wrote', a.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())
