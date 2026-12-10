#!/usr/bin/env python3
"""Are the step 6 tests any good?   python3 stack3d/tests/mutation_controller.py [-k NAME]

Plants one deliberate bug at a time in a copy of the controller (controller.py, from_run.py) and runs
tests/py/test_controller.py and tests/py/test_step6_integration.py on it. Every planted bug must make at least one test
fail; a bug that survives is a blind spot in the tests. The repo itself is never changed (each bug runs in a temp copy).
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
CTRL = 'stack3d/controller/controller.py'
RUN = 'stack3d/controller/from_run.py'
TESTS = ['stack3d/tests/py/test_controller.py', 'stack3d/tests/py/test_step6_integration.py']

BUGS = [   # (name, file, text in the file, replacement)
    ('Eq 1 rounds down instead of up', CTRL,
     "np.ceil((np.asarray(t_c, dtype=float) - d['T_base_C']) / d['degC_per_doubling'] - 1e-9)",
     "np.floor((np.asarray(t_c, dtype=float) - d['T_base_C']) / d['degC_per_doubling'])"),
    ('Eq 1 threshold off by one step', CTRL, "return np.maximum(0, np.ceil(", "return np.maximum(0, 1 + np.ceil("),
    ('Eq 2 upside down', CTRL, "return P['power']['dram']['trfc_ns'] / trefi_ns(k, P)", "return trefi_ns(k, P) / P['power']['dram']['trfc_ns']"),
    ('Eq 5 refresh power missing the channel count', CTRL,
     "return s['channels_per_layer'] * d['idd5b_minus_idd3n_a'] * d['vdd'] * rho", "return d['idd5b_minus_idd3n_a'] * d['vdd'] * rho"),
    ('refresh load uses tREFI instead of tRFC', CTRL,
     "    rho = P['power']['dram']['trfc_ns'] / tref\n", "    rho = P['power']['stack']['trefi_ns'] / tref * 0.07\n"),
    ('Eq 6 exponent wrong', CTRL, "a = math.log(f2 / f1) / math.log(m2 / m1)", "a = 1.0 + math.log(f2 / f1) / math.log(m2 / m1)"),
    ('Eq 6 failures inside the specified window', CTRL, "return np.where(m > 1.0 + 1e-12, np.minimum(", "return np.where(m > 0.5, np.minimum("),
    ('Eq 6 hotter treated as cooler', CTRL,
     "* 2.0 ** ((np.asarray(t_c, dtype=float) - d['T_base_C']) / d['degC_per_doubling'])",
     "* 2.0 ** ((d['T_base_C'] - np.asarray(t_c, dtype=float)) / d['degC_per_doubling'])"),
    ('Eq 6 ignores reads (always waits the full window)', CTRL,
     "m = wait_multiple(min(win, idle_s * 1e3), T[cells.idx[j]], P)", "m = wait_multiple(win, T[cells.idx[j]], P)"),
    ('Eq 6 uses the hottest node instead of every node', CTRL,
     "p += alloc[c][j] / tot * sh * float(fail_fraction(m, P).mean())", "p += alloc[c][j] / tot * sh * float(fail_fraction(m, P).max())"),
    ('per-layer controller looks at the whole stack', CTRL,
     "    elif controller.startswith('per_layer'):\n        unit = cells.layer", "    elif controller.startswith('per_layer'):\n        unit = np.zeros(cells.n, dtype=int)"),
    ('per-region controller looks at the whole layer', CTRL,
     "    elif controller.startswith('per_region'):\n        unit = np.arange(cells.n)", "    elif controller.startswith('per_region'):\n        unit = cells.layer"),
    ('control unit follows its coolest cell', CTRL,
     "tu = np.full(unit.max() + 1, -np.inf); np.maximum.at(tu, unit, t)", "tu = np.full(unit.max() + 1, np.inf); np.minimum.at(tu, unit, t)"),
    ('cell temperature is the average, not the hottest spot', CTRL,
     "return np.array([T[i].max() for i in self.idx])", "return np.array([T[i].mean() for i in self.idx])"),
    ('relaxed cap ignored', CTRL,
     "kr = np.minimum(ks, c['relaxed_cap_steps']) if controller.endswith('_relaxed') else ks.copy()", "kr = ks.copy()"),
    ('sensor margin subtracted', CTRL, "t = np.asarray(t_cell, dtype=float) + c['sensor_margin_C']", "t = np.asarray(t_cell, dtype=float) - c['sensor_margin_C']"),
    ('hysteresis ignored', CTRL, "down = refresh_step(tu + c['hysteresis_C'], P)", "down = refresh_step(tu, P)"),
    ('rate may step down early', CTRL, "ku = np.where(up > cur, up, np.minimum(cur, down))", "ku = np.where(up > cur, up, np.minimum(cur, up))"),
    ('relaxed rows counted as strong in the refresh load', CTRL,
     "rate = cells.per_layer(strong_GB * 2.0 ** ks + relaxed_GB * 2.0 ** kr)", "rate = cells.per_layer((strong_GB + relaxed_GB) * 2.0 ** ks)"),
    ('refresh load not divided by layer capacity', CTRL,
     "+ relaxed_GB * 2.0 ** kr) / cells.layer_cap     #", "+ relaxed_GB * 2.0 ** kr) / cells.layer_cap.sum()     #"),
    ('unused rows forgotten', CTRL,
     "    return np.maximum(cells.cap - relaxed, 0.0), relaxed", "    return sum(alloc[c] for c in CLASSES) - relaxed, relaxed"),
    ('unused_rows=relaxed setting ignored', CTRL,
     "        if P['power']['stack']['unused_rows'] == 'relaxed':", "        if False:"),
    ('DRAM power ignores the placement (even split)', CTRL,
     "    acc = case.dram(layer_shares(alloc, cells), cells.N)", "    acc = case.dram(even_shares(cells.N), cells.N)"),
    ('background power dropped', CTRL,
     "        return self.bg_W + sum(self.class_W[c]", "        return 0.0 + sum(self.class_W[c]"),
    ('hot placements fill the coolest layers', CTRL,
     "groups = [np.flatnonzero(cells.layer == l) for l in np.argsort(-tl, kind='stable')]", "groups = [np.flatnonzero(cells.layer == l) for l in np.argsort(tl, kind='stable')]"),
    ('hot placements fill the coolest regions', CTRL,
     "groups = [np.array([c]) for c in np.argsort(-t_cell, kind='stable')]", "groups = [np.array([c]) for c in np.argsort(t_cell, kind='stable')]"),
    ('kv_hot_regions fills the cool region first', CTRL,
     "order = [np.array([j]) for j in g[np.argsort(-t_cell[g], kind='stable')]]", "order = [np.array([j]) for j in g[np.argsort(t_cell[g], kind='stable')]]"),
    ('striped weights not striped', CTRL,
     "g = np.flatnonzero(cells.layer == l); take = min(per, free[g].sum()); spill += per - take",
     "g = np.flatnonzero(cells.layer == l); take = min(per * (1 + l) * 2 / (cells.N + 1), free[g].sum()); spill += per - take"),
    ('placement loses data', CTRL, "        alloc[c] += a; free[:] = np.maximum(free - a, 0.0)", "        alloc[c] += 0.99 * a; free[:] = np.maximum(free - a, 0.0)"),
    ('steady solver ignores refresh heat', CTRL,
     "        T = model.steady(model.watts(pc, ps, acc + ref))", "        T = model.steady(model.watts(pc, ps, acc))"),
    ('steady solver stops after its first decision', CTRL,
     "        if (ks2 <= ks).all() and (kr2 <= kr).all():\n            converged = True; break", "        if it > 1:\n            converged = True; break"),
    ('steady solver lets rates fall back', CTRL,
     "        ks, kr = np.maximum(ks, ks2), np.maximum(kr, kr2)", "        ks, kr = ks2 * 0, kr2 * 0"),
    ('loop does not feed refresh heat back', CTRL,
     "x = sim.step(x, model.watts(ph[2].compute_W, ph[2].sram_W, acc_ph[j] + ref))", "x = sim.step(x, model.watts(ph[2].compute_W, ph[2].sram_W, acc_ph[j]))"),
    ('loop never updates the rates', CTRL, "        if (i + 1) % every == 0:\n            nks, nkr", "        if False:\n            nks, nkr"),
    ('loop energy counts the wrong time step', CTRL, "E += ref * dt; rho_sum += rho * dt", "E += ref * dt * 2; rho_sum += rho * dt"),
    ('loop under-refresh check disabled', CTRL, "short = need > ks", "short = need > ks + 99"),
    ('loop uses a fixed bin length', CTRL, "    return [('t=%g' % t, b['seconds'][i], Case(", "    return [('t=%g' % t, run.power.bin_s, Case("),
    ('time per token ignores refresh', CTRL, "t = np.where(D > 0, D / np.maximum(1.0 - rho, 0.0), 0.0)", "t = np.where(D > 0, D, 0.0)"),
    ('fill option drops the old idle bins', CTRL, "        for i, sh in T[c]['idle']: bins[i] = bins.get(i, 0.0) + sh * old", "        pass"),
    ('traffic shares not checked', CTRL, "        if abs(s - 1.0) > 1e-6: raise ValueError", "        if abs(s - 1.0) > 1e6: raise ValueError"),
    ('output mislabels config A', CTRL,
     "LETTER = {('interleaved', 'stack_wide'): 'A', ('interleaved', 'per_layer'): 'B'", "LETTER = {('interleaved', 'stack_wide'): 'B', ('interleaved', 'per_layer'): 'A'"),
    ('output writes the wrong layer total', CTRL,
     "'%.5f' % r['refresh_W'].sum(), vs(r['refresh_W'].sum()", "'%.5f' % r['refresh_W'].max(), vs(r['refresh_W'].sum()"),
    ('export: placement shares written for the wrong layer', CTRL,
     "for l in range(C.N): wp.writerow([cid, c, l, '%.9f' % sh[c][l]])", "for l in range(C.N): wp.writerow([cid, c, l, '%.9f' % sh[c][C.N - 1 - l]])"),
    ('export: refresh interval inverted', CTRL,
     "wr.writerow([cid, l, '%.4f' % (base / s_rate), '%.4f' % (base / r_rate)])", "wr.writerow([cid, l, '%.4f' % (base * s_rate / 4), '%.4f' % (base / r_rate)])"),
    ('export: strong and relaxed rows weighted wrongly', CTRL,
     "s_rate = (s_gb * 2.0 ** r['ks'][g]).sum() / s_gb.sum()", "s_rate = (2.0 ** r['ks'][g]).mean()"),
    ('export: infeasible configs not flagged', CTRL, "'refresh_keeps_up': bool((r['rho'] < 1).all())}", "'refresh_keeps_up': True}"),
    ('simulator channel count ignored', CTRL,
     "Q['power']['stack']['channels_per_layer'] = n_mem // N", "Q['power']['stack']['channels_per_layer'] = 8"),
    ('simulator channel count: background not rescaled', CTRL,
     "else Case(c.name, c.compute_W, c.sram_W, bg, c.class_W) for c in cases]", "else c for c in cases]"),
    ('from_run: read/write energy per byte, not per bit', RUN,
     "return {c: 8.0 * cb[c] * dram['e_rw_per_bit_j']", "return {c: cb[c] * dram['e_rw_per_bit_j']"),
    ('from_run: activations ignored', RUN, "+ cb[c] / stack['bytes_per_act'] * dram['e_act_pre_j'] for c in CLASSES}", "for c in CLASSES}"),
    ('from_run: background power per channel, not per die', RUN,
     "self.bg_w = stack['channels_per_layer'] * dram['idd3n_a'] * dram['vdd']", "self.bg_w = dram['idd3n_a'] * dram['vdd']"),
    ('from_run: phase power not time-weighted', RUN,
     "'compute_W': sum(steps[i]['P_compute_W'] * steps[i]['dt_s'] for i in idx) / t,",
     "'compute_W': sum(steps[i]['P_compute_W'] for i in idx) / len(idx),"),
    ('from_run: idle steps counted as decode', RUN, "    return r['dt_s'] > 0 and r['phase'] == name", "    return r['dt_s'] > 0 and (r['phase'] == name or r['phase'] == 'idle')"),
    ('from_run: rereads not taken out of consecutive reads', RUN,
     "consecutive = live - sum(b for _, b in reread)", "consecutive = live"),
    ('from_run: evicted rows counted as reread', RUN,
     "if r['class'] == c and r['ended_by'] == 'reread']", "if r['class'] == c and r['ended_by'] in ('reread', 'end')]"),
    ('from_run: last partial bin not trimmed', RUN, "        if 0 < last < bin_s * (1 - 1e-9):", "        if False:"),
    ('from_run: stored bytes not the peak', RUN,
     "    size = pm.peak_class_bytes(rows, meta)", "    size = {c: v * 0.5 for c, v in pm.peak_class_bytes(rows, meta).items()}"),
    ('low-KV baseline fills the hottest dies', CTRL, "order = groups if name == 'all_kv_hot' else groups[::-1]", "order = groups"),
    ('random placement ignores the seed', CTRL,
     "rng = np.random.default_rng(P['placement']['random_seed'] if seed is None else seed)", "rng = np.random.default_rng(0)"),
    ('random class spread evenly instead of piece by piece', CTRL,
     "a, where = _fill_random(size[rnd], free, cells, random_units(rnd, traffic, P), rng)", "a, where = _fill_uniform(size[rnd], free), []"),
    ('random pieces drawn without regard to free space', CTRL, "l = int(rng.choice(cells.N, p=w / w.sum()))", "l = int(rng.choice(np.flatnonzero(w > 0)))"),
    ('random placement: hot class not on the hottest die', CTRL,
     "hot, rnd = RANDOM_PLACEMENTS[name]\n        put(hot, _fill_ordered(size[hot], free, groups))",
     "hot, rnd = RANDOM_PLACEMENTS[name]\n        put(hot, _fill_uniform(size[hot], free))"),
    ('pieces of a random placement not taken from the run', RUN, "'attn_layers': layers.get(c, 0)", "'attn_layers': 0"),
    ('placement_units.csv names the wrong die', CTRL, "wu.writerow([cid, c, u, l])", "wu.writerow([cid, c, u, 0])"),
]


def copy_repo(dst):
    for sub in ('stack3d/controller', 'stack3d/thermal', 'stack3d/power', 'stack3d/tools', 'stack3d/tests/py', 'stack3d/tests/data'):
        shutil.copytree(os.path.join(REPO, sub), os.path.join(dst, sub), ignore=shutil.ignore_patterns('__pycache__'))


def run(path=None, old=None, new=None):
    d = tempfile.mkdtemp()
    try:
        copy_repo(d)
        if path:
            p = os.path.join(d, path); s = open(p).read(); open(p, 'w').write(s.replace(old, new))
        r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-x', '-p', 'no:cacheprovider'] + TESTS, cwd=d, capture_output=True, text=True)
        fails = [l.split('::')[-1].split()[0] for l in r.stdout.splitlines() if l.startswith('FAILED')]
        return r.returncode, fails
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('-k', default='', help='only bugs whose name contains this')
    a = ap.parse_args()
    rc, fails = run()
    print('unchanged code: %s' % ('all tests pass' if rc == 0 else 'TESTS FAIL %s' % fails))
    if rc != 0: return 1
    survived = []
    bugs = [b for b in BUGS if a.k in b[0]]
    for name, path, old, new in bugs:
        n = open(os.path.join(REPO, path)).read().count(old)
        if n != 1:
            print('??       cannot plant %r (pattern found %d times in %s)' % (name, n, path)); survived.append(name); continue
        rc, fails = run(path, old, new)
        print('%-8s %-62s %s' % ('caught' if rc else 'MISSED', name, ', '.join(fails[:2])))
        if rc == 0: survived.append(name)
    print('\n%d of %d planted bugs caught' % (len(bugs) - len(survived), len(bugs)))
    if survived: print('not caught:', survived)
    return 1 if survived else 0


if __name__ == '__main__':
    sys.exit(main())
