#!/usr/bin/env python3
"""
Step 3 of the workflow: the thermal response model.

It replaces calling MFIT. Step 2 saved, for every stack design, MFIT's thermal network
(conductance matrix G, heat capacities C) and the temperature rise per watt of each heat source.
This module turns one of those files into a model that answers, in microseconds:

    steady state   T = ambient + R @ watts                      (exact, same numbers as MFIT)
    over time      a small reduced model stepped with any time step (checked against MFIT's transient solver)

Needs only numpy and scipy (no MFIT, no SuperLU).

Input: one design file <sweep>/net/<tag>.npz from stack3d/thermal/sweep.py (workflow step 2).

Use as a library
    from thermal_model import StackModel
    m   = StackModel('../3D-STARR-build/thermal/sweep/net/N08_kz10_h10000.npz')
    w   = m.watts(compute=300, sram=30, dram=2.0)        # or dram=[...] one value per die
    T   = m.steady(w)                                    # deg C at every logic / DRAM node
    tab = m.summarize(T, 'hotcool')                      # rows: layer, region, min, avg, max
    sim = m.transient(dt=0.05)                           # reduced model, exact for a constant power per step
    x   = sim.steady_state(m.watts(compute=100, sram=10, dram=0.5))
    for k in range(200):
        x = sim.step(x, w)                               # w may change every step (the controller's refresh power)
        T = sim.temps(x)

Use from the command line
    python3 stack3d/thermal/thermal_model.py info   --net $NET/N08_kz10_h10000.npz
    python3 stack3d/thermal/thermal_model.py check  --net $NET/N08_kz10_h10000.npz      # accuracy and speed of the reduced model
    python3 stack3d/thermal/thermal_model.py tables --net $NET --out $OUT --power POWER/power_steady.csv --jobs 8
    python3 stack3d/thermal/thermal_model.py run    --net $NET/N04_kz10_h10000.npz --workload POWER/power_trace.csv --out $OUT
  POWER/ is the output folder of stack3d/power/power_model.py run (workflow step 5). Its per-die DRAM columns
  (P_dram_L0_W ... ) must match the design's number of DRAM dies (L0 = DRAM 1, next to the logic die).
  Hand-written files work too: power cases as case,compute_W,sram_W,dram_W_per_die and workloads as
  phase,seconds,compute_W,sram_W,dram_W_per_die (one DRAM number for every die).
"""
import argparse, csv, glob, json, math, os, re, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '4')          # with dozens of threads numpy stalls on shared login nodes
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu

SHIFTS = (0.0, 0.3, 3.0, 30.0, 300.0, 3000.0)   # 1/s: expansion points of the reduced model (time scales from seconds to sub-millisecond)
MOMENTS = 2                                      # vectors per expansion point and per heat source


def refresh_steps(t_c):
    """Eq 1: how many times the refresh interval has halved at this temperature (0 up to 85 C, 1 up to 95 C, ...)."""
    return int(max(0, math.ceil((t_c - 85.0) / 10.0 - 1e-9)))


class StackModel:
    def __init__(self, net_file, heatsink_J_per_K=0.0):
        z = np.load(net_file)
        self.file = net_file
        self.params = json.loads(str(z['params']))
        self.tag = self.params['tag']
        self.n = int(z['n'])
        self.G = sp.csr_matrix((z['G_data'], z['G_indices'], z['G_indptr']), shape=(self.n, self.n)).tocsc()
        self.C = np.array(z['C'], dtype=float)
        self.ambient_C = float(z['ambient_K']) - 273.15
        names = [str(s) for s in z['layer_names']]
        start, count, nx = z['layer_start'], z['layer_count'], z['layer_nx']
        self.all_layers = names
        self.slices = {nm: slice(int(s), int(s + c)) for nm, s, c in zip(names, start, count)}
        self.grid = int(nx[names.index('logic')])                       # nodes per die edge
        self.N = sum(1 for nm in names if nm.startswith('dram_'))
        self.layers = ['logic'] + ['dram_%d' % k for k in range(1, self.N + 1)]     # dram_1 = next to the logic die
        self.rows = np.concatenate([np.arange(self.slices[l].start, self.slices[l].stop) for l in self.layers])
        self.nd = self.grid * self.grid                                 # nodes per die
        self.hot = np.array(z['hot_mask'], dtype=bool)                  # die squares that sit over a compute block
        self.sources = [str(s) for s in z['source_names']]
        self.nominal = np.array(z['source_watts'], dtype=float)
        self.R_full = np.array(z['R_per_watt'], dtype=float)            # K per W, all nodes x sources
        self.R = self.R_full[self.rows]                                 # K per W, logic + DRAM nodes
        # where each source puts its heat (unit-watt columns), rebuilt from MFIT's nominal node powers
        P = np.array(z['P_nominal'], dtype=float)
        B = np.zeros((self.n, len(self.sources)))
        lg = self.slices['logic']
        for j, s in enumerate(self.sources):
            if s == 'compute': B[lg, j] = np.where(self.hot, P[lg], 0.0)
            elif s == 'sram':  B[lg, j] = np.where(self.hot, 0.0, P[lg])
            else:              B[self.slices[s], j] = P[self.slices[s]]
        self.B = B / B.sum(axis=0)
        # optional: heat capacity of a heatsink sitting on the lid (MFIT models the heatsink as a pure boundary, with no thermal mass)
        self.C_eff = self.C.copy()
        if heatsink_J_per_K > 0:
            top = self.slices[names[-1]]
            self.C_eff[top] += heatsink_J_per_K / (top.stop - top.start)
        self._rom = None
        self._regions = {}

    # ------------------------------------------------------------------ power vectors
    def watts(self, compute=0.0, sram=0.0, dram=0.0):
        """Power vector in the model's source order. dram: one number for every die, or a list with one value per die."""
        d = np.broadcast_to(np.asarray(dram, dtype=float), (self.N,)) if np.ndim(dram) == 0 else np.asarray(dram, dtype=float)
        if d.shape != (self.N,):
            raise ValueError('%s has %d DRAM dies but the power has %d DRAM values' % (self.tag, self.N, d.size))
        w = np.zeros(len(self.sources))
        for j, s in enumerate(self.sources):
            w[j] = compute if s == 'compute' else sram if s == 'sram' else d[int(s.split('_')[1]) - 1]
        if 'sram' not in self.sources: w[self.sources.index('compute')] += sram     # uniform floorplan: one logic source
        return w

    # ------------------------------------------------------------------ steady state
    def steady(self, w):
        """deg C at the logic + DRAM nodes (layer order = self.layers, 'grid x grid' nodes each)."""
        return self.ambient_C + self.R @ np.asarray(w, dtype=float)

    def steady_floorplan(self, logic_map_W, dram=0.0):
        """Steady state for ANY logic power map (grid x grid array of watts per square, indexed [x, y]). Solves MFIT's network directly."""
        p = np.zeros(self.n)
        p[self.slices['logic']] = np.asarray(logic_map_W, dtype=float).reshape(-1)
        d = np.broadcast_to(np.asarray(dram, dtype=float), (self.N,))
        for k in range(1, self.N + 1):
            sl = self.slices['dram_%d' % k]; p[sl] = d[k - 1] / (sl.stop - sl.start)
        if not hasattr(self, '_lu0'): self._lu0 = splu(self.G)
        return self.ambient_C + self._lu0.solve(p)[self.rows]

    # ------------------------------------------------------------------ regions of a die
    def regions(self, scheme='hotcool'):
        """List of (layer, region name, positions into the temperature vector).
        scheme: 'die' (whole die), 'hotcool' (over the compute block / over the SRAM strip), 'tilesK' (K x K equal tiles, e.g. tiles4)."""
        if scheme in self._regions: return self._regions[scheme]
        g = self.grid
        if scheme == 'die':
            parts = [('die', np.arange(self.nd))]
        elif scheme == 'hotcool':
            parts = [('over_compute', np.flatnonzero(self.hot))]
            if (~self.hot).any(): parts.append(('over_sram', np.flatnonzero(~self.hot)))
        elif scheme.startswith('tiles'):
            K = int(scheme[5:]); ix, iy = np.divmod(np.arange(self.nd), g)
            tile = (ix * K // g) * K + (iy * K // g)
            parts = [('tile_x%d_y%d' % divmod(t, K), np.flatnonzero(tile == t)) for t in range(K * K)]
        else:
            raise ValueError('unknown region scheme ' + scheme)
        out = [(l, nm, i * self.nd + idx) for i, l in enumerate(self.layers) for nm, idx in parts]
        self._regions[scheme] = out
        return out

    def summarize(self, T, scheme='hotcool'):
        return [{'layer': l, 'region': nm, 'min': float(T[idx].min()), 'avg': float(T[idx].mean()), 'max': float(T[idx].max()),
                 'frac_ge_85C': float((T[idx] >= 85).mean()), 'refresh_steps': refresh_steps(float(T[idx].max()))}
                for l, nm, idx in self.regions(scheme)]

    # ------------------------------------------------------------------ over time
    def reduce(self, shifts=SHIFTS, moments=MOMENTS, tol=1e-10):
        """Reduced model of the network: a few dozen states instead of thousands.
        Projection onto the response of the network to each heat source at several rates (rational Krylov, congruence
        transform, so it stays stable and its steady state is exactly MFIT's). Stored as independent decaying modes."""
        Cd = sp.diags(self.C_eff)
        cols = []
        for s in shifts:
            lu = splu((self.G + s * Cd).tocsc())
            X = lu.solve(self.B); cols.append(X)
            for _ in range(moments - 1):
                X = lu.solve(Cd @ X); cols.append(X)
        K = np.hstack(cols); K /= np.linalg.norm(K, axis=0)
        U, sv, _ = np.linalg.svd(K, full_matrices=False)
        V = U[:, sv > tol * sv[0]]
        Gr = V.T @ (self.G @ V); Cr = V.T @ (self.C_eff[:, None] * V)
        lam, Phi = la.eigh((Gr + Gr.T) / 2, (Cr + Cr.T) / 2)            # Phi' Cr Phi = I, Phi' Gr Phi = diag(lam)
        self._rom = {'lam': lam, 'Bm': Phi.T @ (V.T @ self.B), 'Lm': V[self.rows] @ Phi, 'shifts': tuple(shifts), 'moments': moments}
        return self._rom

    def transient(self, dt, **kw):
        if self._rom is None or kw: self.reduce(**kw)
        return Transient(self, dt)

    def time_constants(self):
        if self._rom is None: self.reduce()
        return 1.0 / self._rom['lam']

    def step_response(self, source, times, rows=None):
        """Rise (K per W) at the chosen node positions after the given source switches on at t = 0."""
        if self._rom is None: self.reduce()
        r = self._rom; j = self.sources.index(source)
        L = r['Lm'] if rows is None else r['Lm'][rows]
        g = r['Bm'][:, j] / r['lam']
        return np.stack([L @ (g * (1 - np.exp(-r['lam'] * t))) for t in np.atleast_1d(times)])


class Transient:
    """x' = -lam x + Bm w,  T = ambient + Lm x.  One step is exact when the power is constant during the step."""
    def __init__(self, model, dt):
        r = model._rom
        self.m, self.dt = model, dt
        self.lam, self.Bm, self.Lm = r['lam'], r['Bm'], r['Lm']
        self.a = np.exp(-self.lam * dt)
        self.b = (1.0 - self.a) / self.lam
        self.states = len(self.lam)

    def zero(self):                      # everything at ambient
        return np.zeros(self.states)

    def steady_state(self, w):           # state after the power w has been on forever
        return (self.Bm @ np.asarray(w, dtype=float)) / self.lam

    def step(self, x, w):
        return self.a * x + self.b * (self.Bm @ np.asarray(w, dtype=float))

    def temps(self, x):                  # deg C at the logic + DRAM nodes
        return self.m.ambient_C + self.Lm @ x


# ---------------------------------------------------------------------- workload files
def _csv_rows(path):
    lines = [l for l in open(path) if l.strip() and not l.lstrip().startswith('#')]
    return list(csv.DictReader(lines))


def _dram_columns(header):
    cols = sorted((c for c in header if re.fullmatch(r'P_dram_L\d+_W', c)), key=lambda c: int(c[8:-2]))
    if [int(c[8:-2]) for c in cols] != list(range(len(cols))):
        raise ValueError('DRAM columns must be P_dram_L0_W, P_dram_L1_W, ... without gaps')
    return cols


def read_power_cases(path):
    """Steady power levels: list of (case, compute_W, sram_W, dram) with dram one number or a list per die.
    Reads power_steady.csv of stack3d/power/power_model.py (step 5; one case per phase) or a hand-written
    case,compute_W,sram_W,dram_W_per_die file."""
    rows = _csv_rows(path)
    if rows and 'P_compute_W' in rows[0]:
        cols = _dram_columns(rows[0].keys())
        return [(r['phase'], float(r['P_compute_W']), float(r['P_sram_W']), [float(r[c]) for c in cols]) for r in rows]
    return [(r['case'], float(r['compute_W']), float(r['sram_W']), float(r['dram_W_per_die'])) for r in rows]


def read_workload(path):
    """Power over time: list of (phase, seconds, compute_W, sram_W, dram).
    Reads power_trace.csv of stack3d/power/power_model.py (step 5; one row per time bin) or a hand-written
    phase,seconds,compute_W,sram_W,dram_W_per_die file."""
    rows = _csv_rows(path)
    if rows and 'P_compute_W' in rows[0]:
        cols = _dram_columns(rows[0].keys())
        t = [float(r['t_s']) for r in rows]
        dt = [b - a for a, b in zip(t, t[1:])]
        dt.append(dt[-1] if dt else 0.1)
        if min(dt) <= 0: raise ValueError('%s: t_s must increase' % path)
        return [('t=%g' % ti, d, float(r['P_compute_W']), float(r['P_sram_W']), [float(r[c]) for c in cols])
                for ti, d, r in zip(t, dt, rows)]
    return [(r['phase'], float(r['seconds']), float(r['compute_W']), float(r['sram_W']), float(r['dram_W_per_die'])) for r in rows]


DEFAULT_CASES = [('nominal', 300.0, 30.0, 2.0)]


# ---------------------------------------------------------------------- commands
def tables_one(a):
    f, cases, tiles = a
    m = StackModel(f)
    schemes = ['die', 'hotcool'] + (['tiles%d' % tiles] if tiles else [])
    tt, tp = [], []
    for sc in schemes:
        for l, nm, idx in m.regions(sc):
            for j, s in enumerate(m.sources):
                tt.append((m.tag, l, nm, s, '%.6g' % m.R[idx, j].mean(), '%.6g' % m.R[idx, j].max()))
    for case, pc, ps, pd in cases:
        T = m.steady(m.watts(pc, ps, pd))
        for sc in schemes:
            for r in m.summarize(T, sc):
                tp.append((m.tag, case, r['layer'], r['region'], '%.3f' % r['min'], '%.3f' % r['avg'], '%.3f' % r['max'],
                           '%.4f' % r['frac_ge_85C'], r['refresh_steps']))
    return m.tag, tt, tp


def cmd_tables(a):
    files = sorted(glob.glob(os.path.join(a.net, '*.npz')))
    if a.only: files = [f for f in files if re.search(a.only, os.path.basename(f))]
    cases = read_power_cases(a.power) if a.power else DEFAULT_CASES
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    jobs = [(f, cases, a.tiles) for f in files]
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.get_context('spawn').Pool(a.jobs) as pool: res = pool.map(tables_one, jobs, chunksize=4)
    else:
        res = [tables_one(j) for j in jobs]
    with open(os.path.join(a.out, 'thermal_table.csv'), 'w', newline='') as f1, open(os.path.join(a.out, 'temps_per_layer.csv'), 'w', newline='') as f2:
        w1, w2 = csv.writer(f1), csv.writer(f2)
        w1.writerow(['tag', 'layer', 'region', 'source', 'avg_K_per_W', 'max_K_per_W'])
        w2.writerow(['tag', 'case', 'layer', 'region', 'min_C', 'avg_C', 'max_C', 'frac_ge_85C', 'refresh_steps'])
        for _, tt, tp in res:
            w1.writerows(tt); w2.writerows(tp)
    print('%d designs, %d power cases -> %s/thermal_table.csv, temps_per_layer.csv  (%.0f s)' % (len(res), len(cases), a.out, time.time() - t0))


def cmd_info(a):
    m = StackModel(a.net, a.heatsink_J_per_K)
    print('design %s: %d nodes, %d DRAM dies, %d x %d squares per die' % (m.tag, m.n, m.N, m.grid, m.grid))
    print('heat sources:', ', '.join('%s (%.4g W nominal)' % (s, w) for s, w in zip(m.sources, m.nominal)))
    t0 = time.time(); r = m.reduce(); tau = 1 / r['lam']
    print('reduced model: %d states (built in %.2f s); time constants from %.3g s down to %.3g s' % (len(tau), time.time() - t0, tau.max(), tau.min()))
    T = m.steady(m.nominal)
    print('\nsteady state at nominal power (deg C)\n%-8s %-13s %7s %7s %7s  refresh steps' % ('layer', 'region', 'min', 'avg', 'max'))
    for r_ in m.summarize(T, 'hotcool'):
        print('%-8s %-13s %7.2f %7.2f %7.2f  %d' % (r_['layer'], r_['region'], r_['min'], r_['avg'], r_['max'], r_['refresh_steps']))
    idx = m.regions('hotcool')[2][2] if len(m.regions('hotcool')) > 2 else m.regions('die')[1][2]
    ts = np.logspace(-4, 2.5, 600); y = m.step_response(m.sources[0], ts, idx).mean(axis=1); y /= y[-1]
    print('\nDRAM 1 (over the compute block) after a step in compute power: ' +
          ', '.join('%d%% in %.3g s' % (p, ts[np.searchsorted(y, p / 100)]) for p in (10, 50, 90, 99)))


def cmd_check(a):
    """Reduced model vs one three times its size on a changing workload (idle, prefill, decode, idle; 0.5 s per level; cold start)."""
    m = StackModel(a.net); big = StackModel(a.net)
    t0 = time.time(); m.reduce(); tb = time.time() - t0
    big.reduce(shifts=(0, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000), moments=3)
    seq = [(100, 10, 0.5), (400, 30, 1), (400, 30, 1), (300, 30, 2), (300, 30, 2), (100, 10, 0.5)]
    dt = 0.005; s1, s2 = m.transient(dt), big.transient(dt); x1, x2 = s1.zero(), s2.zero(); err = 0.0; el = 0.0
    for c in seq:
        w = m.watts(*c)
        for _ in range(100):
            t0 = time.perf_counter(); x1 = s1.step(x1, w); el += time.perf_counter() - t0
            x2 = s2.step(x2, w); err = max(err, float(np.abs(s1.Lm @ x1 - s2.Lm @ x2).max()))
    ss = float(np.abs(s1.Lm @ s1.steady_state(m.nominal) - m.R @ m.nominal).max())
    print('%s: %d nodes -> %d states (built in %.2f s), %.0f microseconds per step' % (m.tag, m.n, s1.states, tb, 1e6 * el / 600))
    print('largest difference from a %d-state model over the test workload: %.4f K; steady-state error vs MFIT network: %.1e K' % (s2.states, err, ss))


def cmd_run(a):
    m = StackModel(a.net, a.heatsink_J_per_K)
    phases = read_workload(a.workload)
    sim = m.transient(a.dt)
    reg = m.regions(a.regions)
    ends = np.cumsum([p[1] for p in phases]); cyc = float(ends[-1])
    dur = a.duration if a.duration > 0 else cyc
    W = [m.watts(*p[2:]) for p in phases]
    x = sim.steady_state(W[0]) if a.start == 'first_phase' else sim.zero()
    os.makedirs(a.out, exist_ok=True)
    hdr = ['t_s', 'phase', 'compute_W', 'sram_W', 'dram_W_total'] + ['%s.%s.%s' % (l, nm, k) for l, nm, _ in reg for k in ('avg', 'max')]
    rows = []
    t0 = time.time(); steps = int(round(dur / a.dt))
    for k in range(steps):
        i = min(int(np.searchsorted(ends, (k * a.dt) % cyc + 1e-12, side='right')), len(phases) - 1)   # the phase this step starts in
        ph = phases[i]
        x = sim.step(x, W[i])
        T = sim.temps(x)
        rows.append([round((k + 1) * a.dt, 6), ph[0], ph[2], ph[3], round(float(np.sum(ph[4]) if np.ndim(ph[4]) else ph[4] * m.N), 4)]
                    + [round(float(v), 3) for _, _, idx in reg for v in (T[idx].mean(), T[idx].max())])
    el = time.time() - t0
    with open(os.path.join(a.out, 'timeseries.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(rows)
    print('%s: %d steps of %g s in %.2f s (%.0f microseconds per step, %d states) -> %s/timeseries.csv' % (m.tag, steps, a.dt, el, 1e6 * el / steps, sim.states, a.out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('info'); p.add_argument('--net', required=True); p.add_argument('--heatsink_J_per_K', type=float, default=0.0)
    p = sub.add_parser('check'); p.add_argument('--net', required=True)
    p = sub.add_parser('tables'); p.add_argument('--net', required=True, help='folder with the step 2 net/*.npz files'); p.add_argument('--out', required=True)
    p.add_argument('--power', default='', help='power cases CSV (default: one case, 300 / 30 / 2 W)'); p.add_argument('--only', default='')
    p.add_argument('--tiles', type=int, default=0, help='also tabulate K x K tiles per die (e.g. 4)'); p.add_argument('--jobs', type=int, default=1)
    p = sub.add_parser('run'); p.add_argument('--net', required=True); p.add_argument('--workload', required=True); p.add_argument('--out', required=True)
    p.add_argument('--dt', type=float, default=0.05); p.add_argument('--duration', type=float, default=0.0, help='seconds (default: one pass through the workload file)')
    p.add_argument('--regions', default='hotcool'); p.add_argument('--start', default='first_phase', choices=['first_phase', 'ambient'])
    p.add_argument('--heatsink_J_per_K', type=float, default=0.0)
    a = ap.parse_args()
    {'info': cmd_info, 'check': cmd_check, 'tables': cmd_tables, 'run': cmd_run}[a.cmd](a)


if __name__ == '__main__':
    main()
