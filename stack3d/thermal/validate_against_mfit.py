#!/usr/bin/env python3
"""
Step 3 validation. Part B runs MFIT's own transient solver (needs SuperLU 7 on LD_LIBRARY_PATH; --skip_mfit leaves it out):
    python3 stack3d/thermal/validate_against_mfit.py --net ../3D-STARR-build/thermal/sweep/net --out ../3D-STARR-build/thermal/validation

A. Any floorplan without rerunning MFIT: predict the 'centre block', 'two blocks' and 'uniform' floorplans from the
   baseline design's network and compare with the MFIT runs of those floorplans from step 2.
B. Over time: drive MFIT's own transient solver with a changing workload and compare with the reduced model.
   MFIT integrates with backward Euler, so its answer depends on its time step; the exact solution of MFIT's own
   network (full eigen-decomposition, no reduction) is the referee.
C. Reduced model vs the exact solution of the full network for other stacks, and time per step.
"""
import argparse, json, os, sys, time
from ctypes import POINTER, c_double
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
MFIT_DIR = os.path.abspath(os.path.join(HERE, '..', '..', 'MFIT'))
sys.path.insert(0, HERE); sys.path.insert(0, MFIT_DIR)
from thermal_model import StackModel

IDLE, PREFILL, DECODE = (100.0, 10.0, 0.5), (400.0, 30.0, 1.0), (300.0, 30.0, 2.0)
SEQ = [IDLE, PREFILL, PREFILL, DECODE, DECODE, IDLE]      # one entry per 0.5 s
INTERVAL = 0.5


def exact_modes(m):
    """All modes of the full network: G phi = lam C phi, solved as a standard symmetric problem (C is diagonal)."""
    s = 1.0 / np.sqrt(m.C_eff)
    A = m.G.toarray(); A *= s[:, None]; A *= s[None, :]
    lam, Q = la.eigh(A, overwrite_a=True, check_finite=False); del A
    Q *= s[:, None]                                   # Phi = C^-1/2 Q, so Phi' C Phi = I
    return lam, Q.T @ m.B, Q[m.rows]


def exact_run(modes, W, dt, steps_per_w):
    lam, Bm, Lm = modes
    a = np.exp(-lam * dt); b = (1 - a) / lam
    x = np.zeros(len(lam)); out = [Lm @ x]
    for w in W:
        f = b * (Bm @ w)
        for _ in range(steps_per_w):
            x = a * x + f; out.append(Lm @ x)
    return np.array(out)


def rom_run(m, W, dt, steps_per_w):
    sim = m.transient(dt); x = sim.zero(); out = [sim.Lm @ x]
    t0 = time.perf_counter()
    for w in W:
        for _ in range(steps_per_w):
            x = sim.step(x, w); out.append(sim.Lm @ x)
    return np.array(out), (time.perf_counter() - t0) / (len(W) * steps_per_w), sim.states


def part_a(net, res):
    import sweep
    for N in (4, 8):
        base = StackModel(os.path.join(net, 'N%02d_kz10_h10000.npz' % N)); g = base.grid; die = base.params['die']
        for fp in ('center', 'twocore', 'uniform'):
            tgt = np.load(os.path.join(net, 'N%02d_kz10_h10000_fp%s.npz' % (N, fp)))
            p = dict(base.params); p['floorplan'] = fp
            _, _, power, _ = sweep.build_inputs(p)
            pm = np.zeros((g, g)); cell = die / g
            for b in power['logic']['stack']['layout_blocks'].values():
                for i in range(g):
                    for j in range(g):
                        ox = max(0.0, min((i + 1) * cell, b['start_point_x'] + b['length_x']) - max(i * cell, b['start_point_x']))
                        oy = max(0.0, min((j + 1) * cell, b['start_point_y'] + b['length_y']) - max(j * cell, b['start_point_y']))
                        pm[i, j] += b['max_power'] * ox * oy / (b['length_x'] * b['length_y'])
            T = base.steady_floorplan(pm, dram=2.0) - base.ambient_C
            rows = base.rows
            d_mfit = float(np.abs(T - tgt['T_rise_mfit_all'][rows]).max())
            d_direct = float(np.abs(T - (tgt['R_per_watt'] @ tgt['source_watts'])[rows]).max())
            res['floorplan'].append({'N': N, 'floorplan': fp, 'hottest_C': float(T.max() + base.ambient_C),
                                     'max_diff_vs_mfit_solver_K': d_mfit, 'max_diff_vs_that_designs_network_K': d_direct})
            print('A  N=%d %-8s predicted from the baseline network: max diff vs MFIT run %.2e K (vs its network %.1e K), hottest %.1f C'
                  % (N, fp, d_mfit, d_direct, T.max() + base.ambient_C))


def part_b(net, out, res, tag='N04_kz10_h10000', dts=(0.02, 0.005, 0.00125)):
    import common, package_class, sweep
    from power_class import Power_grid
    m = StackModel(os.path.join(net, tag + '.npz'))
    W = [m.watts(*s) for s in SEQ]
    modes = exact_modes(m)
    Cd = sp.diags(m.C_eff)
    for dt in dts:
        spw = int(round(INTERVAL / dt)); steps = spw * len(W); dur = INTERVAL * len(W)
        # --- MFIT's own transient solver on the same input files as step 2
        files = sweep.write_inputs(m.params, os.path.join(out, 'mfit_inputs', tag))
        args = sweep.mfit_args(files, os.path.join(out, 'mfit_inputs', tag))
        args.simulation_type, args.time_step, args.power_interval, args.total_duration = 'transient', dt, INTERVAL, dur
        geom = common.load_dict_yaml(files['geometry.yml']); utils = common.Utils(geom['common'])
        grid = Power_grid(common.load_dict_yaml(files['power_config.yml']), args); grid.create_power_seq_grid(utils=utils)
        pkg = package_class.Chiplet_package(common.load_dict_yaml(files['material_prop.yml']), geom, grid, args, utils)
        pkg.create_layers(); pkg.connect_nodes()
        n = pkg.package_total_nodes()
        A = np.ascontiguousarray(pkg.cont_A, dtype=np.double); Bc = np.ascontiguousarray(pkg.cont_B, dtype=np.double)
        P = np.ascontiguousarray(np.array([m.B @ w for w in W]))
        T = np.zeros((steps + 1, n))
        cA = (POINTER(c_double) * n)(); cT = (POINTER(c_double) * (steps + 1))(); cP = (POINTER(c_double) * len(W))()
        for i in range(n): cA[i] = A[i].ctypes.data_as(POINTER(c_double))
        for i in range(steps + 1): cT[i] = T[i].ctypes.data_as(POINTER(c_double))
        for i in range(len(W)): cP[i] = P[i].ctypes.data_as(POINTER(c_double))
        t0 = time.time(); package_class.chiplet_ode_c(cT, cP, cA, Bc, n, dur, dt, INTERVAL); t_mfit = time.time() - t0
        T_mfit = T[:, m.rows]
        del pkg, A
        # --- the same backward-Euler scheme on the saved network (checks G and C)
        lu = splu((Cd / dt + m.G).tocsc()); x = np.zeros(m.n); T_be = [x[m.rows]]
        for w in W:
            p = m.B @ w
            for _ in range(spw):
                x = lu.solve(m.C_eff / dt * x + p); T_be.append(x[m.rows])
        T_be = np.array(T_be)
        # --- exact solution of the full network, and the reduced model
        T_ex = exact_run(modes, W, dt, spw)
        T_rom, sec, states = rom_run(m, W, dt, spw)
        r = {'tag': tag, 'dt': dt, 'steps': steps, 'nodes': m.n, 'rom_states': states,
             'mfit_vs_same_scheme_on_saved_network_K': float(np.abs(T_mfit - T_be).max()),
             'mfit_vs_exact_K': float(np.abs(T_mfit - T_ex).max()), 'reduced_vs_exact_K': float(np.abs(T_rom - T_ex).max()),
             'mfit_seconds': t_mfit, 'reduced_seconds': sec * steps, 'peak_rise_K': float(T_ex.max())}
        res['transient'].append(r)
        print('B  dt %-8g MFIT solver %.1f s | MFIT vs same scheme on saved network %.1e K | MFIT vs exact %.3f K | reduced (%d states) vs exact %.4f K, %.4f s'
              % (dt, t_mfit, r['mfit_vs_same_scheme_on_saved_network_K'], r['mfit_vs_exact_K'], states, r['reduced_vs_exact_K'], r['reduced_seconds']))
        idx = {nm: i for i, (l, nm_, ix) in enumerate(m.regions('hotcool')) for nm in [l + '.' + nm_]}
        reg = m.regions('hotcool')
        pick = [k for k, (l, nm_, _) in enumerate(reg) if l in ('dram_1', 'dram_%d' % m.N)]
        np.savez_compressed(os.path.join(out, 'transient_%s_dt%g.npz' % (tag, dt)), t=np.arange(steps + 1) * dt,
                            labels=np.array(['%s.%s' % (reg[k][0], reg[k][1]) for k in pick]),
                            mfit=np.array([T_mfit[:, reg[k][2]].mean(axis=1) for k in pick]) + m.ambient_C,
                            exact=np.array([T_ex[:, reg[k][2]].mean(axis=1) for k in pick]) + m.ambient_C,
                            reduced=np.array([T_rom[:, reg[k][2]].mean(axis=1) for k in pick]) + m.ambient_C,
                            err_mfit=np.abs(T_mfit - T_ex).max(axis=1), err_reduced=np.abs(T_rom - T_ex).max(axis=1))


def part_c(net, res, tags):
    for tag in tags:
        f = os.path.join(net, tag + '.npz')
        if not os.path.exists(f): continue
        m = StackModel(f); W = [m.watts(*s) for s in SEQ]; dt = 0.005; spw = int(round(INTERVAL / dt))
        t0 = time.time(); m.reduce(); t_build = time.time() - t0
        T_rom, sec, states = rom_run(m, W, dt, spw)
        if m.n <= 11000:
            T_ref = exact_run(exact_modes(m), W, dt, spw); ref = 'exact full network'
        else:   # too large for a dense eigen-decomposition here: compare with a reduced model three times the size
            big = StackModel(f); big.reduce(shifts=(0, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000), moments=3)
            T_ref, _, st2 = rom_run(big, W, dt, spw); ref = 'reduced model with %d states' % st2
        ss = float(np.abs((m._rom['Lm'] @ ((m._rom['Bm'] @ m.nominal) / m._rom['lam'])) - m.R @ m.nominal).max())
        r = {'tag': tag, 'nodes': m.n, 'rom_states': states, 'build_seconds': t_build, 'microseconds_per_step': 1e6 * sec,
             'max_error_K': float(np.abs(T_rom - T_ref).max()), 'reference': ref, 'steady_state_error_K': ss}
        res['reduced'].append(r)
        print('C  %-26s %5d nodes -> %3d states (%.2f s to build), %.0f us/step, max error %.4f K vs %s, steady-state error %.1e K'
              % (tag, m.n, states, t_build, 1e6 * sec, r['max_error_K'], ref, ss))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', required=True); ap.add_argument('--out', required=True); ap.add_argument('--skip_mfit', action='store_true')
    a = ap.parse_args()
    a.net, a.out = os.path.abspath(a.net), os.path.abspath(a.out)
    os.makedirs(a.out, exist_ok=True)
    os.chdir(MFIT_DIR)                   # MFIT loads its solver relative to the cwd
    res = {'floorplan': [], 'transient': [], 'reduced': []}
    part_a(a.net, res)
    if not a.skip_mfit: part_b(a.net, a.out, res)
    part_c(a.net, res, ['N01_kz10_h10000', 'N04_kz10_h10000', 'N04_kz1p5_h2500', 'N04_kz100_h80000', 'N08_kz10_h10000', 'N08_kz10_h10000_logictop',
                        'N08_kz10_h10000_fptwocore', 'N12_kz10_h10000', 'N16_kz10_h10000'])
    json.dump(res, open(os.path.join(a.out, 'validation.json'), 'w'), indent=1)
    print('wrote', os.path.join(a.out, 'validation.json'))
