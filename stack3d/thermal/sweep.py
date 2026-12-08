#!/usr/bin/env python3
"""
Step 2 of the workflow: MFIT sweep over DRAM-on-logic stack designs.

Uses the vendored MFIT/ of this repo (its own classes and its SuperLU solver). From the repo root:
    export LD_LIBRARY_PATH=<SuperLU 7>/lib64:$LD_LIBRARY_PATH      # MFIT's solver links against libsuperlu.so.7
    python3 stack3d/thermal/sweep.py --out ../3D-STARR-build/thermal/sweep --jobs 8
    sbatch stack3d/scripts/thermal_sweep.sbatch                     # the whole sweep on FASRC (9 min on 8 cores)

What one design point does
  1. writes ordinary MFIT input files (geometry / material / power YAML + power CSV) to out/configs/<tag>/
  2. lets MFIT build its thermal network from those files (MFIT's own code, unchanged)
  3. runs MFIT's own SuperLU steady-state solver 4 times:
        all sources on (nominal), compute only, SRAM only, DRAM only
  4. checks superposition (the three single-source runs must add up to the all-on run)
  5. takes MFIT's conductance matrix G and solves G*T = P directly for one extra set of sources
     (each DRAM die alone), and checks that this direct solve agrees with MFIT's solver
  6. saves everything step 3 needs: out/net/<tag>.npz (G, heat capacities, node layout, per-watt responses)

Power level is NOT a sweep axis: temperature rise is linear in power, so step 3 scales the per-watt
responses to any wattage. Only things that change the network itself (geometry, materials, cooling)
need a new MFIT run.
"""
import argparse, csv, glob, json, os, re, sys, time
from collections import OrderedDict
from ctypes import POINTER, c_double
import numpy as np
import yaml

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

# --------------------------------------------------------------------------------------
# Design space
# --------------------------------------------------------------------------------------
BASE = dict(N=4, kz=10.0, htc=10000, t_dram=0.05, t_bond=0.02, t_logic=0.10, k_tim=10.0,
            die=20.0, grid=20, order='logic_bottom', floorplan='strip')   # grid = nodes per die edge (20 -> 1 mm squares)
PKG = 40.0            # package edge, mm
AMBIENT_K = 308.0     # 35 C
P_COMPUTE, P_SRAM, P_DRAM_DIE = 300.0, 30.0, 2.0   # nominal watts (placeholders; rescaled freely in step 3)

MAIN_N = [1, 2, 4, 6, 8, 12, 16]                             # DRAM dies in the stack
MAIN_KZ = [1.5, 3.0, 5.0, 10.0, 20.0, 31.0, 50.0, 100.0]     # bond-layer vertical conductivity, W/m-K
MAIN_HTC = [2500, 5000, 10000, 20000, 40000, 80000]          # heatsink on the lid, W/m^2-K (air ... liquid)

# Floorplans of the logic die, as fractions of the die edge: (name, x0, y0, w, h, class). Blocks must tile the die.
FLOORPLANS = {
    'strip':   [('compute', 0, 0, 1, .7, 'compute'), ('sram', 0, .7, 1, .3, 'sram')],
    'center':  [('compute', .2, .2, .6, .6, 'compute'),
                ('sram_s', 0, 0, 1, .2, 'sram'), ('sram_n', 0, .8, 1, .2, 'sram'),
                ('sram_w', 0, .2, .2, .6, 'sram'), ('sram_e', .8, .2, .2, .6, 'sram')],
    'twocore': [('compute_a', .1, .2, .3, .6, 'compute'), ('compute_b', .6, .2, .3, .6, 'compute'),
                ('sram_s', 0, 0, 1, .2, 'sram'), ('sram_n', 0, .8, 1, .2, 'sram'),
                ('sram_w', 0, .2, .1, .6, 'sram'), ('sram_m', .4, .2, .2, .6, 'sram'), ('sram_e', .9, .2, .1, .6, 'sram')],
    'uniform': [('compute', 0, 0, 1, 1, 'compute')],
}

MATERIALS = {   # density kg/m^3, specific_heat J/kg-K, thermal_conductivity W/m-K (MFIT's values, plus dram_die and bond)
    'substrate': {'density': 1250, 'specific_heat': 1300, 'thermal_conductivity': {'kx': 20.68, 'ky': 20.68, 'kz': 0.3783}},
    'c4':        {'density': 1250, 'specific_heat': 1300, 'thermal_conductivity': {'kx': 0.6431, 'ky': 0.6431, 'kz': 2.348}},
    'chiplet':   {'density': 2330, 'specific_heat': 710, 'thermal_conductivity': 150},
    'dram_die':  {'density': 2330, 'specific_heat': 710, 'thermal_conductivity': 150},
    'bond':      {'density': 2056, 'specific_heat': 52, 'thermal_conductivity': {'kx': 1.0, 'ky': 1.0, 'kz': 10.0}},
    'tim':       {'density': 2500, 'specific_heat': 1000, 'thermal_conductivity': 10},
    'lid':       {'density': 8960, 'specific_heat': 385, 'thermal_conductivity': 398},
}


def fmt(v):
    return ('%g' % v).replace('.', 'p')


def tag_of(p):
    t = 'N%02d_kz%s_h%d' % (p['N'], fmt(p['kz']), p['htc'])
    if p['t_dram'] != BASE['t_dram']:   t += '_td%d' % round(p['t_dram'] * 1000)
    if p['t_bond'] != BASE['t_bond']:   t += '_tb%d' % round(p['t_bond'] * 1000)
    if p['t_logic'] != BASE['t_logic']: t += '_tl%d' % round(p['t_logic'] * 1000)
    if p['k_tim'] != BASE['k_tim']:     t += '_tim%s' % fmt(p['k_tim'])
    if p['die'] != BASE['die']:         t += '_die%s' % fmt(p['die'])
    if p['grid'] != BASE['grid']:       t += '_g%d' % p['grid']
    if p['order'] != BASE['order']:     t += '_logictop'
    if p['floorplan'] != BASE['floorplan']: t += '_fp' + p['floorplan']
    return t


def design_points():
    pts = OrderedDict()

    def add(group, **kw):
        p = dict(BASE); p.update(kw); t = tag_of(p)
        if t not in pts:
            p['group'] = group; p['tag'] = t; pts[t] = p

    # 1. main grid: height x bond conductivity x cooling
    for N in MAIN_N:
        for kz in MAIN_KZ:
            for h in MAIN_HTC:
                add('main', N=N, kz=kz, htc=h)
    # 2. one-at-a-time sensitivities around the 4-high and 8-high baselines
    for N in (4, 8):
        for v in (0.03, 0.075, 0.10): add('oat_dram_thickness', N=N, t_dram=v)
        for v in (0.005, 0.04):       add('oat_bond_thickness', N=N, t_bond=v)
        for v in (0.05, 0.30):        add('oat_logic_thickness', N=N, t_logic=v)
        for v in (3.0, 40.0):         add('oat_tim', N=N, k_tim=v)
        for v in (15.0, 25.0):        add('oat_die_size', N=N, die=v)
        for v in ('center', 'twocore', 'uniform'): add('floorplan', N=N, floorplan=v)
    # 3. mesh check (same stack on a coarser and a finer grid; block edges stay on node edges)
    add('mesh_check', N=4, grid=10)
    add('mesh_check', N=4, grid=30)
    add('mesh_check', N=8, grid=10)
    add('mesh_check', N=16, grid=10)
    # 4. alternative stack order: logic die next to the heatsink, DRAM underneath
    for N in (4, 8, 16):
        for kz in MAIN_KZ:
            add('logic_on_top', N=N, kz=kz, order='logic_top')
    return pts


# --------------------------------------------------------------------------------------
# MFIT input files for one design point
# --------------------------------------------------------------------------------------
def build_inputs(p):
    die, g = p['die'], p['grid']
    x0 = round((PKG - die) / 2, 6)
    gs = max(g // 2, 3)
    layers, z = OrderedDict(), 0.0
    last = None

    def add(name, t, mat, nx, under, src):
        nonlocal z, last
        layers[name] = {'thickness': t,
                        'nodes': {'uniform': True, 'under_chiplet': under, 'x_nodes': nx, 'y_nodes': nx},
                        'start_point': {'x': x0 if under else 0.0, 'y': x0 if under else 0.0, 'z': z},
                        'power_src': src, 'material': mat}
        last = (z, t)
        z = round(z + t, 6)

    add('substrate', 0.5, 'substrate', 8, False, False)
    add('c4', 0.08, 'c4', gs, True, False)
    N = p['N']
    if p['order'] == 'logic_bottom':
        add('logic', p['t_logic'], 'chiplet', g, True, True)
        for i in range(1, N + 1):
            add('bond_%d' % i, p['t_bond'], 'bond', g, True, False)
            add('dram_%d' % i, p['t_dram'], 'dram_die', g, True, True)
    else:   # dram_1 is always the die closest to the logic die
        for i in range(N, 0, -1):
            add('dram_%d' % i, p['t_dram'], 'dram_die', g, True, True)
            add('bond_%d' % i, p['t_bond'], 'bond', g, True, False)
        add('logic', p['t_logic'], 'chiplet', g, True, True)
    add('tim', 0.05, 'tim', gs, True, False)
    add('lid1', 1.0, 'lid', 8, False, False)
    add('lid2', 1.0, 'lid', 8, False, False)
    geom = {'common': {'x_length': PKG, 'y_length': PKG, 'z_length': last[0] + last[1],   # must equal top layer z + thickness exactly
                       'chiplet_x': die, 'chiplet_y': die, 'chiplet_spacing': 0.0, 'n_chiplet_x': 1, 'n_chiplet_y': 1,
                       'bc_top_htc': p['htc'], 'bc_bottom_htc': 25, 'ambient_temp': AMBIENT_K},
            'layers': dict(layers)}

    mat = json.loads(json.dumps(MATERIALS))
    mat['bond']['thermal_conductivity']['kz'] = p['kz']
    mat['tim']['thermal_conductivity'] = p['k_tim']

    fp = FLOORPLANS[p['floorplan']]
    area = {'compute': 0.0, 'sram': 0.0}
    for _, _, _, w, h, c in fp: area[c] += w * h
    watts = {'compute': P_COMPUTE if area['sram'] > 0 else P_COMPUTE + P_SRAM, 'sram': P_SRAM}
    blocks = OrderedDict()
    for name, bx, by, w, h, c in fp:
        blocks[name] = {'start_point_x': round(bx * die, 6), 'start_point_y': round(by * die, 6),
                        'length_x': round(w * die, 6), 'length_y': round(h * die, 6),
                        'max_power': watts[c] * w * h / area[c]}
    power = OrderedDict()
    power['logic'] = {'stack': {'start_chiplet_x': x0, 'start_chiplet_y': x0, 'layout_blocks': dict(blocks)}}
    for i in range(1, N + 1):
        power['dram_%d' % i] = {'stack': {'start_chiplet_x': x0, 'start_chiplet_y': x0, 'layout_blocks': {
            'array': {'start_point_x': 0.0, 'start_point_y': 0.0, 'length_x': die, 'length_y': die, 'max_power': P_DRAM_DIE}}}}
    seq = ['logic_stack_%s' % b for b in blocks] + ['dram_%d_stack_array' % i for i in range(1, N + 1)]
    return geom, mat, dict(power), seq


def write_inputs(p, cfg_dir):
    geom, mat, power, seq = build_inputs(p)
    os.makedirs(cfg_dir, exist_ok=True)
    f = {k: os.path.join(cfg_dir, k) for k in ('geometry.yml', 'material_prop.yml', 'power_config.yml', 'power_seq.csv')}
    yaml.safe_dump(geom, open(f['geometry.yml'], 'w'), sort_keys=False)
    yaml.safe_dump(mat, open(f['material_prop.yml'], 'w'), sort_keys=False)
    yaml.safe_dump(power, open(f['power_config.yml'], 'w'), sort_keys=False)
    with open(f['power_seq.csv'], 'w') as fh:
        for s in seq: fh.write(s + ',' + ','.join(['100'] * 10) + '\n')
    with open(os.path.join(cfg_dir, 'rerun_with_stock_mfit.sh'), 'w') as fh:
        fh.write('# run from inside the MFIT folder (3D-STARR/MFIT); reproduces the all-sources-on run of this design point\n'
                 'D=%s; mkdir -p $D/stock/output $D/stock/heatmaps $D/stock/floorplan\n'
                 'MPLBACKEND=Agg python thermal_RC.py --material_prop_file $D/material_prop.yml --geometry_file $D/geometry.yml '
                 '--power_config_file $D/power_config.yml --power_seq_file $D/power_seq.csv --output_dir $D/stock/ '
                 '--simulation_type steady --is_homogeneous true --total_duration 100000 --power_interval 10000 '
                 '--time_step 100000 --time_heatmap 100000 --generate_DSS false --generate_heatmap true --use_tuned_C false\n' % cfg_dir)
    return f


# --------------------------------------------------------------------------------------
# One design point
# --------------------------------------------------------------------------------------
STEADY_DT = 1.0e5     # MFIT "steady" = one implicit step this long (1e5 s and 1e6 s give the same answer)


def mfit_args(files, out_dir):
    return argparse.Namespace(power_config_file=files['power_config.yml'], power_seq_file=files['power_seq.csv'],
                              material_prop_file=files['material_prop.yml'], geometry_file=files['geometry.yml'],
                              output_dir=out_dir, simulation_type='steady', generate_DSS=False, is_homogeneous=True,
                              time_step=STEADY_DT, power_interval=STEADY_DT, total_duration=STEADY_DT,
                              use_tuned_C=False, generate_heatmap=False, time_heatmap=STEADY_DT)


class MfitSolver:
    """Calls MFIT's compiled SuperLU routine exactly as package_class.run_simulation_c_superlu does in steady mode."""
    def __init__(self, pkg, package_class):
        self.n = pkg.package_total_nodes()
        self.A = np.ascontiguousarray(pkg.cont_A, dtype=np.double)
        self.B = np.ascontiguousarray(pkg.cont_B, dtype=np.double)
        self.cA = (POINTER(c_double) * self.n)()
        for i in range(self.n):
            self.cA[i] = self.A[i].ctypes.data_as(POINTER(c_double))
        self.fn = package_class.chiplet_ode_c

    def steady_rise(self, pvec):
        T = np.zeros((2, self.n)); P = np.ascontiguousarray(pvec, dtype=np.double).reshape(1, self.n)
        cT = (POINTER(c_double) * 2)(); cP = (POINTER(c_double) * 1)()
        cT[0] = T[0].ctypes.data_as(POINTER(c_double)); cT[1] = T[1].ctypes.data_as(POINTER(c_double))
        cP[0] = P[0].ctypes.data_as(POINTER(c_double))
        self.fn(cT, cP, self.cA, self.B, self.n, STEADY_DT, STEADY_DT, STEADY_DT)
        return T[1].copy()        # kelvin above ambient


def run_point(p, out):
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    import common, package_class
    from power_class import Power_grid
    t0 = time.time()
    tag = p['tag']
    files = write_inputs(p, os.path.join(out, 'configs', tag))
    args = mfit_args(files, os.path.join(out, 'configs', tag))
    geom = common.load_dict_yaml(files['geometry.yml'])
    utils = common.Utils(geom['common'])
    grid = Power_grid(common.load_dict_yaml(files['power_config.yml']), args)
    grid.create_power_seq_grid(utils=utils)
    pkg = package_class.Chiplet_package(common.load_dict_yaml(files['material_prop.yml']), geom, grid, args, utils)
    pkg.create_layers(); pkg.connect_nodes(); pkg.set_initial_conditions()
    n = pkg.package_total_nodes()
    P_nom = pkg.power[:, 0].copy()                      # MFIT's own node powers, all sources on
    t_build = time.time() - t0

    # node layout
    names, start, cnt, nx = [], [], [], []
    xc, yc = np.zeros(n), np.zeros(n)
    i = 0
    for L in pkg.layers:
        m = L.layer_total_nodes()
        names.append(L.layer_name); start.append(i); cnt.append(m); nx.append(L.total_x_nodes)
        xc[i:i + m] = L.x_cordinates + L.x_lengths / 2; yc[i:i + m] = L.y_cordinates + L.y_lengths / 2
        i += m
    idx = {nm: slice(s, s + c) for nm, s, c in zip(names, start, cnt)}

    # split MFIT's node powers into source groups: compute, sram (logic die), each DRAM die
    die = p['die']; x0 = (PKG - die) / 2
    lg = idx['logic']
    hot = np.zeros(cnt[names.index('logic')], bool)     # stack-grid nodes that sit over a compute block
    for _, bx, by, w, h, c in FLOORPLANS[p['floorplan']]:
        inside = ((xc[lg] > x0 + bx * die) & (xc[lg] < x0 + (bx + w) * die) &
                  (yc[lg] > x0 + by * die) & (yc[lg] < x0 + (by + h) * die))
        if c == 'compute': hot |= inside
    L = pkg.layers[names.index('logic')]
    blk = common.load_dict_yaml(files['power_config.yml'])['logic']['stack']['layout_blocks']
    src = OrderedDict(compute=np.zeros(n), sram=np.zeros(n))
    for name, _, _, _, _, c in FLOORPLANS[p['floorplan']]:      # same area-overlap rule MFIT uses to map blocks to nodes
        b = blk[name]
        ox = np.clip(np.minimum(L.x_cordinates + L.x_lengths, x0 + b['start_point_x'] + b['length_x']) - np.maximum(L.x_cordinates, x0 + b['start_point_x']), 0, None)
        oy = np.clip(np.minimum(L.y_cordinates + L.y_lengths, x0 + b['start_point_y'] + b['length_y']) - np.maximum(L.y_cordinates, x0 + b['start_point_y']), 0, None)
        src[c][lg] += b['max_power'] * ox * oy / (b['length_x'] * b['length_y'])
    for k in range(1, p['N'] + 1):
        v = np.zeros(n); v[idx['dram_%d' % k]] = P_nom[idx['dram_%d' % k]]; src['dram_%d' % k] = v
    assert np.allclose(sum(src.values()), P_nom, rtol=0, atol=1e-9), 'source split does not add up to MFIT node powers'
    watts = OrderedDict((k, float(v.sum())) for k, v in src.items())
    dram_all = sum(src['dram_%d' % k] for k in range(1, p['N'] + 1))

    # MFIT's solver: all on, then one source group at a time
    t1 = time.time()
    G = sp.csc_matrix(pkg.conductance_all); pkg.conductance_all = None     # keep MFIT's conductance matrix in sparse form
    solver = MfitSolver(pkg, package_class); pkg.cont_A = None
    T_all = solver.steady_rise(P_nom)
    T_c = solver.steady_rise(src['compute'])
    T_s = solver.steady_rise(src['sram']) if watts['sram'] > 0 else np.zeros(n)
    T_d = solver.steady_rise(dram_all)
    t_mfit = time.time() - t1
    chk_superpos = float(np.abs(T_all - (T_c + T_s + T_d)).max())

    # direct solve on MFIT's conductance matrix, one column per source, 1 W each
    lu = splu(G)
    keys = [k for k in src if watts[k] > 0]
    R = np.column_stack([lu.solve(src[k] / watts[k]) for k in keys])        # K per W, all nodes
    T_dir = R @ np.array([watts[k] for k in keys])
    chk_direct = float(np.abs(T_all - T_dir).max())
    g_amb = np.asarray(G.sum(axis=1)).ravel()                               # conductance of each node to ambient
    chk_energy = float(abs(g_amb @ T_dir - P_nom.sum()))                    # heat out must equal heat in

    os.makedirs(os.path.join(out, 'net'), exist_ok=True)
    Gr = G.tocsr()
    np.savez_compressed(os.path.join(out, 'net', tag + '.npz'),
                        G_data=Gr.data, G_indices=Gr.indices, G_indptr=Gr.indptr, n=n,
                        C=1.0 / pkg.capacitance_all,                        # J/K per node (MFIT stores the inverse)
                        layer_names=np.array(names), layer_start=np.array(start), layer_count=np.array(cnt), layer_nx=np.array(nx),
                        x_center=xc, y_center=yc, hot_mask=hot, ambient_K=AMBIENT_K,
                        P_nominal=P_nom, source_names=np.array(keys), source_watts=np.array([watts[k] for k in keys]),
                        R_per_watt=R, T_rise_mfit_all=T_all, T_rise_mfit_compute=T_c, T_rise_mfit_sram=T_s, T_rise_mfit_dram=T_d,
                        params=json.dumps({k: p[k] for k in p}))

    # summaries
    amb_c = AMBIENT_K - 273.15
    rows = []
    stack_layers = ['logic'] + ['dram_%d' % k for k in range(1, p['N'] + 1)]
    cases = [('all_on_C', T_all + amb_c, 1.0), ('compute_K_per_W', T_c, watts['compute']),
             ('dram_K_per_W', T_d, float(dram_all.sum()))]
    if watts['sram'] > 0: cases.insert(2, ('sram_K_per_W', T_s, watts['sram']))
    for case, T, w in cases:
        for nm in stack_layers:
            t = T[idx[nm]] / w
            r = {'tag': tag, 'case': case, 'layer': nm, 'min': t.min(), 'avg': t.mean(), 'max': t.max(),
                 'avg_over_compute': t[hot].mean(), 'avg_over_sram': t[~hot].mean() if (~hot).any() else float('nan')}
            if case == 'all_on_C':
                r['frac_ge_85C'] = float((t >= 85).mean()); r['frac_ge_95C'] = float((t >= 95).mean())
            rows.append(r)
    A = {r['layer']: r for r in rows if r['case'] == 'all_on_C'}
    d1, dN = A['dram_1'], A['dram_%d' % p['N']]
    summary = OrderedDict(tag=tag, group=p['group'])
    for k in ('N', 'kz', 'htc', 't_dram', 't_bond', 't_logic', 'k_tim', 'die', 'grid', 'order', 'floorplan'): summary[k] = p[k]
    summary.update(nodes=n, watts_total=round(float(P_nom.sum()), 6),
                   logic_avg_C=A['logic']['avg'], logic_max_C=A['logic']['max'],
                   dram1_avg_C=d1['avg'], dram1_max_C=d1['max'], dramN_avg_C=dN['avg'], dramN_max_C=dN['max'],
                   dram_hottest_C=max(A[l]['max'] for l in stack_layers[1:]), dram_coolest_C=min(A[l]['min'] for l in stack_layers[1:]),
                   vertical_gradient_C=d1['avg'] - dN['avg'], dram1_lateral_spread_C=d1['max'] - d1['min'],
                   dram1_frac_ge_85C=d1['frac_ge_85C'], dramN_frac_ge_85C=dN['frac_ge_85C'],
                   check_superposition_K=chk_superpos, check_direct_vs_mfit_K=chk_direct, check_energy_W=chk_energy,
                   sec_build=round(t_build, 2), sec_mfit_4_solves=round(t_mfit, 2), sec_total=round(time.time() - t0, 2))
    os.makedirs(os.path.join(out, 'rows'), exist_ok=True)
    json.dump({'summary': summary, 'layers': rows}, open(os.path.join(out, 'rows', tag + '.json'), 'w'))
    return summary


def worker(a):
    p, out = a
    try:
        s = run_point(p, out)
        return (p['tag'], True, 'grad %.2f C, checks %.1e / %.1e K, %.1f s' % (
            s['vertical_gradient_C'], s['check_superposition_K'], s['check_direct_vs_mfit_K'], s['sec_total']))
    except Exception as e:      # keep the sweep going; the failure is reported at the end
        import traceback
        return (p['tag'], False, traceback.format_exc())


def collect(out, pts):
    summ, lay = [], []
    for t in pts:
        f = os.path.join(out, 'rows', t + '.json')
        if os.path.exists(f):
            d = json.load(open(f)); summ.append(d['summary']); lay += d['layers']
    if not summ: return 0
    with open(os.path.join(out, 'index.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0].keys())); w.writeheader()
        for s in summ: w.writerow({k: (round(v, 6) if isinstance(v, float) and abs(v) > 1e-3 else v) for k, v in s.items()})
    cols = ['tag', 'case', 'layer', 'min', 'avg', 'max', 'avg_over_compute', 'avg_over_sram', 'frac_ge_85C', 'frac_ge_95C']
    with open(os.path.join(out, 'layer_temps.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in lay: w.writerow({k: ('%.6g' % r[k] if isinstance(r.get(k), float) else r.get(k, '')) for k in cols})
    return len(summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(REPO, '..', '3D-STARR-build', 'thermal', 'sweep'))
    ap.add_argument('--mfit-dir', default=os.path.join(REPO, 'MFIT'), help='MFIT checkout (default: the vendored copy)')
    ap.add_argument('--jobs', type=int, default=1, help='parallel processes on this machine')
    ap.add_argument('--only', default='', help='regex on tag or group, e.g. "^N04_" or "main"')
    ap.add_argument('--list', action='store_true', help='print the design points and exit')
    ap.add_argument('--redo', action='store_true', help='rerun points that already have results')
    ap.add_argument('--task_id', type=int, default=0); ap.add_argument('--num_tasks', type=int, default=1)   # SLURM array split
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    if not a.list:
        if not os.path.exists(os.path.join(a.mfit_dir, 'thermal_RC.py')):
            sys.exit('MFIT not found in %s (thermal_RC.py missing)' % a.mfit_dir)
        os.chdir(a.mfit_dir)                 # MFIT loads its solver as c_files/solve_chiplet_ode_slu.so, relative to the cwd
        sys.path.insert(0, os.path.abspath(a.mfit_dir))
    pts = design_points()
    sel = [p for p in pts.values() if not a.only or re.search(a.only, p['tag']) or re.search(a.only, p['group'])]
    if a.list:
        for p in sel: print('%-34s %s' % (p['tag'], p['group']))
        print(len(sel), 'design points'); return
    sel = sel[a.task_id::a.num_tasks]
    todo = [p for p in sel if a.redo or not os.path.exists(os.path.join(a.out, 'rows', p['tag'] + '.json'))]
    todo.sort(key=lambda p: -(2 * p['N'] + 1) * p['grid'] ** 2)       # biggest first
    print('%d design points selected, %d to run, %d already done' % (len(sel), len(todo), len(sel) - len(todo)), flush=True)
    t0 = time.time(); bad = []
    if todo:
        if a.jobs > 1:
            import multiprocessing as mp
            with mp.get_context('spawn').Pool(a.jobs, maxtasksperchild=4) as pool:
                it = pool.imap_unordered(worker, [(p, a.out) for p in todo])
                for k, (tag, ok, msg) in enumerate(it, 1):
                    print('[%3d/%d] %-34s %s' % (k, len(todo), tag, msg if ok else 'FAILED'), flush=True)
                    if not ok: bad.append((tag, msg))
        else:
            for k, p in enumerate(todo, 1):
                tag, ok, msg = worker((p, a.out))
                print('[%3d/%d] %-34s %s' % (k, len(todo), tag, msg if ok else 'FAILED'), flush=True)
                if not ok: bad.append((tag, msg))
    nrow = collect(a.out, pts)
    print('\n%d design points in %s/index.csv   (%.0f s this run)' % (nrow, a.out, time.time() - t0))
    for tag, msg in bad: print('\nFAILED', tag, '\n', msg)
    if bad: sys.exit(1)


if __name__ == '__main__':
    main()
