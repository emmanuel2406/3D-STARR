#!/usr/bin/env python3
"""Step 2 figures from the sweep output folder:  python3 stack3d/thermal/figures_sweep.py <sweep out dir> <fig dir> [supplement.json]
Needs index.csv, layer_temps.csv and net/*.npz (net files only for the power-budget panel).
The optional supplement holds values for design points that are missing from <out_dir> (see n16_from_cannon.json)."""
import csv, json, os, sys, collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

out, figdir = sys.argv[1], sys.argv[2]
os.makedirs(figdir, exist_ok=True)
idx = list(csv.DictReader(open(os.path.join(out, 'index.csv'))))
lay = collections.defaultdict(dict)
for r in csv.DictReader(open(os.path.join(out, 'layer_temps.csv'))):
    lay[(r['tag'], r['case'])][r['layer']] = r
SUP = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
have = {r['tag'] for r in idx}
for kz, h, g in SUP.get('grad', []):
    t = 'N%02d_kz%s_h%d' % (SUP['N'], ('%g' % kz).replace('.', 'p'), h)
    if t not in have: idx.append({'tag': t, 'group': 'main', 'N': str(SUP['N']), 'kz': str(kz), 'htc': str(h), 'vertical_gradient_C': str(g)})
for t, p in SUP.get('profiles', {}).items():
    if (t, 'all_on_C') not in lay:
        lay[(t, 'all_on_C')] = {'dram_%d' % (k + 1): {'avg': str(v)} for k, v in enumerate(p)}
        if t not in {r['tag'] for r in idx}: idx.append({'tag': t, 'group': 'supplement', 'N': str(len(p))})
I = {r['tag']: r for r in idx}
F = lambda r, k: float(r[k])
main = [r for r in idx if r['group'] == 'main']
NS = sorted({int(r['N']) for r in main}); KZ = sorted({F(r, 'kz') for r in main}); HT = sorted({int(r['htc']) for r in main})
M = {(int(r['N']), F(r, 'kz'), int(r['htc'])): r for r in main}

INK, SOFT, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
SEQ = LinearSegmentedColormap.from_list('seq', ['#eef5fe', '#cce3fd', '#84b9f3', '#338ced', '#1757ac', '#0e3d7e'])
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8,
                     'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': SOFT, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'figure.dpi': 110, 'savefig.dpi': 200})


def style(ax, grid='y'):
    ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)


def profile(tag, key='avg'):
    L = lay[(tag, 'all_on_C')]; n = int(I[tag]['N'])
    return np.array([float(L['dram_%d' % k][key]) for k in range(1, n + 1)])


H0 = 10000
# ------------------------------------------------------------------ figure 1
fig, ax = plt.subplots(2, 2, figsize=(12.6, 9.2)); fig.subplots_adjust(hspace=0.46, wspace=0.24, left=0.07, right=0.97, top=0.86, bottom=0.07)
fig.suptitle('Step 2 · MFIT sweep: what sets the temperature difference between DRAM layers', x=0.07, y=0.975, ha='left', fontsize=13, fontweight='bold')
fig.text(0.07, 0.935, 'Logic die at the bottom (330 W on 20 x 20 mm), heatsink on top, 2 W per DRAM die. Every number is an MFIT steady-state run on a 1 mm grid.', color=SOFT, fontsize=9.5)

a = ax[0, 0]
Z = np.array([[F(M[(n, k, H0)], 'vertical_gradient_C') for k in KZ] for n in NS])
a.imshow(np.log10(np.maximum(Z, 0.3)), cmap=SEQ, aspect='auto', vmin=np.log10(0.3), vmax=np.log10(200))
for i in range(len(NS)):
    for j in range(len(KZ)):
        v = Z[i, j]
        a.text(j, i, ('%.0f' % v) if v >= 10 else ('%.1f' % v), ha='center', va='center', fontsize=9,
               color='white' if v >= 12 else INK, fontweight='bold' if v >= 10 else 'normal')
a.set_xticks(range(len(KZ))); a.set_xticklabels(['%g' % k for k in KZ]); a.set_yticks(range(len(NS))); a.set_yticklabels(NS)
a.set_xlabel('bond-layer vertical conductivity  (W/m·K)   underfill  →  hybrid bonding'); a.set_ylabel('DRAM dies in the stack')
a.set_title('(a) Bottom DRAM minus top DRAM, average temperature (°C)\n     bold = 10 °C or more, i.e. at least one refresh-rate step apart', fontsize=10)
a.tick_params(length=0)
for s in a.spines.values(): s.set_visible(False)

a = ax[0, 1]; style(a, 'both')
x, y = [], []
for r in main:
    n, kz = int(r['N']), F(r, 'kz')
    if n < 2: continue
    x.append(((n - 1) * 330 + 2 * n * (n - 1) / 2) * (20e-6 / kz + 50e-6 / 150) / 4e-4); y.append(F(r, 'vertical_gradient_C'))
x, y = np.array(x), np.array(y)
a.plot([0.3, 250], [0.3, 250], color='#bdbdbd', lw=1); a.scatter(x, y, s=22, color=BLUE, edgecolor='white', lw=0.6, zorder=3)
a.set_xscale('log'); a.set_yscale('log'); a.set_xlim(0.3, 250); a.set_ylim(0.3, 250)
a.set_xlabel('one-line estimate: heat flow x (bond + die resistance) x (N - 1)   (°C)'); a.set_ylabel('MFIT  (°C)')
a.set_title('(b) The gradient follows a simple conduction formula\n     %d design points; MFIT is within %.1f%% of the estimate' % (len(x), 100 * np.abs(y / x - 1).max()), fontsize=10)
a.text(0.5, 60, 'line = perfect agreement', color=SOFT, fontsize=8.5)

a = ax[1, 0]; style(a)
for kz, c in zip((3.0, 10.0, 31.0), (BLUE, ORANGE, AQUA)):
    p = profile(M[(8, kz, H0)]['tag']); a.plot(range(1, 9), p, color=c, lw=2, marker='o', ms=5.5, mec='white', mew=1.2, label='bond %g W/m·K' % kz)
    a.text(0.82, p[0], '%.0f' % p[0], color=INK, fontsize=8.5, va='center', ha='right')
for t, lab in ((85, '85 °C'), (95, '95 °C')):
    a.axhline(t, color='#9c9c9c', lw=0.9); a.text(8.95, t + 0.8, lab, color=SOFT, fontsize=8, ha='right')
a.text(8.18, p[-1], '%.0f' % p[-1], color=INK, fontsize=8.5, va='center')
a.set_xlim(0.3, 9.0); a.set_xticks(range(1, 9)); a.set_xlabel('DRAM die (1 = next to the logic die, 8 = next to the heatsink)'); a.set_ylabel('average temperature (°C)')
a.set_title('(c) 8-high stack: temperature of each DRAM die\n     refresh rate doubles at 85 °C and again at 95 °C', fontsize=10); a.legend(frameon=False, fontsize=8.5, loc='upper right')

a = ax[1, 1]; style(a)
net = os.path.join(out, 'net')
def budget(tag, limit=95.0):
    if not os.path.exists(os.path.join(net, tag + '.npz')): return SUP['budget_95C_h20000']['%g' % float(I[tag]['kz'])]
    z = np.load(os.path.join(net, tag + '.npz')); names = [str(s) for s in z['layer_names']]; src = [str(s) for s in z['source_names']]
    R = z['R_per_watt']; st, ct = z['layer_start'], z['layer_count']
    rows = np.concatenate([np.arange(st[i], st[i] + ct[i]) for i, nm in enumerate(names) if nm.startswith('dram_')])
    w = dict(zip(src, z['source_watts']))
    r_logic = (R[rows, src.index('compute')] * w['compute'] + R[rows, src.index('sram')] * w['sram']) / (w['compute'] + w['sram'])
    t_dram = sum(R[rows, j] * w[s] for j, s in enumerate(src) if s.startswith('dram_'))
    return float(((limit - (float(z['ambient_K']) - 273.15) - t_dram) / r_logic).min())
have_net = os.path.isdir(net) and all(os.path.exists(os.path.join(net, M[(n, 10.0, 20000)]['tag'] + '.npz')) or (n == SUP.get('N') and 'budget_95C_h20000' in SUP) for n in NS)
if have_net:
    for kz, c in zip((3.0, 10.0, 31.0), (BLUE, ORANGE, AQUA)):
        b = [budget(M[(n, kz, 20000)]['tag']) for n in NS]
        a.plot(NS, b, color=c, lw=2, marker='o', ms=5.5, mec='white', mew=1.2, label='bond %g W/m·K' % kz)
        a.text(16.4, b[-1], '%.0f W' % b[-1], color=INK, fontsize=8.5, va='center')
    a.set_xticks(NS); a.set_xlim(0, 18.2); a.set_ylim(0, None); a.legend(frameon=False, fontsize=8.5, loc='upper right')
    a.set_xlabel('DRAM dies in the stack'); a.set_ylabel('logic power (W)')
    a.set_title('(d) Logic power before any DRAM spot passes 95 °C\n     heatsink 20,000 W/m²K; scaled from the per-watt responses', fontsize=10)
fig.savefig(os.path.join(figdir, 'fig_step2_layers.png'))

# ------------------------------------------------------------------ figure 2
fig, ax = plt.subplots(2, 2, figsize=(12.6, 9.2)); fig.subplots_adjust(hspace=0.46, wspace=0.24, left=0.07, right=0.97, top=0.86, bottom=0.07)
fig.suptitle('Step 2 · MFIT sweep: differences inside a layer, and the other design choices', x=0.07, y=0.975, ha='left', fontsize=13, fontweight='bold')
fig.text(0.07, 0.935, 'Baseline: bond 10 W/m·K, heatsink 10,000 W/m²K, 330 W logic, 1 mm grid. One thing changed at a time.', color=SOFT, fontsize=9.5)

a = ax[0, 0]; style(a, 'x')
fps = [('uniform', 'uniform power'), ('strip', 'compute block + SRAM strip (baseline)'), ('twocore', 'two compute blocks'), ('center', 'one compute block in the centre')]
tags = ['N04_kz10_h10000' + ('' if f == 'strip' else '_fp' + f) for f, _ in fps]
v = [F(I[t], 'dram1_lateral_spread_C') for t in tags]
a.barh(range(4), v, height=0.3, color=BLUE); a.set_yticks([]); a.invert_yaxis()
for i, (_, n) in enumerate(fps): a.text(0.4, i - 0.3, n, fontsize=9, color=INK, va='center', bbox=dict(fc='white', ec='none', pad=1.2))
for i, x_ in enumerate(v): a.text(x_ + 0.8, i, '%.0f °C' % x_, va='center', fontsize=9)
g = F(I['N04_kz10_h10000'], 'vertical_gradient_C'); a.axvline(g, color=ORANGE, lw=2)
a.text(g + 0.8, 3.52, 'difference between DRAM 1 and DRAM 4: %.1f °C' % g, color=INK, fontsize=8.5, va='center')
a.set_ylim(3.75, -0.6)
a.set_xlim(0, max(v) * 1.2); a.set_xlabel('hottest minus coolest spot inside DRAM 1  (°C)')
a.set_title('(a) 4-high stack: spread inside one DRAM die, by logic floorplan\n     the floorplan matters more than the layer', fontsize=10)

a = ax[0, 1]; style(a)
t = 'N08_kz10_h10000'; hot, cool = profile(t, 'avg_over_compute'), profile(t, 'avg_over_sram')
a.plot(range(1, 9), hot, color=ORANGE, lw=2, marker='o', ms=5.5, mec='white', mew=1.2, label='above the compute block')
a.plot(range(1, 9), cool, color=BLUE, lw=2, marker='o', ms=5.5, mec='white', mew=1.2, label='above the SRAM strip')
a.text(8.18, hot[-1], '%.0f' % hot[-1], fontsize=8.5, va='center'); a.text(8.18, cool[-1], '%.0f' % cool[-1], fontsize=8.5, va='center')
a.text(0.82, hot[0], '%.0f' % hot[0], fontsize=8.5, va='center', ha='right'); a.text(0.82, cool[0], '%.0f' % cool[0], fontsize=8.5, va='center', ha='right')
a.axhline(85, color='#9c9c9c', lw=0.9); a.text(8.95, 85.8, '85 °C', color=SOFT, fontsize=8, ha='right')
a.set_xlim(0.3, 9.0); a.set_xticks(range(1, 9)); a.set_xlabel('DRAM die (1 = next to the logic die)'); a.set_ylabel('average temperature (°C)')
a.set_title('(b) 8-high stack: two regions of every DRAM die\n     each die has a hot part and a cool part', fontsize=10); a.legend(frameon=False, fontsize=8.5, loc='upper right')

a = ax[1, 0]; style(a)
if 'N16_kz10_h10000' in I and 'N16_kz10_h10000_logictop' in I:
    pb, pt = profile('N16_kz10_h10000'), profile('N16_kz10_h10000_logictop')
    a.plot(range(1, 17), pb, color=ORANGE, lw=2, marker='o', ms=5, mec='white', mew=1.1, label='logic at the bottom, heat crosses every DRAM die')
    a.plot(range(1, 17), pt, color=BLUE, lw=2, marker='o', ms=5, mec='white', mew=1.1, label='logic on top, next to the heatsink')
    a.text(0.7, pb[0], '%.0f' % pb[0], fontsize=8.5, va='center', ha='right'); a.text(16.3, pb[-1] - 1.5, '%.0f' % pb[-1], fontsize=8.5, va='center')
    a.text(0.7, pt[0] - 2, '%.0f' % pt[0], fontsize=8.5, va='center', ha='right'); a.text(16.3, pt[-1] + 2, '%.0f' % pt[-1], fontsize=8.5, va='center')
    a.set_xlim(-0.4, 17.4); a.set_xticks([1, 4, 8, 12, 16]); a.legend(frameon=False, fontsize=8.5, loc='upper right')
a.set_xlabel('DRAM die (1 = next to the logic die)'); a.set_ylabel('average temperature (°C)')
a.set_title('(c) 16-high stack: which side the logic die is on\n     logic on top removes the layer gradient entirely', fontsize=10)

a = ax[1, 1]; style(a, 'x')
b8 = 'N08_kz10_h10000'
knobs = [('bond thickness 5 → 40 µm', b8 + '_tb5', b8 + '_tb40'), ('bond conductivity 100 → 1.5', 'N08_kz100_h10000', 'N08_kz1p5_h10000'),
         ('die edge 25 → 15 mm (same watts)', b8 + '_die25', b8 + '_die15'), ('DRAM die thickness 30 → 100 µm', b8 + '_td30', b8 + '_td100'),
         ('heatsink 80,000 → 2,500 W/m²K', 'N08_kz10_h80000', 'N08_kz10_h2500'), ('TIM 40 → 3 W/m·K', b8 + '_tim40', b8 + '_tim3'),
         ('logic die thickness 50 → 300 µm', b8 + '_tl50', b8 + '_tl300'), ('floorplan: uniform → centre block', b8 + '_fpuniform', b8 + '_fpcenter')]
base = F(I[b8], 'vertical_gradient_C')
for i, (nm, lo, hi) in enumerate(knobs):
    v0, v1 = F(I[lo], 'vertical_gradient_C'), F(I[hi], 'vertical_gradient_C')
    a.plot([v0, v1], [i, i], color=BLUE, lw=6, solid_capstyle='round')
    a.text(max(v0, v1) + 2.0, i, '%.1f → %.1f °C' % (v0, v1), va='center', fontsize=8.5)
    a.text(0.6, i - 0.38, nm, fontsize=8.8, color=INK, va='center', bbox=dict(fc='white', ec='none', pad=1.0))
a.axvline(base, color=ORANGE, lw=1.6, zorder=0); a.text(base + 0.8, len(knobs) - 0.3, 'baseline %.1f °C' % base, fontsize=8.5, va='center')
a.set_yticks([]); a.set_xlim(0, 100); a.set_ylim(len(knobs) - 0.05, -0.75)
a.set_xlabel('bottom DRAM minus top DRAM, average (°C)')
a.set_title('(d) 8-high stack: what moves the layer gradient\n     bonds and power density do; cooling, TIM and floorplan do not', fontsize=10)
fig.savefig(os.path.join(figdir, 'fig_step2_regions.png'))
print('wrote', figdir)
