#!/usr/bin/env python3
"""Step 3 figures:  python3 stack3d/thermal/figures_model.py <step 2 net dir> <validate_against_mfit.py output dir> <fig dir>"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from thermal_model import StackModel, read_workload

net, val, figdir = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(figdir, exist_ok=True)
V = json.load(open(os.path.join(val, 'validation.json')))
INK, SOFT, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA, YELLOW = '#257de0', '#f47230', '#00b894', '#f2a600'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.5, 'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8,
                     'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': SOFT, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'figure.dpi': 110, 'savefig.dpi': 200})


def style(ax, grid='y'):
    ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0, which='both')


# ------------------------------------------------------------------ figure 1: validation
fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.0)); fig.subplots_adjust(wspace=0.25, left=0.05, right=0.985, top=0.76, bottom=0.12)
fig.suptitle('Step 3 · The fast thermal model against MFIT', x=0.05, y=0.975, ha='left', fontsize=13, fontweight='bold')
fig.text(0.05, 0.905, '4-high stack, 3,992 thermal nodes in MFIT, 41 states in the reduced model. Workload: idle → prefill → decode → idle, 0.5 s per power level, starting cold.', color=SOFT, fontsize=9.5)

a = ax[0]; style(a)
tr = {r['dt']: r for r in V['transient']}
d_c = np.load(os.path.join(val, 'transient_N04_kz10_h10000_dt0.02.npz')); d_f = np.load(os.path.join(val, 'transient_N04_kz10_h10000_dt0.00125.npz'))
k = [str(s) for s in d_f['labels']].index('dram_1.over_compute')
a.plot(d_f['t'], d_f['reduced'][k], color=BLUE, lw=2.2, label='reduced model (step 3)')
a.plot(d_c['t'], d_c['mfit'][k], color=ORANGE, lw=0, marker='o', ms=4.2, mec='white', mew=0.7, label='MFIT solver, 20 ms time step')
sel = slice(0, None, 40)
a.plot(d_f['t'][sel], d_f['mfit'][k][sel], color=AQUA, lw=0, marker='s', ms=4.0, mec='white', mew=0.7, label='MFIT solver, 1.25 ms time step')
for x0, nm in ((0, 'idle'), (0.5, 'prefill'), (1.5, 'decode'), (2.5, 'idle')):
    a.axvline(x0, color='#d0d0d0', lw=0.8); a.text(x0 + 0.03, a.get_ylim()[1], nm, color=SOFT, fontsize=8.5, va='top')
a.set_xlabel('time (s)'); a.set_ylabel('DRAM 1, average over the compute block (°C)'); a.legend(frameon=False, fontsize=8.5, loc='lower center')
a.set_title('(a) Same workload through MFIT and through the model\n     the curves lie on top of each other')

a = ax[1]; style(a, 'both')
dts = sorted(tr)
a.plot([1e3 * d for d in dts], [tr[d]['mfit_vs_exact_K'] for d in dts], color=ORANGE, lw=2, marker='o', ms=6, mec='white', mew=1.2, label='MFIT solver (backward Euler)')
a.plot([1e3 * d for d in dts], [tr[d]['reduced_vs_exact_K'] for d in dts], color=BLUE, lw=2, marker='o', ms=6, mec='white', mew=1.2, label='reduced model')
for d in dts:
    a.text(1e3 * d, tr[d]['mfit_vs_exact_K'] * 1.35, '%.2f °C' % tr[d]['mfit_vs_exact_K'], ha='center', fontsize=8.5)
a.text(1e3 * dts[-1], tr[dts[-1]]['reduced_vs_exact_K'] * 1.35, '%.3f °C' % tr[dts[-1]]['reduced_vs_exact_K'], ha='center', fontsize=8.5)
a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(1e-3, 20); a.set_xlim(0.8, 32); a.set_xticks([1.25, 5, 20]); a.set_xticklabels(['1.25', '5', '20'])
a.minorticks_off(); a.set_xlabel('time step (ms)'); a.set_ylabel('largest error at any node and time (°C)'); a.legend(frameon=False, fontsize=8.5, loc='center right')
a.set_title('(b) Error against the exact solution of MFIT\'s network\n     the model does not depend on the time step')

a = ax[2]; style(a, 'x')
red = V['reduced']
nice = {'N01_kz10_h10000': '1-high', 'N04_kz10_h10000': '4-high baseline', 'N04_kz1p5_h2500': '4-high, poor bonds, air cooling',
        'N04_kz100_h80000': '4-high, hybrid bonds, liquid', 'N08_kz10_h10000': '8-high', 'N08_kz10_h10000_logictop': '8-high, logic on top',
        'N08_kz10_h10000_fptwocore': '8-high, two compute blocks', 'N12_kz10_h10000': '12-high', 'N16_kz10_h10000': '16-high (against a larger reduced model)'}
for i, r in enumerate(red):
    a.barh(i, r['max_error_K'], height=0.34, color=BLUE)
    a.text(r['max_error_K'] + 0.0015, i, '%.3f °C' % r['max_error_K'], va='center', fontsize=8.5)
    a.text(0.0005, i - 0.36, '%s:  %s nodes → %d states' % (nice.get(r['tag'], r['tag']), format(r['nodes'], ','), r['rom_states']),
           fontsize=8.5, va='center')
a.set_yticks([]); a.set_ylim(len(red) - 0.5, -0.8); a.set_xlim(0, max(r['max_error_K'] for r in red) * 1.35)
a.set_xlabel('largest error over the same workload (°C)')
a.set_title('(c) Other stacks: size and error of the reduced model\n     against the full network solved exactly')
fig.savefig(os.path.join(figdir, 'fig_step3_validation.png'))

# ------------------------------------------------------------------ figure 2: what the model shows
fig, ax = plt.subplots(1, 3, figsize=(15.5, 5.0)); fig.subplots_adjust(wspace=0.25, left=0.05, right=0.985, top=0.76, bottom=0.12)
fig.suptitle('Step 3 · What the model shows about timing', x=0.05, y=0.975, ha='left', fontsize=13, fontweight='bold')
fig.text(0.05, 0.905, 'Bond 10 W/m·K, heatsink 10,000 W/m²K. Panel (c): idle 110 W, prefill 430 W, decode 330 W of logic power; placeholder numbers until the step 5 power model is ready.', color=SOFT, fontsize=9.5)
ts = np.logspace(-4, 2, 500)


def resp(m):
    reg = dict(((l, nm), idx) for l, nm, idx in m.regions('hotcool'))
    y = m.step_response('compute', ts, reg[('dram_1', 'over_compute')]).mean(axis=1)
    return y / (m.R[reg[('dram_1', 'over_compute')], m.sources.index('compute')].mean())


a = ax[0]; style(a, 'both')
for N, c in zip((1, 4, 8, 12), (BLUE, ORANGE, AQUA, YELLOW)):
    f = os.path.join(net, 'N%02d_kz10_h10000.npz' % N)
    if not os.path.exists(f): continue
    y = resp(StackModel(f)); a.plot(ts, 100 * y, color=c, lw=2, label='%d-high' % N)
    t50, t90 = ts[np.searchsorted(y, 0.5)], ts[np.searchsorted(y, 0.9)]
    print('step response N=%d: 10%% %.4g s, 50%% %.4g s, 90%% %.4g s' % (N, ts[np.searchsorted(y, 0.1)], t50, t90))
a.set_xscale('log'); a.set_xlim(1e-4, 30); a.set_ylim(0, 102); a.minorticks_off()
a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10]); a.set_xticklabels(['0.1 ms', '1 ms', '10 ms', '0.1 s', '1 s', '10 s'])
a.set_xlabel('time after compute power steps up'); a.set_ylabel('share of the final temperature change (%)'); a.legend(frameon=False, fontsize=8.5, loc='upper left')
a.set_title('(a) How fast DRAM 1 follows a change in logic power\n     a small part in milliseconds, most of it in about a second')

a = ax[1]; style(a, 'both')
f8 = os.path.join(net, 'N08_kz10_h10000.npz')
for hs, c, lab in ((0.0, BLUE, 'as in MFIT (heatsink has no heat capacity)'), (200.0, ORANGE, 'with 200 J/K of heatsink on the lid')):
    y = resp(StackModel(f8, heatsink_J_per_K=hs)); a.plot(ts, 100 * y, color=c, lw=2, label=lab)
    print('heatsink %g J/K: 50%% %.4g s, 90%% %.4g s' % (hs, ts[np.searchsorted(y, 0.5)], ts[np.searchsorted(y, 0.9)]))
a.set_xscale('log'); a.set_xlim(1e-4, 100); a.set_ylim(0, 102); a.minorticks_off()
a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]); a.set_xticklabels(['0.1 ms', '1 ms', '10 ms', '0.1 s', '1 s', '10 s', '100 s'])
a.set_xlabel('time after compute power steps up'); a.set_ylabel('share of the final temperature change (%)'); a.legend(frameon=False, fontsize=8.5, loc='upper left')
a.set_title('(b) 8-high stack: the heatsink\'s own heat capacity\n     same final temperature, reached about ten times later')

a = ax[2]; style(a)
m = StackModel(f8); wl = read_workload(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'examples', 'workload_example.csv'))
dt = 0.01; sim = m.transient(dt); x = sim.steady_state(m.watts(*wl[0][2:])); reg = dict(((l, nm), idx) for l, nm, idx in m.regions('hotcool'))
keys = [(('dram_1', 'over_compute'), ORANGE, 'DRAM 1, over compute'), (('dram_8', 'over_compute'), YELLOW, 'DRAM 8, over compute'),
        (('dram_1', 'over_sram'), BLUE, 'DRAM 1, over SRAM'), (('dram_8', 'over_sram'), AQUA, 'DRAM 8, over SRAM')]
T_hist = {k[0]: [] for k in keys}; tt = []; t = 0.0
for ph in wl:
    w = m.watts(*ph[2:])
    for _ in range(int(round(ph[1] / dt))):
        x = sim.step(x, w); T = sim.temps(x); t += dt; tt.append(t)
        for k in keys: T_hist[k[0]].append(T[reg[k[0]]].max())
for k, c, lab in keys:
    a.plot(tt, T_hist[k], color=c, lw=2, label=lab)
for thr in (85, 95):
    a.axhline(thr, color='#9c9c9c', lw=0.9); a.text(tt[-1] + 0.9, thr + 0.8, '%d °C' % thr, color=SOFT, fontsize=8, ha='right')
t0 = 0.0
for ph in wl:
    a.axvline(t0, color='#d0d0d0', lw=0.8); a.text(t0 + 0.08, 126.3, ph[0], color=SOFT, fontsize=8.2, va='top'); t0 += ph[1]
a.set_ylim(None, 127); a.set_xlim(0, tt[-1] + 1.0); a.set_xlabel('time (s)'); a.set_ylabel('hottest spot in the region (°C)')
a.legend(frameon=False, fontsize=8.5, loc='center', bbox_to_anchor=(0.45, 0.22), ncol=1)
a.set_title('(c) 8-high stack through one request\n     regions cross 85 and 95 °C at different times')
fig.savefig(os.path.join(figdir, 'fig_step3_timing.png'))
print('wrote', figdir)
