"""Step 9 Pareto frontier: tokens/s slowdown vs DRAM energy per token (Gemma 3 270M decode).

One simulated decode step per KV placement x refresh controller on stack design N04_kz1p5_h2500
(4 DRAM dies on logic, poor bond layer, weak heatsink: the hottest 4-high design), from
`stack3d/scripts/step9_modal.py collect`. Slowdown and energy are relative to the run with
refresh off.

  python3 stack3d/experiments/step9_pareto/plot_pareto.py            # -> docs/figures/step9_pareto.{png,pdf}
  python3 stack3d/experiments/step9_pareto/plot_pareto.py --csv sim_results.csv --out my_plot
"""
import argparse, csv, os
import matplotlib
import numpy as np
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, FormatStrFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--csv', default=os.path.join(HERE, 'N04_kz1p5_h2500.csv'),
                help='columns: placement, controller, slowdown_pct, dram_energy_J')
ap.add_argument('--out', default=os.path.join(REPO, 'docs', 'figures', 'step9_pareto'),
                help='output path without extension (.png and .pdf are written)')
ap.add_argument('--e-ref', type=float, default=0.047377,
                help='DRAM energy per token with refresh off (J), drawn as the reference line')
args = ap.parse_args()
pts = [dict(p=r['placement'], c=r['controller'], x=float(r['slowdown_pct']), y=float(r['dram_energy_J']))
       for r in csv.DictReader(open(args.csv))]
E_REF = args.e_ref

BLUE, GREEN, ORANGE, GREY, RED = '#257de0', '#3aa655', '#f47230', '#8c8c8c', '#d62728'
# controller: (legend label, colour, filled)
CT = {'stack_wide':        (r'One rate for the stack, $4\times$', BLUE, True),
      'stack_wide_2x':     (r'One rate for the stack, $2\times$', GREEN, True),
      'stack_wide_1x':     (r'One rate for the stack, $1\times$', GREY, True),
      'per_layer':         ('Per-die rates', ORANGE, True),
      'per_layer_relaxed': ('Per-die rates, KV rows relaxed', ORANGE, False)}
PL = {'interleaved': ('Interleaved (stock)', 'o'), 'all_kv_hot': ('All KV on hot die', 's'),
      'all_kv_cold': ('All KV on cool die', 'D'),
      'global_kv_hot_local_random': ('Global KV on hot die, local random', '^'),
      'local_kv_hot_global_random': ('Local KV on hot die, global random', 'v')}


def frontier(ps):
    f, best = [], float('inf')
    for q in sorted(ps, key=lambda q: (q['x'], q['y'])):
        if q['y'] < best:
            f.append(q); best = q['y']
    return f


f_all = frontier(pts)                                          # includes 1x
f_gt1 = frontier([q for q in pts if q['c'] != 'stack_wide_1x'])  # >1x only

# Display-only jitter so overlapping points can be told apart: points closer than MIN_D (in axes fractions of the
# log-log axes) are pushed apart a little, symmetrically, until none overlap. Frontiers use the true values above.
XLIM, YLIM, MIN_D = (0.9, 8.0), (0.045, 0.082), 0.015
u = np.array([[np.log(q['x'] / XLIM[0]) / np.log(XLIM[1] / XLIM[0]),
               np.log(q['y'] / YLIM[0]) / np.log(YLIM[1] / YLIM[0]) * 3.0 / 4.6] for q in pts])   # same scale both ways
_rng = np.random.default_rng(0); u += _rng.normal(0, 1e-4, u.shape)                          # break exact ties
for _ in range(300):
    d = u[:, None, :] - u[None, :, :]; r = np.linalg.norm(d, axis=2) + np.eye(len(u))
    push = np.where((r < MIN_D)[..., None], d / r[..., None] * (MIN_D - r)[..., None] * 0.5, 0.0).sum(axis=1)
    if not push.any(): break
    u += push
for q, (a_, b_) in zip(pts, u):
    q['xj'] = XLIM[0] * (XLIM[1] / XLIM[0]) ** a_
    q['yj'] = YLIM[0] * (YLIM[1] / YLIM[0]) ** (b_ * 4.6 / 3.0)
print('largest shift: x %.1f%%, y %.1f%%' % (max(abs(q['xj'] / q['x'] - 1) for q in pts) * 100,
                                            max(abs(q['yj'] / q['y'] - 1) for q in pts) * 100))

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['STIXGeneral', 'Nimbus Roman', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
    'font.size': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 7,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
})
fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.grid(True, color='#e6e6e6', lw=0.5); ax.set_axisbelow(True)

ax.axhline(E_REF, color='#191919', lw=0.8, ls='--', zorder=1)
for f in (f_all, f_gt1):
    ax.plot([q['xj'] for q in f], [q['yj'] for q in f], color=RED, lw=1.1, ls=':', zorder=2)
for q in pts:
    _, col, filled = CT[q['c']]
    ax.scatter(q['xj'], q['yj'], s=14, marker=PL[q['p']][1], facecolor=col if filled else 'white',
               edgecolor=col, linewidth=0.8, zorder=3)
ax.annotate(r'$1\times$', (f_all[0]['xj'], f_all[0]['yj']), xytext=(-4, -9), textcoords='offset points',
            color=RED, fontsize=7.5, ha='right')
ax.annotate(r'$>1\times$', (f_gt1[0]['xj'], f_gt1[0]['yj']), xytext=(-4, 3), textcoords='offset points',
            color=RED, fontsize=7.5, ha='right')

ax.set_xlabel('Tokens/s slowdown (%)')
ax.set_ylabel('Energy per token (J)')
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlim(*XLIM); ax.set_ylim(*YLIM)
ax.xaxis.set_major_locator(FixedLocator([1, 2, 3, 5, 7])); ax.xaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_locator(FixedLocator([0.045, 0.05, 0.06, 0.07, 0.08])); ax.yaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FormatStrFormatter('%g')); ax.yaxis.set_major_formatter(FormatStrFormatter('%g'))

h1 = [Line2D([], [], ls='', marker='o', ms=4.5, mfc=v[1] if v[2] else 'white', mec=v[1], mew=0.9, label=v[0]) for v in CT.values()]
h2 = [Line2D([], [], ls='', marker=v[1], ms=4.5, mfc='#444444', mec='#444444', label=v[0]) for v in PL.values()]
h2.append(Line2D([], [], color=RED, ls=':', lw=1.1, label='Pareto frontier'))
h2.append(Line2D([], [], color='#191919', ls='--', lw=0.8, label='No refresh (reference)'))
l1 = ax.legend(handles=h1, loc='upper left', bbox_to_anchor=(1.02, 1.0), frameon=False, handletextpad=0.2, borderaxespad=0.0)
ax.add_artist(l1)
ax.legend(handles=h2, loc='lower left', bbox_to_anchor=(1.02, 0.0), frameon=False, handletextpad=0.2, borderaxespad=0.0)

fig.tight_layout(pad=0.3)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
fig.savefig(args.out + '.png', dpi=300, facecolor='white')
fig.savefig(args.out + '.pdf')
print(args.out + '.png')
