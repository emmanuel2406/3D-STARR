import csv, math, os, numpy as np, matplotlib
HERE = os.path.dirname(os.path.abspath(__file__))   # results/gemma3_270m_2026-12-11/figs
matplotlib.use('Agg'); import matplotlib.pyplot as plt
INK, SOFT, GRID = '#191919', '#666666', '#e6e6e6'
BLUE, ORANGE, AQUA, RED = '#257de0', '#f47230', '#00b894', '#d64545'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8,
                     'axes.labelcolor': SOFT, 'xtick.color': SOFT, 'ytick.color': SOFT, 'text.color': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.titlelocation': 'left', 'figure.dpi': 110, 'savefig.dpi': 220})
def load(name):
    out = {}
    for r in csv.DictReader(open(os.path.join(HERE, '..', name, 'quality_grid.csv'))):
        for case in (r['cases'].split(';') if r['cases'] else []):
            out[(case, r['metric'])] = r
    return out
raw, ecc = load('raw'), load('ecc64')
cases = sorted({c for c, m in raw})
def short(case):
    d, ph, cfg, x = case.split('/')
    cfg = cfg.replace('+per_layer_relaxed', '').replace('global_kv_hot_local_random', 'global hot, local random').replace('local_kv_hot_global_random', 'local hot, global random')
    cfg = cfg.replace('interleaved', 'interleaved').replace('all_kv_cold', 'all KV cold')
    return d, cfg
HOT, COOL = 'N04_kz1p5_h5000', 'N08_kz3_h10000'
def style(a):
    a.grid(axis='y', color=GRID, lw=0.8); a.set_axisbelow(True); a.tick_params(length=0)

# ---------------- figure 1: loss change vs error rate, raw and ECC, both stacks
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6)); fig.subplots_adjust(wspace=0.3, left=0.07, right=0.98, top=0.9, bottom=0.15)
for (a, metric_title) in ((ax[0], 'loss'), (ax[1], 'nan')):
    style(a)
    for d, col, lab in ((HOT, ORANGE, '4-high stack, 111 °C'),):
        xs, ys, lo, hi, nans, xe, ye, ne = [], [], [], [], [], [], [], []
        for c in cases:
            if not c.startswith(d): continue
            r = raw[(c, 'nll')]; e = ecc[(c, 'nll')]
            p = max(float(r['p_local']), float(r['p_global']))
            if p <= 0: continue
            xs.append(p); ys.append(float(r['delta'])); lo.append(float(r['ci_low'])); hi.append(float(r['ci_high'])); nans.append(int(r['nan_items']))
            xe.append(p); ye.append(float(e['delta'])); ne.append(int(e['nan_items']))
        xs, ys, lo, hi = map(np.array, (xs, ys, lo, hi))
        if metric_title == 'loss':
            a.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt='o', color=col, ms=6, capsize=2, lw=1, label='no ECC')
            a.plot(xe, ye, 'o', mfc='white', mec=col, ms=6, mew=1.5, label='with 64-bit ECC')
        else:
            a.plot(xs, 100 * np.array(nans) / 40, 'o', color=col, ms=6, label='no ECC')
            a.plot(xe, 100 * np.array(ne) / 40, 'o', mfc='white', mec=col, ms=6, mew=1.5, label='with 64-bit ECC')
    a.set_xscale('log'); a.set_xlim(2e-10, 3e-9); a.set_xlabel('KV bit-error rate from Step 6 (per bit)')
a = ax[0]; a.axhline(0, color='#9c9c9c', lw=0.9); a.set_ylabel('change in loss (nats per token)'); a.set_title('(a) Change in the model\'s loss')
a.set_ylim(-0.002, 0.016); a.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(0.0, 1.0))
a = ax[1]; a.set_ylabel('windows with a NaN output (%)'); a.set_title('(b) Broken outputs'); a.set_ylim(-0.3, 5); a.legend(frameon=False, fontsize=8, loc='upper left')
a.text(0.98, 0.5, 'why: a flip in the top exponent bit of a\nvalue makes it inf, and the attention\nsoftmax turns the whole window into NaN', transform=a.transAxes, color=SOFT, fontsize=8.5, ha='right', va='top')
fig.savefig(os.path.join(HERE, 'fig_step7_rates_gemma3.png'), bbox_inches='tight'); print('wrote figs/fig_step7_rates_gemma3.png')

# ---------------- figure 2: per configuration on the hot stack, raw vs ECC, three metrics
order = [('interleaved', 'interleaved, KV relaxed'), ('C', 'C  global KV on hot die'), ('D', 'D  local KV on hot die'), ('E', 'E  all KV on hot die'),
         ('F', 'F  weights striped, KV hot'), ('G', 'G  KV in hot regions'), ('global hot, local random', 'global hot, local random'),
         ('local hot, global random', 'local hot, global random'), ('all KV cold', 'all KV cold (control)')]
def pick(table, cfg, metric):
    rows = [table[(c, metric)] for c in cases if c.startswith(HOT) and short(c)[1].startswith(cfg + '_s' if 'random' in cfg else cfg) and (short(c)[1] == cfg or 'random' in cfg)]
    return rows
fig, ax = plt.subplots(1, 3, figsize=(13, 4.9)); fig.subplots_adjust(wspace=0.32, left=0.06, right=0.99, top=0.92, bottom=0.34)
x = np.arange(len(order)); labs = [o[1] for o in order]
for a, (metric, title, ylab, scale) in zip(ax, (('nll', '(a) Change in loss', 'change in loss (nats per token)', 1), ('mmlu', '(b) Change in MMLU accuracy', 'change in accuracy (percentage points)', 100),
                                            ('nll', '(c) Broken outputs', 'windows with a NaN output (%)', None))):
    style(a); a.set_xticks(x); a.set_xticklabels(labs, rotation=45, ha='right', fontsize=7.6)
    for k, (table, col, lab) in enumerate(((raw, ORANGE, 'no ECC'), (ecc, AQUA, 'with 64-bit ECC'))):
        vals, errs = [], []
        for cfg, _ in order:
            rows = pick(table, cfg, metric)
            if scale is None:
                v = np.mean([100 * int(r['nan_items']) / int(r['n_items']) for r in rows]); e = 0
            else:
                v = np.mean([float(r['delta']) for r in rows]) * scale
                e = np.mean([(float(r['ci_high']) - float(r['ci_low'])) / 2 for r in rows]) * scale
            vals.append(v); errs.append(e)
        a.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=lab, yerr=errs if scale else None, capsize=2, error_kw={'lw': 0.8})
    a.axhline(0, color='#9c9c9c', lw=0.9); a.set_ylabel(ylab); a.set_title(title)
ax[0].set_ylim(-0.002, 0.016); ax[0].legend(frameon=False, fontsize=8.5, loc='center right', bbox_to_anchor=(1.0, 0.55))
ax[0].text(0.02, 0.97, 'bars: mean over 3 seeds; whiskers: 95 % interval\nwith ECC every bar is exactly zero', transform=ax[0].transAxes, fontsize=8, color=SOFT, va='top')
ax[1].set_ylim(-0.45, 0.2); ax[1].text(0.02, 0.97, 'baseline accuracy 27.2 % on 500 questions;\n-0.07 points = 1 question in 3 seeds', transform=ax[1].transAxes, fontsize=8, color=SOFT, va='top')
ax[2].set_ylim(0, 5); ax[2].text(0.02, 0.97, 'with ECC: no broken output in any configuration', transform=ax[2].transAxes, fontsize=8, color=SOFT, va='top')
fig.savefig(os.path.join(HERE, 'fig_step7_hotstack_gemma3.png'), bbox_inches='tight'); print('wrote figs/fig_step7_hotstack_gemma3.png')
