#!/usr/bin/env python3
"""Step 7: quality of Gemma 2 2B when bits of its stored KV cache flip at step 6's error rates (Eq 6).

    quality_grid.py fetch     --out /data/hf/quality                         datasets -> jsonl (needs network, pyarrow)
    quality_grid.py grid      --step6 DIR [DIR ...] --out Q/                  Q/grid.csv from step 6 error rates
    quality_grid.py run       --grid Q/grid.csv --data /data/hf/quality --out Q/ [--task_id I --num_tasks N]
    quality_grid.py summarize --out Q/                                        Q/quality_grid.csv (to step 10)
    quality_grid.py check     --data /data/hf/quality                         cache path == one forward pass; flips land

Grid. Step 6 writes one bit-error rate per class for every design x phase x placement x controller (error_rates.csv,
with x2 / x5 / x10 pessimism). Only configurations whose refresh keeps up (refresh_energy.csv can_keep_up = 1) are
used. Each class gets 0 plus n log-spaced rates from the larger of (lowest non-zero rate, one expected flip per eval
item) up to the highest rate; the grid is every (p_local, p_global) pair.

Pass rule (workflow, step 10): a configuration passes if its quality change is within run-to-run noise. For every
cell the per-item change against the no-flip run (averaged over seeds) gets a paired bootstrap 95% CI;
within_noise = the CI contains 0 and no item produced NaN. Step 10 calls lookup() to find the cell of a
configuration's (p_local, p_global): each rate rounds UP to the next grid point.

Metrics: 'nll' = mean negative log-likelihood per scored token (nats) of WikiText-103 windows (6,144 context tokens
prefilled, then flipped, then 512 tokens scored); quality_grid.csv also gives perplexity = exp(nll). 'mmlu' = MMLU
accuracy, 5-shot, the prompt prefilled and flipped once, then the four answer letters scored against that same cache.
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

CLASSES = ('local_kv', 'global_kv')
# per-item NaN means the output was NaN; for accuracy that is a wrong answer. Other metrics leave NaN items out of the
# mean. Either way a cell with a NaN item is not within noise.
NAN_AS = {'mmlu': 0.0}
PESSIMISM = ('bit_error_rate', 'x2', 'x5', 'x10')


# ------------------------------------------------------------------------------------------------ grid
def observed_rates(step6_dirs):
    """class -> sorted non-zero rates (x1 .. x10 pessimism) of every configuration that can keep up."""
    out = {c: [] for c in CLASSES}
    for d in step6_dirs:
        key = ('tag', 'case', 'placement', 'controller')
        with open(os.path.join(d, 'refresh_energy.csv')) as f:
            ok = {tuple(r[k] for k in key) for r in csv.DictReader(f) if r['can_keep_up'] == '1'}
        with open(os.path.join(d, 'error_rates.csv')) as f:
            for r in csv.DictReader(f):
                if r['class'] in out and tuple(r[k] for k in key) in ok:
                    out[r['class']] += [float(r[x]) for x in PESSIMISM if r.get(x) not in (None, '') and float(r[x]) > 0]
    return {c: sorted(v) for c, v in out.items()}


def _sig(x, digits=3):
    return float('%.*e' % (digits - 1, x))


def make_grid(observed, bits_per_item, n=6):
    """class -> [0, r1 < ... < rn]: log-spaced from max(lowest observed, 1 / bits per item) to the highest observed."""
    g = {}
    for c in CLASSES:
        v = observed.get(c) or []
        if not v:
            g[c] = [0.0]; continue
        lo, hi = max(v[0], 1.0 / bits_per_item[c]), v[-1]
        if hi <= lo or n < 2:
            g[c] = [0.0, _sig(hi)]; continue
        g[c] = [0.0] + [_sig(x) for x in np.logspace(math.log10(lo), math.log10(hi), n)]
    return g


def write_grid(path, grid, meta):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['class', 'index', 'rate'])
        for c in CLASSES:
            for i, p in enumerate(grid[c]):
                w.writerow([c, i, '%.3e' % p])
    with open(os.path.splitext(str(path))[0] + '_meta.json', 'w') as f:
        json.dump(meta, f, indent=1)


def read_grid(path):
    g = {c: [] for c in CLASSES}
    with open(path) as f:
        for r in csv.DictReader(f):
            g[r['class']].append(float(r['rate']))
    pairs = os.path.join(os.path.dirname(os.path.abspath(path)), 'pairs.csv')      # written by `cases`: named (p_local, p_global)
    if os.path.exists(pairs):
        with open(pairs) as f:
            g['pairs'] = [(r['name'], float(r['p_local']), float(r['p_global'])) for r in csv.DictReader(f)]
    return g


def cells(grid):
    if grid.get('pairs'):
        seen = []
        for _, pl, pg in grid['pairs']:
            if (pl, pg) not in seen: seen.append((pl, pg))
        return seen
    return [(pl, pg) for pl in grid['local_kv'] for pg in grid['global_kv']]


def pair_names(grid, pl, pg):
    """The configurations (from `cases`) that share one cell."""
    return [n for n, a, b in grid.get('pairs', []) if a == pl and b == pg]


def lookup(grid, p_local, p_global, rtol=1e-6):
    """The grid cell a configuration's rates fall in, each rate rounded UP. ValueError above the grid."""
    out = []
    for c, p in (('local_kv', p_local), ('global_kv', p_global)):
        up = [g for g in grid[c] if g >= p * (1 - rtol)]
        if not up:
            raise ValueError('%s rate %.3e is above the grid (max %.3e)' % (c, p, max(grid[c])))
        out.append(min(up))
    return tuple(out)


# ------------------------------------------------------------------------------------------------ noise
def paired_ci(base, new, n_boot=4000, seed=0, level=0.95):
    """Bootstrap CI of mean(new - base) over items."""
    d = np.asarray(new, dtype=float) - np.asarray(base, dtype=float)
    if not np.any(d):
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return (float(np.quantile(means, a)), float(np.quantile(means, 1 - a)))


# ------------------------------------------------------------------------------------------------ fetch
WIKITEXT = ('Salesforce/wikitext', 'wikitext-103-raw-v1/test-00000-of-00001.parquet')
MMLU = ('cais/mmlu', ('all/test-00000-of-00001.parquet', 'all/dev-00000-of-00001.parquet'))


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def cmd_fetch(a):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    os.makedirs(a.out, exist_ok=True)
    info = {}
    p = hf_hub_download(WIKITEXT[0], WIKITEXT[1], repo_type='dataset')
    text = ''.join(r for r in pq.read_table(p).column('text').to_pylist())
    with open(os.path.join(a.out, 'wikitext103_test.txt'), 'w') as f:
        f.write(text)
    info['wikitext103_test.txt'] = {'repo': WIKITEXT[0], 'file': WIKITEXT[1], 'parquet_sha256': _sha(p), 'chars': len(text)}
    for fn in MMLU[1]:
        p = hf_hub_download(MMLU[0], fn, repo_type='dataset')
        t = pq.read_table(p).to_pylist()
        name = 'mmlu_%s.jsonl' % fn.split('/')[1].split('-')[0]
        with open(os.path.join(a.out, name), 'w') as f:
            for r in t:
                f.write(json.dumps({'subject': r['subject'], 'question': r['question'], 'choices': list(r['choices']),
                                    'answer': int(r['answer'])}) + '\n')
        info[name] = {'repo': MMLU[0], 'file': fn, 'parquet_sha256': _sha(p), 'rows': len(t)}
    for k in info:
        info[k]['sha256'] = _sha(os.path.join(a.out, k))
    with open(os.path.join(a.out, 'sources.json'), 'w') as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info, indent=1))


# ------------------------------------------------------------------------------------------------ grid command
def cmd_grid(a):
    obs = observed_rates(a.step6)
    bits = {'local_kv': a.bits_local, 'global_kv': a.bits_global}
    g = make_grid(obs, bits, a.n)
    if a.rates:
        r = sorted({float(x) for x in a.rates.split(',')} | {0.0})
        g = {c: r for c in CLASSES}
    os.makedirs(a.out, exist_ok=True)
    meta = {'step6': [os.path.abspath(d) for d in a.step6], 'n': a.n, 'bits_per_item': bits, 'override': a.rates,
            'observed': {c: {'count': len(v), 'min': v[0] if v else 0, 'max': v[-1] if v else 0} for c, v in obs.items()}}
    write_grid(os.path.join(a.out, 'grid.csv'), g, meta)
    for c in CLASSES:
        print('%-9s observed %d rates in [%s], grid %s' % (c, len(obs[c]), ', '.join('%.2e' % x for x in (obs[c][:1] + obs[c][-1:])),
                                                         ' '.join('%.2e' % x for x in g[c])))


def cmd_cases(a):
    """Step 7 driven by step 6: one cell per (design, phase, configuration) at its own Eq 6 rates, x1 and x10 pessimism
    (--pessimism), feasible configurations only. Writes grid.csv (the rate lists, for lookup()) and pairs.csv."""
    key = ('tag', 'case', 'placement', 'controller')
    pess = [x.strip() for x in a.pessimism.split(',')]
    cols = {'1': 'bit_error_rate', '2': 'x2', '5': 'x5', '10': 'x10'}
    pairs, rates = [], {c: set() for c in CLASSES}
    for d in a.step6:
        with open(os.path.join(d, 'refresh_energy.csv')) as f:
            en = {tuple(r[k] for k in key): r for r in csv.DictReader(f)}
        with open(os.path.join(d, 'error_rates.csv')) as f:
            by = {}
            for r in csv.DictReader(f):
                if r['class'] in CLASSES: by.setdefault(tuple(r[k] for k in key), {})[r['class']] = r
        for k, rr in by.items():
            e = en.get(k)
            if e is None or e['can_keep_up'] != '1' or len(rr) < 2: continue
            if a.designs and not re.search(a.designs, k[0]): continue
            if a.phases and k[1] not in a.phases.split(','): continue
            cfg = e['config'] or '%s+%s' % (k[2], k[3])
            if a.configs and cfg not in a.configs.split(','): continue
            for x in pess:
                pl, pg = (float(rr[c][cols[x]]) for c in CLASSES)
                if pl <= 0 and pg <= 0: continue
                pl, pg = (_sig(v) if v > 0 else 0.0 for v in (pl, pg))
                pairs.append(('%s/%s/%s/x%s' % (os.path.basename(os.path.dirname(os.path.abspath(d))), k[0], cfg, x) if len(a.step6) > 1
                              else '%s/%s/%s/x%s' % (k[0], k[1], cfg, x), pl, pg))
                rates['local_kv'].add(pl); rates['global_kv'].add(pg)
    if not pairs: raise SystemExit('no feasible configurations match')
    os.makedirs(a.out, exist_ok=True)
    g = {c: sorted({0.0} | rates[c]) for c in CLASSES}
    write_grid(os.path.join(a.out, 'grid.csv'), g, {'step6': [os.path.abspath(d) for d in a.step6], 'designs': a.designs, 'phases': a.phases,
                                                     'configs': a.configs, 'pessimism': pess, 'cases': len(pairs)})
    with open(os.path.join(a.out, 'pairs.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['name', 'p_local', 'p_global'])
        for n, pl, pg in pairs: w.writerow([n, '%.3e' % pl, '%.3e' % pg])
    distinct = len({(pl, pg) for _, pl, pg in pairs})
    print('%d cases, %d distinct cells (+ the no-flip cell) -> %s' % (len(pairs), distinct, a.out))
    for n, pl, pg in pairs: print('  %-44s local %.3e  global %.3e' % (n, pl, pg))


# ------------------------------------------------------------------------------------------------ summarize
def load_raw(out):
    """(metric, p_local, p_global, seed) -> per-item values; plus counters."""
    vals, rows = {}, []
    for path in sorted(glob.glob(os.path.join(out, 'raw', 'cells_*.csv'))):
        with open(path) as f:
            for r in csv.DictReader(f):
                k = (r['metric'], float(r['p_local']), float(r['p_global']), int(r['seed']))
                vals[k] = np.load(os.path.join(out, 'raw', r['per_item']))
                rows.append(r)
    return vals, rows


def fill_nan(metric, a):
    a = np.asarray(a, dtype=float)
    return np.where(np.isnan(a), NAN_AS[metric], a) if metric in NAN_AS else a


def summarize(out):
    vals, rows = load_raw(out)
    by_cell = {}
    for r in rows:
        by_cell.setdefault((r['metric'], float(r['p_local']), float(r['p_global'])), []).append(r)
    res = []
    for (m, pl, pg), rs in sorted(by_cell.items()):
        base_runs = [vals[k] for k in vals if k[0] == m and k[1] == 0 and k[2] == 0]
        if not base_runs:
            raise SystemExit('no no-flip run for %s' % m)
        base = fill_nan(m, np.mean(base_runs, axis=0))
        runs = np.array([vals[(m, pl, pg, int(r['seed']))] for r in rs])
        nan_items = int(np.isnan(runs).any(axis=0).sum())
        runs = fill_nan(m, runs)
        n_ok = (~np.isnan(runs)).sum(axis=0)
        item = np.where(n_ok > 0, np.where(np.isnan(runs), 0, runs).sum(axis=0) / np.maximum(n_ok, 1), np.nan)   # mean over seeds
        ok = ~np.isnan(item) & ~np.isnan(base)
        lo, hi = paired_ci(base[ok], item[ok]) if ok.any() else (float('nan'), float('nan'))
        seed_means = [float(x[~np.isnan(x)].mean()) for x in runs if (~np.isnan(x)).any()] or [float('nan')]
        res.append({'kv_dtype': 'bf16', 'p_local': '%.3e' % pl, 'p_global': '%.3e' % pg, 'metric': m,
                    'baseline': '%.6g' % base.mean(), 'mean': '%.6g' % float(np.nanmean(item)) if ok.any() else 'nan',
                    'delta': '%.6g' % float((item[ok] - base[ok]).mean()) if ok.any() else 'nan',
                    'ci_low': '%.6g' % lo, 'ci_high': '%.6g' % hi,
                    'within_noise': int(nan_items == 0 and lo <= 0 <= hi),
                    'seed_spread': '%.3g' % (max(seed_means) - min(seed_means)), 'n_seeds': len(rs), 'n_items': runs.shape[1],
                    'nan_items': nan_items,
                    'flipped_bits_local': int(np.mean([float(r['flipped_bits_local']) for r in rs])),
                    'flipped_bits_global': int(np.mean([float(r['flipped_bits_global']) for r in rs])),
                    'nonfinite_kv': int(np.mean([float(r['nonfinite_kv']) for r in rs])),
                    'perplexity': '%.5g' % math.exp(float(np.nanmean(item))) if m == 'nll' and ok.any() else ''})
    gp = os.path.join(out, 'grid.csv')
    grid = read_grid(gp) if os.path.exists(gp) else {}
    for r in res:
        r['cases'] = ';'.join(pair_names(grid, float(r['p_local']), float(r['p_global'])))
    path = os.path.join(out, 'quality_grid.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    return path, res


def cmd_summarize(a):
    path, res = summarize(a.out)
    bad = [r for r in res if not r['within_noise']]
    print('%d cells -> %s; %d outside noise' % (len(res), path, len(bad)))
    for r in res:
        print('%-4s pL %-9s pG %-9s %s delta %s CI [%s, %s] nan_items %s %s  %s' % (r['metric'], r['p_local'], r['p_global'],
              r['mean'], r['delta'], r['ci_low'], r['ci_high'], r['nan_items'], 'ok' if r['within_noise'] else 'CHANGED', r.get('cases', '')))


# ------------------------------------------------------------------------------------------------ run / check
def cmd_run(a):
    import evals
    import kv_faults as kf
    kf.ECC_WORD_BITS = int(getattr(a, 'ecc', 0) or 0)
    if kf.ECC_WORD_BITS: print('ECC: %d-bit words, single flips corrected' % kf.ECC_WORD_BITS, flush=True)
    grid = read_grid(a.grid)
    todo = cells(grid)
    todo = [c for i, c in enumerate(todo) if i % a.num_tasks == a.task_id]
    if a.task_id == 0 and (0.0, 0.0) not in todo:
        todo = [(0.0, 0.0)] + todo
    seeds = list(range(a.seeds))
    metrics = a.metrics.split(',')
    if a.smoke:
        todo = [(0.0, 0.0), (max(grid['local_kv']), max(grid['global_kv']))]
    raw = os.path.join(a.out, 'raw'); os.makedirs(raw, exist_ok=True)
    path = os.path.join(raw, 'cells_%d.csv' % a.task_id)
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {(r['metric'], float(r['p_local']), float(r['p_global']), int(r['seed'])) for r in csv.DictReader(f)}
    ev = evals.Evaluator(a.model, a.data, n_windows=a.windows, n_mmlu=a.mmlu, context=a.context, cont=a.cont, attn=a.attn,
                         limit=a.limit)
    fields = ['metric', 'p_local', 'p_global', 'seed', 'value', 'n_items', 'nan_items', 'flipped_bits_local', 'flipped_bits_global',
              'bits_local', 'bits_global', 'nonfinite_kv', 'seconds', 'per_item']
    new = not os.path.exists(path)
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        for m in metrics:
            for pl, pg in todo:
                for s in (seeds if (pl, pg) != (0.0, 0.0) else list(range(a.baseline_runs))):
                    if (m, float('%.3e' % pl), float('%.3e' % pg), s) in done:
                        continue
                    t0 = time.time()
                    out, st = ev.score(m, {'local_kv': pl, 'global_kv': pg}, seed=s)
                    for name_m, vals in out.items():          # mmlu also gives mmlu_nll from the same pass
                        name = '%s_%.3e_%.3e_s%d.npy' % (name_m, pl, pg, s)
                        np.save(os.path.join(raw, name), vals)
                        row = {'metric': name_m, 'p_local': '%.3e' % pl, 'p_global': '%.3e' % pg, 'seed': s,
                               'value': '%.6g' % float(np.nanmean(fill_nan(name_m, vals))) if not np.isnan(fill_nan(name_m, vals)).all() else 'nan',
                               'n_items': len(vals), 'nan_items': int(np.isnan(vals).sum()),
                               'flipped_bits_local': st['local_kv']['flipped'], 'flipped_bits_global': st['global_kv']['flipped'],
                               'bits_local': st['local_kv']['bits'], 'bits_global': st['global_kv']['bits'],
                               'nonfinite_kv': st['local_kv']['nonfinite'] + st['global_kv']['nonfinite'],
                               'seconds': '%.1f' % (time.time() - t0), 'per_item': name}
                        w.writerow(row); f.flush()
                        print(' '.join('%s=%s' % (k, row[k]) for k in fields[:9] + ['nonfinite_kv', 'seconds']), flush=True)
    if a.task_id == 0:
        with open(os.path.join(a.out, 'meta.json'), 'w') as f:
            json.dump(dict(ev.meta(), ecc_word_bits=kf.ECC_WORD_BITS), f, indent=1)


def cmd_check(a):
    import evals
    ev = evals.Evaluator(a.model, a.data, n_windows=2, n_mmlu=4, context=a.context, cont=a.cont, attn=a.attn)
    ev.check()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    f = sub.add_parser('fetch'); f.add_argument('--out', required=True)
    g = sub.add_parser('grid')
    g.add_argument('--step6', nargs='+', required=True, help="step 6 'steady' output directories (error_rates.csv, refresh_energy.csv)")
    g.add_argument('--out', required=True)
    g.add_argument('--n', type=int, default=6, help='non-zero rates per class')
    # KV bits one eval item holds: a 6,144-token window of Gemma 2 2B, 13 layers per class, 4 KiB per token and layer;
    # local layers keep only the last 4,096 tokens
    g.add_argument('--bits-local', type=float, default=4096 * 13 * 4096 * 8)
    g.add_argument('--bits-global', type=float, default=6144 * 13 * 4096 * 8)
    g.add_argument('--rates', default='', help='comma-separated rates to use for both classes instead')
    c = sub.add_parser('cases', help='one cell per step 6 configuration at its own rates (pairs.csv), instead of a grid')
    c.add_argument('--step6', nargs='+', required=True); c.add_argument('--out', required=True)
    c.add_argument('--designs', default='', help='regex on design tags, e.g. ^N04_kz1p5_h5000$')
    c.add_argument('--phases', default='decode'); c.add_argument('--configs', default='', help='e.g. C,D,E,F,G (default: all feasible)')
    c.add_argument('--pessimism', default='1,10', help='Eq 6 pessimism factors to include: 1, 2, 5, 10')
    for name in ('run', 'check'):
        r = sub.add_parser(name)
        r.add_argument('--data', required=True, help='directory written by fetch')
        r.add_argument('--model', default='google/gemma-2-2b-it')
        r.add_argument('--context', type=int, default=6144)
        r.add_argument('--cont', type=int, default=512)
        r.add_argument('--attn', default='eager')
        if name == 'run':
            r.add_argument('--grid', required=True); r.add_argument('--out', required=True)
            r.add_argument('--metrics', default='nll,mmlu')
            r.add_argument('--seeds', type=int, default=3)
            r.add_argument('--baseline-runs', type=int, default=2, help='no-flip runs (identical if the GPU is deterministic)')
            r.add_argument('--windows', type=int, default=40); r.add_argument('--mmlu', type=int, default=500)
            r.add_argument('--limit', type=int, default=0, help='cap items per metric (testing)')
            r.add_argument('--task_id', type=int, default=0); r.add_argument('--num_tasks', type=int, default=1)
            r.add_argument('--smoke', action='store_true', help='only the no-flip cell and the highest cell')
            r.add_argument('--ecc', type=int, default=0, help='ECC word size in bits (e.g. 64): single flips per word are corrected, 0 = none')
    s = sub.add_parser('summarize'); s.add_argument('--out', required=True)
    a = p.parse_args(argv)
    {'fetch': cmd_fetch, 'grid': cmd_grid, 'cases': cmd_cases, 'run': cmd_run, 'summarize': cmd_summarize, 'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
