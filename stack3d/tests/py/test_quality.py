"""Step 7 (quality grid): bit-flip math, grid construction, bootstrap and lookup. numpy only (no torch, no model)."""
import csv
import math
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'quality'))
import kv_faults as kf  # noqa: E402
import quality_grid as qg  # noqa: E402


# ------------------------------------------------------------------------------------------------ flips
def test_rate_zero_changes_nothing():
    a = np.arange(10000, dtype=np.uint16); b = a.copy()
    assert kf.flip_u16(b, 0.0, 1, 2, 3, 0) == 0
    assert np.array_equal(a, b)


def test_flipping_twice_restores_and_flip_count_matches_bits_changed():
    a = np.random.default_rng(0).integers(0, 1 << 16, 50000, dtype=np.uint16); b = a.copy()
    k = kf.flip_u16(b, 1e-3, 7, 0, 5, 1)
    assert k > 0
    changed = int(np.unpackbits((a ^ b).view(np.uint8)).sum())
    assert changed == k                                   # every planned flip lands on a distinct bit
    kf.flip_u16(b, 1e-3, 7, 0, 5, 1)
    assert np.array_equal(a, b)                           # same seed, same bits: XOR undoes it


def test_sign_bit_and_several_bits_in_one_element():
    pos = np.array([15, 0, 3, 16 + 15, 32 + 7], dtype=np.int64)
    idx, masks = kf.element_masks(pos)
    assert idx.tolist() == [0, 1, 2]
    assert masks.tolist() == [0x8009, 0x8000, 0x0080]
    a = np.zeros(3, dtype=np.uint16); a[idx] ^= masks
    assert a.tolist() == [0x8009, 0x8000, 0x0080]


def test_positions_are_distinct_and_dense_case_works():
    rng = np.random.default_rng(1)
    p = kf.distinct_positions(1000, 900, rng)
    assert len(p) == 900 and len(np.unique(p)) == 900 and p.max() < 1000
    p = kf.distinct_positions(10 ** 9, 20000, np.random.default_rng(2))
    assert len(np.unique(p)) == 20000


def test_flip_count_is_poisson():
    for n, p in ((10 ** 9, 3e-6), (10 ** 9, 2e-8), (10 ** 9, 3e-10)):      # normal approximation, exact, exact
        lam = n * p
        ks = np.array([kf.flip_count(n, p, u) for u in np.random.default_rng(1).random(4000)])
        assert abs(ks.mean() - lam) < 5 * math.sqrt(lam / len(ks)) + 1e-3
        assert abs(ks.var() / lam - 1) < 0.15
        if lam < 1:
            assert abs(np.mean(ks == 0) - math.exp(-lam)) < 0.03
    assert kf.flip_count(10 ** 9, 0, 0.9) == 0 and kf.flip_count(100, 1.0, 0.3) == 100


def test_flip_count_never_decreases_with_rate():
    rates = np.logspace(-12, -5, 60)
    for u in np.random.default_rng(2).random(300):
        ks = [kf.flip_count(10 ** 9, p, u) for p in rates]
        assert all(a <= b for a, b in zip(ks, ks[1:]))


def test_low_rates_are_nested_too():
    # about 0.02 and 0.06 flips per tensor: with independent counts most seeds would not nest
    for seed in range(200):
        small = kf.plan_flips(10 ** 6, 1.2e-9, seed, 0, 0, 0)
        big = kf.plan_flips(10 ** 6, 3.6e-9, seed, 0, 0, 0)
        assert big[2] >= small[2] and set(small[0].tolist()) <= set(big[0].tolist())


def test_larger_rate_flips_a_superset():
    small = kf.plan_flips(10 ** 6, 1e-4, 3, 1, 2, 0)
    big = kf.plan_flips(10 ** 6, 1e-3, 3, 1, 2, 0)
    a = np.zeros(10 ** 6, dtype=np.uint16); b = a.copy()
    a[small[0]] ^= small[1]; b[big[0]] ^= big[1]
    assert big[2] > small[2]
    assert np.all((a & ~b) == 0)                           # every bit set by the small rate is set by the big one


def test_seed_and_item_change_the_pattern():
    x = kf.plan_flips(10 ** 6, 1e-4, 1, 0, 0, 0)[0]
    assert not np.array_equal(x, kf.plan_flips(10 ** 6, 1e-4, 2, 0, 0, 0)[0])
    assert not np.array_equal(x, kf.plan_flips(10 ** 6, 1e-4, 1, 1, 0, 0)[0])
    assert np.array_equal(x, kf.plan_flips(10 ** 6, 1e-4, 1, 0, 0, 0)[0])


def test_bf16_nonfinite():
    one, inf, nan = 0x3F80, 0x7F80, 0x7FC1
    assert kf.bf16_nonfinite(np.array([one, inf, nan, 0xFF80, 0], dtype=np.uint16)) == 3


def test_layer_classes():
    cfg = types.SimpleNamespace(layer_types=['sliding_attention', 'full_attention'] * 3, num_hidden_layers=6)
    assert kf.layer_classes(cfg) == ['local_kv', 'global_kv'] * 3
    cfg = types.SimpleNamespace(num_hidden_layers=4)
    assert kf.layer_classes(cfg) == ['local_kv', 'global_kv', 'local_kv', 'global_kv']


# ------------------------------------------------------------------------------------------------ grid
def _write(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


@pytest.fixture
def step6(tmp_path):
    key = ['tag', 'case', 'placement', 'controller', 'config']
    err = []; energy = []
    # (tag, controller, can_keep_up, p_local, p_global)
    for tag, ctl, ok, pl, pg in [('S1', 'per_layer_relaxed', 1, 1e-9, 4e-8), ('S1', 'stack_wide', 1, 0, 0),
                                 ('S2', 'per_layer_relaxed', 1, 2e-14, 3e-6), ('HOT', 'per_layer_relaxed', 0, 0.3, 0.5)]:
        k = [tag, 'decode', 'interleaved', ctl, '']
        for c, p in (('weights', 0), ('local_kv', pl), ('global_kv', pg)):
            err.append(k + [c, 'relaxed', '%.4e' % p, '%.4e' % min(.5, 2 * p), '%.4e' % min(.5, 5 * p), '%.4e' % min(.5, 10 * p), '0'])
        energy.append(k + ['1', '1', '1', '1', '70', '0', ok, '3', '1'])
    _write(tmp_path / 'error_rates.csv', key + ['class', 'row_class', 'bit_error_rate', 'x2', 'x5', 'x10', 'flipped_bits_per_GB'], err)
    _write(tmp_path / 'refresh_energy.csv', key + ['refresh_W_total', 'refresh_W_vs_A', 'bandwidth_left_min', 'time_per_token_vs_A',
                                                   'hottest_dram_C', 'max_step', 'can_keep_up', 'iterations', 'converged'], energy)
    return tmp_path


def test_grid_drops_infeasible_rows_and_applies_floor(step6):
    obs = qg.observed_rates([str(step6)])
    assert max(obs['global_kv']) == pytest.approx(3e-5)     # x10 pessimism of the largest feasible rate; HOT is dropped
    assert max(obs['local_kv']) == pytest.approx(1e-8)
    g = qg.make_grid(obs, {'local_kv': 1e9, 'global_kv': 1e9}, n=6)
    assert g['local_kv'][1] == pytest.approx(1e-9)           # floor: one expected flip per item (1e9 bits) beats 2e-14
    assert g['global_kv'][1] == pytest.approx(4e-8)          # lowest observed rate is above the floor
    for c in ('local_kv', 'global_kv'):
        assert g[c][0] == 0 and len(g[c]) == 7
        assert g[c][-1] == pytest.approx(max(obs[c]))
        assert all(a < b for a, b in zip(g[c], g[c][1:]))


def test_grid_round_trips_through_csv(step6, tmp_path):
    g = qg.make_grid(qg.observed_rates([str(step6)]), {'local_kv': 1e9, 'global_kv': 1e9}, n=4)
    qg.write_grid(tmp_path / 'grid.csv', g, {'source': 'x'})
    assert qg.read_grid(tmp_path / 'grid.csv') == {c: pytest.approx(v) for c, v in g.items()}


# ------------------------------------------------------------------------------------------------ noise and lookup
def test_paired_bootstrap():
    rng = np.random.default_rng(0)
    base = rng.normal(2.0, 0.5, 200)
    same = qg.paired_ci(base, base + rng.normal(0, 1e-3, 200))
    assert same[0] < 0 < same[1]
    worse = qg.paired_ci(base, base + 0.2 + rng.normal(0, 0.05, 200))
    assert worse[0] > 0.15 and worse[1] < 0.25
    assert qg.paired_ci(base, base) == (0.0, 0.0)


def test_lookup_rounds_up():
    grid = {'local_kv': [0, 1e-9, 1e-7, 1e-5], 'global_kv': [0, 1e-8, 1e-6]}
    assert qg.lookup(grid, 0, 0) == (0, 0)
    assert qg.lookup(grid, 5e-10, 1e-8) == (1e-9, 1e-8)
    assert qg.lookup(grid, 2e-9, 1e-12) == (1e-7, 1e-8)
    with pytest.raises(ValueError):
        qg.lookup(grid, 1e-3, 0)                             # above the grid: not covered


def _raw(out, metric, pl, pg, seed, vals):
    raw = out / 'raw'; raw.mkdir(exist_ok=True)
    name = '%s_%.3e_%.3e_s%d.npy' % (metric, pl, pg, seed)
    np.save(raw / name, np.asarray(vals, dtype=float))
    path = raw / 'cells_0.csv'; new = not path.exists()
    with open(path, 'a', newline='') as f:
        w = csv.writer(f)
        if new:
            w.writerow(['metric', 'p_local', 'p_global', 'seed', 'flipped_bits_local', 'flipped_bits_global', 'nonfinite_kv', 'per_item'])
        w.writerow([metric, '%.3e' % pl, '%.3e' % pg, seed, 0, 0, 0, name])


def test_summarize_nan_rules(tmp_path):
    rng = np.random.default_rng(0)
    base_nll = rng.normal(2.5, 0.3, 50); base_acc = (rng.random(50) < 0.5).astype(float)
    for s in (0, 1):
        _raw(tmp_path, 'nll', 0, 0, s, base_nll); _raw(tmp_path, 'mmlu', 0, 0, s, base_acc)
    for s in range(3):
        _raw(tmp_path, 'nll', 1e-9, 0, s, base_nll + rng.normal(0, 1e-4, 50))          # tiny noise: within noise
        bad = base_nll + 0.3; bad[s] = np.nan                                            # one NaN item per seed
        _raw(tmp_path, 'nll', 1e-3, 1e-3, s, bad)
        nan_acc = base_acc.copy(); nan_acc[base_acc == 0] = np.nan                       # NaN only where already wrong
        _raw(tmp_path, 'mmlu', 1e-3, 1e-3, s, nan_acc)
    _, res = qg.summarize(str(tmp_path))
    r = {(x['metric'], float(x['p_local'])): x for x in res}
    assert r[('nll', 0.0)]['within_noise'] == 1 and float(r[('nll', 0.0)]['delta']) == 0
    assert r[('nll', 1e-9)]['within_noise'] == 1
    big = r[('nll', 1e-3)]
    assert big['nan_items'] == 3 and big['within_noise'] == 0
    assert float(big['delta']) == pytest.approx(0.3, abs=1e-9)                          # NaN seeds left out of the item mean
    acc = r[('mmlu', 1e-3)]
    assert acc['nan_items'] == int((base_acc == 0).sum()) and acc['within_noise'] == 0   # same accuracy, but NaN outputs
    assert float(acc['delta']) == 0


# ------------------------------------------------------------------------------------------------ cases and ECC
def test_cases_from_step6_at_their_own_rates(step6, tmp_path):
    out = tmp_path / 'cases'
    qg.main(['cases', '--step6', str(step6), '--out', str(out), '--pessimism', '1,10'])
    g = qg.read_grid(out / 'grid.csv')
    names = {n: (pl, pg) for n, pl, pg in g['pairs']}
    assert names['S1/decode/interleaved+per_layer_relaxed/x1'] == pytest.approx((1e-9, 4e-8))
    assert names['S1/decode/interleaved+per_layer_relaxed/x10'] == pytest.approx((1e-8, 4e-7))
    assert not any(n.startswith('HOT/') for n in names)                         # cannot keep up: not a physical configuration
    assert not any('stack_wide' in n for n in names)                            # no relaxed rows: rates are 0, nothing to test
    cs = qg.cells(g)
    assert len(cs) == len(names) and (0.0, 0.0) not in cs and all(pl > 0 or pg > 0 for pl, pg in cs)
    assert qg.pair_names(g, 1e-9, 4e-8) == ['S1/decode/interleaved+per_layer_relaxed/x1']
    with pytest.raises(SystemExit):                                              # nothing matches: say so instead of an empty run
        qg.main(['cases', '--step6', str(step6), '--out', str(tmp_path / 'c2'), '--configs', 'nonsense'])
    qg.main(['cases', '--step6', str(step6), '--out', str(tmp_path / 'c3'), '--designs', '^S2$', '--pessimism', '1'])
    assert [n for n, _, _ in qg.read_grid(tmp_path / 'c3' / 'grid.csv')['pairs']] == ['S2/decode/interleaved+per_layer_relaxed/x1']


def test_ecc_keeps_only_double_hits_per_word():
    pos = np.array([0, 5, 64, 130, 131, 200, 1000, 1023], dtype=np.int64)
    kept = kf.ecc_filter(pos, 64)
    assert kept.tolist() == [0, 5, 130, 131, 1000, 1023]                        # words 0, 2 and 15 hit twice; 64 and 200 alone
    assert kf.ecc_filter(pos, 0).tolist() == pos.tolist()
    assert kf.ecc_filter(pos[:1], 64).size == 0
    # through plan_flips: with ECC the flipped bits are a subset of the raw flips, and far fewer at a sparse rate
    arr0 = np.zeros(1 << 20, dtype=np.uint16)
    a = arr0.copy(); k_raw = kf.flip_u16(a, 1e-4, 1, 2, 3, 0)
    kf.ECC_WORD_BITS = 64
    try:
        b = arr0.copy(); k_ecc = kf.flip_u16(b, 1e-4, 1, 2, 3, 0)
    finally:
        kf.ECC_WORD_BITS = 0
    assert 0 < k_ecc < k_raw / 10 and np.all((b & ~a) == 0)                   # ECC flips are a subset of the raw flips
    # expected double-hit words at p: n_words * C(64,2) p^2 ~ 2016 p^2 per word
    n_words = (1 << 20) * 16 // 64
    assert k_ecc == pytest.approx(2 * n_words * 2016 * 1e-8, rel=0.5)
