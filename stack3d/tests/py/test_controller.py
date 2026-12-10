"""Tests for the step 6 controller (stack3d/controller/controller.py). pytest, or run this file directly.

Three kinds of checks:
  1. every equation against numbers worked out by hand
  2. the whole solver against a second, deliberately naive implementation written with plain loops
  3. properties that must hold for every design, placement and controller (conservation, safety, ordering)
Designs are small (2 mm grid) step 2 networks in stack3d/tests/data/nets. Layer capacity is set to 16 GB here so the
hand-worked placements below hold; the controller's default is the power model's 4 GB.
"""
import copy, csv, itertools, math, os, sys, tempfile
import pytest
np = pytest.importorskip('numpy')
pytest.importorskip('scipy')

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'controller'))
import controller as C  # noqa: E402
from thermal_model import StackModel  # noqa: E402

NET = os.environ.get('STACK3D_TEST_NETS', os.path.join(HERE, '..', 'data', 'nets'))


def params(**over):
    P = C.load_params(); P['power']['stack']['layer_capacity_bytes'] = 16e9
    P['placement']['random_units'] = {'local_kv': 13, 'global_kv': 13}     # Gemma 2 2B: 13 attention layers per KV class
    for k, v in over.items():
        sec, key = k.split('__'); (P['power'][sec[6:]] if sec.startswith('power_') else P[sec])[key] = v
    return P


P0 = params()
TRAFFIC_CSV = """class,stored_GB,bytes_per_step_GB,gap_s,share
weights,5.2,5.2,0.03,1.0
local_kv,3.25,0.8125,0.03,0.25
local_kv,3.25,0.8125,30,0.75
global_kv,3.25,1.625,0.03,0.5
global_kv,3.25,1.625,30,0.5
"""


def _write(text, suffix='.csv'):
    f = tempfile.NamedTemporaryFile('w', suffix=suffix, delete=False); f.write(text); f.close(); return f.name


TRAFFIC = C.read_traffic(_write(TRAFFIC_CSV))
BG = 8 * 0.10 * 1.1                                                   # power model background: channels x IDD3N x VDD
DECODE = C.Case('decode', 300.0, 30.0, BG, {'weights': 4.0, 'local_kv': 1.0, 'global_kv': 1.5})
PREFILL = C.Case('prefill', 400.0, 30.0, BG, {'weights': 2.0, 'local_kv': 1.0, 'global_kv': 1.0})
IDLE = C.Case('idle', 100.0, 10.0, BG, {'weights': 0.0, 'local_kv': 0.0, 'global_kv': 0.0})
_models = {}


def model(tag):
    if tag not in _models: _models[tag] = StackModel(os.path.join(NET, tag + '.npz'))
    return _models[tag]


def close(a, b, rel=1e-9, ab=1e-12):
    return abs(a - b) <= ab + rel * max(abs(a), abs(b))


# ------------------------------------------------------------------ 1. equations by hand
def test_eq1_refresh_interval():
    for t, k, us in ((20, 0, 3.9), (80, 0, 3.9), (85.0, 0, 3.9), (85.01, 1, 1.95), (91, 1, 1.95), (95.0, 1, 1.95), (95.01, 2, 0.975), (97, 2, 0.975),
                     (105.0, 2, 0.975), (105.5, 3, 0.4875), (125.0, 4, 0.24375)):
        assert int(C.refresh_step(t, P0)) == k, (t, k)
        assert close(float(C.trefi_ns(C.refresh_step(t, P0), P0)), us * 1e3), t
    assert list(C.refresh_step(np.array([70.0, 86.0, 99.0]), P0)) == [0, 1, 2]
    P = params(); P['dram']['degC_per_doubling'] = 20.0          # the automotive-style schedule: 2x from 85, 4x from 105
    assert [int(C.refresh_step(t, P)) for t in (85, 86, 105, 106, 125, 126)] == [0, 1, 1, 2, 2, 3]


def test_eq2_busy_fraction():
    assert close(float(C.busy_fraction(1, P0)), 280.0 / 1950.0)          # 91 C: 14.4 % of the time is refresh
    assert abs(float(C.busy_fraction(1, P0)) - 0.144) < 5e-4
    assert abs(float(C.busy_fraction(0, P0)) - 0.072) < 5e-4             # relaxed rows held at 3.9 us: 7.2 %
    assert float(C.busy_fraction(4, P0)) > 1.0                           # 16x the base rate: refresh alone needs more than all the time


def test_eq5_refresh_power():
    w = float(C.refresh_watts_per_layer(C.busy_fraction(0, P0), P0))
    assert close(w, 8 * 0.25 * 1.1 * 280e-9 / 3.9e-6)                    # 158 mW per die (8 channels) at the base rate
    assert close(float(C.refresh_watts_per_layer(C.busy_fraction(1, P0), P0)), 2 * w)       # twice the rate, twice the energy
    tau = 10.0                                                           # Eq 5 as written: E = (tau / tREFI)(IDD5B - IDD3N) VDD tRFC, per channel
    assert close(w * tau, 8 * (tau / 3.9e-6) * 0.25 * 1.1 * 280e-9)
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'power'))
    import power_model as pm                                              # the same number as the power model's own refresh term
    trefi = {l: (3900.0, 3900.0) for l in range(4)}
    assert all(close(x, w) for x in pm.refresh_power(P0['power']['stack'] | {'n_layers': 4}, P0['power']['dram'], trefi, [0.0] * 4))
    P = params(power_stack__channels_per_layer=12)                       # an H200 config: 48 channels / 4 dies
    assert close(float(C.refresh_watts_per_layer(C.busy_fraction(0, P), P)), 1.5 * w)


def test_eq6_failure_curve():
    f = lambda m: float(C.fail_fraction(m, P0))
    assert f(0.3) == 0.0 and f(1.0) == 0.0                               # at or inside the specified window: no failures
    assert close(f(2.0), 1.1e-10) and close(f(4.0), 3.6e-9)              # the two RAIDR points
    bits_32GB = 32 * 8 * 2 ** 30                                         # RAIDR's 32 GB DRAM
    assert close(f(4.0) * bits_32GB, 989.6, rel=1e-3)                    # about 1000 cells
    assert close(f(2.0) * bits_32GB, 30.2, rel=1e-2)                     # about 30 cells
    xs = np.linspace(0.1, 300, 4000); ys = C.fail_fraction(xs, P0)
    assert (np.diff(ys) >= 0).all() and ys.max() <= 0.5                  # never decreases, never above one half
    # equation-sheet example: relaxed row with a 64 ms wait, 20 C above the base temperature -> like 256 ms at base -> 8 windows of 32 ms
    m = float(C.wait_multiple(64.0, 105.0, P0))
    assert close(m, 8.0)
    assert close(float(C.wait_multiple(32.0, 85.0, P0)), 1.0) and close(float(C.wait_multiple(16.0, 95.0, P0)), 1.0)


def test_eq4_time_per_token():
    m = model('N08_kz10_h10000'); N = m.N
    per_layer_bytes = (5.2 + 0.8125 + 1.625) / N                         # interleaved: every layer serves one eighth of every class
    r = C.solve_steady(m, P0, TRAFFIC, DECODE, 'interleaved', 'stack_wide')
    assert close(r['time_per_token'], per_layer_bytes / (1 - r['rho'].max()))            # stack-wide: every layer loses the same share
    q = C.solve_steady(m, P0, TRAFFIC, DECODE, 'interleaved', 'per_region')
    assert close(q['time_per_token'], per_layer_bytes / (1 - q['rho'].max())) and q['time_per_token'] < r['time_per_token']
    e = C.solve_steady(m, P0, TRAFFIC, DECODE, 'all_kv_hot', 'stack_wide')                 # all KV in one layer: that layer carries far more bytes
    kv_layer = int(np.argmax(e['cells'].per_layer(e['alloc']['global_kv'])))
    bytes_hot = 0.8125 + 1.625 + 5.2 * e['cells'].per_layer(e['alloc']['weights'])[kv_layer] / 5.2
    assert close(e['time_per_token'], bytes_hot / (1 - e['rho'][kv_layer])) and e['time_per_token'] > 2 * r['time_per_token']
    cells = r['cells']; rho = np.full(N, 1.2)                                              # a layer that cannot keep up: no finite answer
    assert C.time_per_token(r['alloc'], rho, cells, TRAFFIC) == float('inf')


def test_refresh_heat_is_part_of_the_solution():
    """Pick the logic power so that, before refresh heat is counted, the hottest DRAM spot sits just under 95 C.
    Refresh heat then pushes it over, and the solver has to come back with the next step up."""
    m = model('N08_kz10_h10000')
    def at_base_rate(pc):                                                # temperatures if every row were refreshed at the base rate
        r = C.solve_steady(m, P0, TRAFFIC, ('x', pc, 30.0, 3.0), 'interleaved', 'stack_wide'); z = np.zeros(r['cells'].n, dtype=int)
        base = C.refresh_load(z, z, r['strong_GB'], r['relaxed_GB'], r['cells'], P0)[2]
        return m.steady(m.watts(pc, 30.0, r['access_W'] + base))
    lo, hi = 100.0, 400.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if at_base_rate(mid)[m.nd:].max() < 94.95: lo = mid
        else: hi = mid
    r = C.solve_steady(m, P0, TRAFFIC, ('x', lo, 30.0, 3.0), 'interleaved', 'stack_wide')
    cold_T = at_base_rate(lo)
    assert 94.9 < cold_T[m.nd:].max() < 95.0                             # with base-rate refresh heat only: step 1 would do
    assert r['converged'] and int(r['ks'].max()) == 2 and r['iterations'] == 3           # the heat of step 1 pushes it over 95 C: step 2
    assert np.allclose(r['T'], m.steady(m.watts(lo, 30.0, r['access_W'] + r['refresh_W'])))
    assert r['T'][m.nd:].max() > 95.0 and (r['T'] > cold_T).all()
    for tag in ('N04_kz10_h10000', 'N12_kz3_h10000'):                                    # the reported temperatures always include the refresh heat
        mm = model(tag)
        for ct in C.CONTROLLERS:
            q = C.solve_steady(mm, P0, TRAFFIC, PREFILL, 'all_kv_hot', ct)
            assert np.allclose(q['T'], mm.steady(mm.watts(400.0, 30.0, q['access_W'] + q['refresh_W'])), rtol=0, atol=1e-10)
            again = C.refresh_load(q['ks'], q['kr'], q['strong_GB'], q['relaxed_GB'], q['cells'], P0)
            assert np.allclose(again[2], q['refresh_W'])


def test_strong_rows_never_wait_too_long():
    """A strong row refreshed at the step its temperature asks for never waits longer than one specified window."""
    for t in np.linspace(20, 140, 481):
        k = int(C.refresh_step(t, P0)); win = P0['dram']['window_base_ms'] / 2 ** k
        assert float(C.wait_multiple(win, t, P0)) <= 1.0 + 1e-9, t
        assert float(C.fail_fraction(C.wait_multiple(win, t, P0), P0)) == 0.0


# ------------------------------------------------------------------ 2. independent re-computation
def naive(m, P, traffic, case, placement, controller, scheme, granularity):
    """Same job as controller.solve_steady, written the slow obvious way: explicit loops, own bookkeeping, 60 plain passes."""
    pc, ps = case.compute_W, case.sram_W
    st, dr = P['power']['stack'], P['power']['dram']
    cap_layer = st['layer_capacity_bytes'] / 1e9
    reg = [(int(l.split('_')[1]) - 1, nm, idx) for l, nm, idx in m.regions(scheme) if l.startswith('dram_')]
    ncell = len(reg); caps = [len(idx) / m.nd * cap_layer for _, _, idx in reg]
    r = C.solve_steady(m, P, traffic, case, placement, controller, scheme, granularity)     # only its placement is borrowed
    alloc = {c: [float(v) for v in r['alloc'][c]] for c in C.CLASSES}
    relaxed_classes = P['controller']['relaxed_classes'] if controller.endswith('_relaxed') else []
    acc = []
    for l in range(m.N):                                                # background + each class's read/write power x its share on the die
        w = case.bg_W
        for c in C.CLASSES:
            on_l = sum(alloc[c][j] for j in range(ncell) if reg[j][0] == l)
            w += case.class_W[c] * on_l / sum(alloc[c])
        acc.append(w)
    ref = [0.0] * m.N
    for _ in range(60):
        T = m.steady(m.watts(pc, ps, [acc[l] + ref[l] for l in range(m.N)]))
        hot = [max(T[i] for i in idx) for _, _, idx in reg]
        ks = []
        for j in range(ncell):
            if controller == 'stack_wide': t = max(hot)
            elif controller.startswith('per_layer'): t = max(hot[i] for i in range(ncell) if reg[i][0] == reg[j][0])
            else: t = hot[j]
            k = 0
            while 85.0 + 10.0 * k < t - 1e-9: k += 1
            ks.append(k)
        kr = [min(k, P['controller']['relaxed_cap_steps']) if controller.endswith('_relaxed') else k for k in ks]
        rho = [0.0] * m.N
        for j in range(ncell):
            rel = sum(alloc[c][j] for c in relaxed_classes)
            rho[reg[j][0]] += ((caps[j] - rel) * 2 ** ks[j] + rel * 2 ** kr[j]) / cap_layer * dr['trfc_ns'] / st['trefi_ns']
        ref = [st['channels_per_layer'] * dr['idd5b_minus_idd3n_a'] * dr['vdd'] * min(x, 1.0) for x in rho]
    p = {}
    (m1, f1), (m2, f2) = P['retention']['anchors']; a = math.log(f2 / f1) / math.log(m2 / m1)
    for c in C.CLASSES:
        tot = sum(alloc[c]); acc_p = 0.0
        for j in range(ncell):
            if alloc[c][j] <= 0: continue
            k = kr[j] if c in relaxed_classes else ks[j]
            for idle_s, sh in traffic[c]['idle']:
                wait = min(32.0 / 2 ** k, idle_s * 1000.0); s = 0.0
                for i in reg[j][2]:
                    mm = wait / 32.0 * 2 ** ((T[i] - 85.0) / 10.0)
                    s += min(0.5, f1 * (mm / m1) ** a) if mm > 1.0 + 1e-12 else 0.0
                acc_p += alloc[c][j] / tot * sh * s / len(reg[j][2])
        p[c] = acc_p
    return {'ks': ks, 'kr': kr, 'rho': rho, 'refresh_W': ref, 'p': p, 'acc': acc}, r


def test_against_naive_implementation():
    n = 0
    for tag, case, scheme in (('N04_kz10_h10000', DECODE, 'hotcool'), ('N08_kz10_h10000', DECODE, 'hotcool'), ('N08_kz3_h20000', PREFILL, 'hotcool'),
                              ('N04_kz10_h10000', PREFILL, 'tiles4'), ('N08_kz10_h10000_logictop', PREFILL, 'hotcool'), ('N12_kz3_h10000', DECODE, 'hotcool'), ('N02_kz1p5_h5000', IDLE, 'hotcool')):
        m = model(tag)
        for pl, ct in itertools.product(C.PLACEMENTS, C.CONTROLLERS):
            gran = 'region' if ct.startswith('per_region') else 'layer'
            ref, r = naive(m, P0, TRAFFIC, case, pl, ct, scheme, gran)
            if not r['converged']: continue
            assert ref['ks'] == [int(x) for x in r['ks']] and ref['kr'] == [int(x) for x in r['kr']], (tag, pl, ct)
            assert np.allclose(ref['rho'], r['rho'], rtol=1e-10, atol=1e-13), (tag, pl, ct)
            assert np.allclose(ref['refresh_W'], r['refresh_W'], rtol=1e-10, atol=1e-13), (tag, pl, ct)
            assert np.allclose(ref['acc'], r['access_W'], rtol=1e-10), (tag, pl, ct)
            for c in C.CLASSES: assert close(ref['p'][c], r['p'][c], rel=1e-8, ab=1e-22), (tag, pl, ct, c)
            n += 1
    assert n >= 200, n


# ------------------------------------------------------------------ 3. properties
def all_results(tag, case, P=P0, scheme='hotcool', traffic=TRAFFIC):
    m = model(tag)
    return {(pl, ct): C.solve_steady(m, P, traffic, case, pl, ct, scheme) for pl in C.PLACEMENTS for ct in C.CONTROLLERS}


TAGS = ['N01_kz10_h10000', 'N02_kz1p5_h5000', 'N04_kz10_h10000', 'N04_kz1p5_h2500', 'N04_kz100_h80000', 'N06_kz5_h20000', 'N08_kz10_h10000',
        'N08_kz10_h10000_logictop', 'N08_kz10_h10000_fpuniform', 'N08_kz10_h10000_fpcenter', 'N12_kz31_h40000', 'N12_kz3_h10000']


def test_placement_conserves_data_and_capacity():
    for tag in TAGS:
        m = model(tag)
        for scheme in ('hotcool', 'tiles4', 'die'):
            cells = C.Cells(m, scheme, P0); t = cells.tmax(m.steady(m.nominal))
            assert close(cells.cap.sum(), m.N * P0['power']['stack']['layer_capacity_bytes'] / 1e9)
            for pl in C.PLACEMENTS:
                for gran in ('layer', 'region'):
                    a = C.make_placement(pl, cells, TRAFFIC, t, P0, gran)
                    for c in C.CLASSES:
                        assert (a[c] >= -1e-12).all() and close(a[c].sum(), TRAFFIC[c]['stored_GB'], rel=1e-9), (tag, pl, c)
                    assert (sum(a.values()) <= cells.cap + 1e-9).all(), (tag, scheme, pl, gran)


def test_hot_placements_really_use_the_hottest_cells():
    m = model('N08_kz10_h10000'); cells = C.Cells(m, 'hotcool', P0); t = cells.tmax(m.steady(m.nominal))
    tl = np.array([t[cells.layer == l].max() for l in range(m.N)])
    a = C.make_placement('all_kv_hot', cells, TRAFFIC, t, P0, 'layer')
    kv = cells.per_layer(a['local_kv'] + a['global_kv'])
    assert kv[np.argmax(tl)] == kv.max() and close(kv.sum(), 6.5)                          # 6.5 GB of KV fits in one 16 GB layer: all of it sits in the hottest
    assert close(kv[np.argmax(tl)], 6.5)
    a = C.make_placement('all_kv_hot', cells, TRAFFIC, t, P0, 'region')
    assert close((a['local_kv'] + a['global_kv'])[np.argmax(t)], 6.5)                      # region granularity: the single hottest cell (11.2 GB) holds it
    a = C.make_placement('weights_striped_kv_hot', cells, TRAFFIC, t, P0, 'layer')
    assert np.allclose(cells.per_layer(a['weights']), 5.2 / m.N)                           # weights: the same amount in every layer
    a = C.make_placement('kv_hot_regions', cells, TRAFFIC, t, P0)
    for c in C.CLASSES: assert np.allclose(cells.per_layer(a[c]), TRAFFIC[c]['stored_GB'] / m.N)       # every class balanced across layers
    hot_cells = np.array([nm == 'over_compute' for nm in cells.name])
    assert close((a['local_kv'] + a['global_kv'])[hot_cells].sum(), 6.5)                   # and all KV over the compute block
    big = copy.deepcopy(TRAFFIC); big['global_kv']['stored_GB'] = 40.0                     # more than two layers: spills in order of temperature
    a = C.make_placement('global_kv_hot', cells, big, t, P0, 'layer'); g = cells.per_layer(a['global_kv']); order = np.argsort(-tl)
    assert close(g[order[0]], 16.0) and close(g[order[1]], 16.0) and close(g[order[2]], 8.0) and close(g[order[3:]].sum(), 0.0)
    try:
        huge = copy.deepcopy(TRAFFIC); huge['weights']['stored_GB'] = 1000.0
        C.make_placement('interleaved', cells, huge, t, P0); assert False, 'should not fit'
    except ValueError: pass


def test_cold_placement_mirrors_hot():
    m = model('N08_kz10_h10000'); cells = C.Cells(m, 'hotcool', P0); t = cells.tmax(m.steady(m.nominal))
    tl = np.array([t[cells.layer == l].max() for l in range(m.N)])
    hot = C.make_placement('all_kv_hot', cells, TRAFFIC, t, P0, 'layer'); cold = C.make_placement('all_kv_cold', cells, TRAFFIC, t, P0, 'layer')
    kv = lambda a: cells.per_layer(a['local_kv'] + a['global_kv'])
    assert close(kv(hot)[np.argmax(tl)], 6.5) and close(kv(cold)[np.argmin(tl)], 6.5)            # all KV in the hottest / in the coolest layer
    assert np.argmax(tl) != np.argmin(tl) and close(kv(cold)[np.argmax(tl)], 0.0)
    cold_r = C.make_placement('all_kv_cold', cells, TRAFFIC, t, P0, 'region')
    assert close((cold_r['local_kv'] + cold_r['global_kv'])[np.argsort(t)[:2]].sum(), 6.5)       # region granularity: the coolest cells first
    big = copy.deepcopy(TRAFFIC); big['global_kv']['stored_GB'] = 40.0                           # spills from the coolest layer upwards
    g = cells.per_layer(C.make_placement('all_kv_cold', cells, big, t, P0, 'layer')['global_kv']); order = np.argsort(tl)
    assert close(g[order[0]], 16.0) and close(g[order[1]], 16.0) and close(g[order[2]], 8.0) and close(g[order[3:]].sum(), 0.0)
    # with a per-layer controller, KV that sits cold is refreshed no more often than KV that sits hot, so it is never exposed longer
    for tag in ('N08_kz10_h10000', 'N12_kz3_h10000'):
        mm = model(tag)
        h = C.solve_steady(mm, P0, TRAFFIC, PREFILL, 'all_kv_hot', 'per_layer_relaxed'); c = C.solve_steady(mm, P0, TRAFFIC, PREFILL, 'all_kv_cold', 'per_layer_relaxed')
        assert c['p']['global_kv'] <= h['p']['global_kv'] and c['p']['local_kv'] <= h['p']['local_kv'], tag
        assert h['p']['global_kv'] > 0


def test_random_placement():
    m = model('N08_kz10_h10000'); cells = C.Cells(m, 'hotcool', P0); t = cells.tmax(m.steady(m.nominal))
    tl = np.array([t[cells.layer == l].max() for l in range(m.N)]); hottest = int(np.argmax(tl))
    for name, hot, rnd in (('global_kv_hot_local_random', 'global_kv', 'local_kv'), ('local_kv_hot_global_random', 'local_kv', 'global_kv')):
        d = {}; a = C.make_placement(name, cells, TRAFFIC, t, P0, 'layer', d)
        ref = C.make_placement(hot + '_hot', cells, TRAFFIC, t, P0, 'layer')
        assert np.allclose(a[hot], ref[hot]) and close(cells.per_layer(a[hot])[hottest], 3.25)     # the hot class: exactly as in <class>_hot
        where = d['units'][rnd]; piece = 3.25 / 13
        assert list(d['units']) == [rnd] and len(where) == 13 and all(0 <= l < m.N for l in where)
        assert np.allclose(cells.per_layer(a[rnd]), np.bincount(where, minlength=m.N) * piece)     # every piece whole on the die it drew
        assert len(set(where)) > 1                                                                 # 13 draws over 8 dies: not all on one
        assert np.allclose(cells.per_layer(a['weights']), 5.2 * (16.0 - cells.per_layer(a[hot] + a[rnd])) / (128.0 - 6.5))   # weights: evenly over what is free
        # the seed: same seed same placement, name_s<seed> = placement.random_seed, another seed another placement
        d2 = {}; b = C.make_placement(name, cells, TRAFFIC, t, P0, 'layer', d2)
        assert d2 == d and all(np.array_equal(a[c], b[c]) for c in C.CLASSES)
        d0 = {}; C.make_placement(name + '_s0', cells, TRAFFIC, t, P0, 'layer', d0); assert d0 == d
        P = params(); P['placement']['random_seed'] = 7
        d7, d7s = {}, {}; C.make_placement(name, cells, TRAFFIC, t, P, 'layer', d7); C.make_placement(name + '_s7', cells, TRAFFIC, t, P0, 'layer', d7s)
        assert d7 == d7s and d7 != d
        dr = {}; ar = C.make_placement(name, cells, TRAFFIC, t, P0, 'region', dr)                    # per-region controllers: the same dies
        assert dr == d and np.allclose(cells.per_layer(ar[rnd]), cells.per_layer(a[rnd]))
        # over many seeds a die gets the random class in proportion to its free space (here: the hot class takes 12 of 16 GB of one die)
        big = copy.deepcopy(TRAFFIC); big[hot]['stored_GB'] = 12.0
        free = np.full(m.N, 16.0); free[hottest] -= 12.0
        mean = np.mean([cells.per_layer(C.make_placement('%s_s%d' % (name, s), cells, big, t, P0)[rnd]) for s in range(400)], axis=0) / 3.25
        assert np.abs(mean - free / free.sum()).max() < 0.02 and mean[hottest] < 0.06, mean
    # the number of pieces: placement.random_units, else the attention layers that come with the run; neither is an error
    P = params(); P['placement']['random_units'] = {'local_kv': 0, 'global_kv': 0}
    try: C.make_placement('global_kv_hot_local_random', cells, TRAFFIC, t, P); assert False, 'no number of pieces'
    except ValueError as e: assert 'random_units' in str(e)
    tr = copy.deepcopy(TRAFFIC); tr['local_kv']['attn_layers'] = 15; d = {}
    C.make_placement('global_kv_hot_local_random', cells, tr, t, P, 'layer', d); assert len(d['units']['local_kv']) == 15
    P['placement']['random_units']['local_kv'] = 4; d = {}
    C.make_placement('global_kv_hot_local_random', cells, tr, t, P, 'layer', d); assert len(d['units']['local_kv']) == 4
    # a piece only goes where it fits whole; when no die has room for one, it is spread over what is left
    full = copy.deepcopy(TRAFFIC); full['global_kv']['stored_GB'] = 100.0; full['local_kv']['stored_GB'] = 26.0; full['weights']['stored_GB'] = 1.0
    P = params(); P['placement']['random_units'] = {'local_kv': 2, 'global_kv': 13}; d = {}
    a = C.make_placement('global_kv_hot_local_random', cells, full, t, P, 'layer', d)                # 100 GB of global KV leaves 12 + 16 GB free: one 13 GB piece fits
    assert d['units']['local_kv'][1] == -1 and d['units']['local_kv'][0] >= 0 and close(a['local_kv'].sum(), 26.0) and (sum(a.values()) <= cells.cap + 1e-9).all()
    assert C.split_placement('local_kv_hot_global_random_s12') == ('local_kv_hot_global_random', 12) and C.split_placement('all_kv_hot') == ('all_kv_hot', None)
    assert C.with_seeds(['interleaved', 'global_kv_hot_local_random', 'local_kv_hot_global_random_s9'], [0, 3]) == \
        ['interleaved', 'global_kv_hot_local_random_s0', 'global_kv_hot_local_random_s3', 'local_kv_hot_global_random_s9']
    assert C.with_seeds(list(C.PLACEMENTS), []) == list(C.PLACEMENTS)
    try: C.make_placement('all_kv_warm', cells, TRAFFIC, t, P0); assert False
    except ValueError: pass


def test_properties_of_every_solution():
    count = 0
    for tag in TAGS:
        for case in (DECODE, PREFILL, IDLE):
            R = all_results(tag, case); m = model(tag)
            for (pl, ct), r in R.items():
                cells = r['cells']; count += 1
                assert r['converged'], (tag, case.name, pl, ct)
                # the applied rate covers the temperature it produces, in every cell
                unit_t = cells.tmax(r['T'])
                if ct == 'stack_wide': unit_t = np.full(cells.n, unit_t.max())
                elif ct.startswith('per_layer'): unit_t = np.array([unit_t[cells.layer == l].max() for l in cells.layer])
                assert (r['ks'] >= C.refresh_step(unit_t, P0)).all(), (tag, pl, ct)
                assert (r['kr'] <= r['ks']).all()
                assert close(r['access_W'].sum(), m.N * case.bg_W + sum(case.class_W.values()), rel=1e-9)   # read/write power is only redistributed
                assert np.allclose(r['rho'], P0['power']['dram']['trfc_ns'] / r['trefi_eff_ns'])     # Eq 2 with the effective interval
                assert close((r['strong_GB'] + r['relaxed_GB']).sum(), cells.cap.sum())              # every row is in exactly one group
                assert r['p']['weights'] == 0.0, (tag, pl, ct)                                       # weights are never exposed
                if not ct.endswith('_relaxed'): assert r['p']['local_kv'] == 0.0 and r['p']['global_kv'] == 0.0
                assert (r['T'] >= m.steady(m.watts(case.compute_W, case.sram_W, r['access_W'])) - 1e-9).all()   # refresh heat only warms
            for pl in C.PLACEMENTS:                                                                  # finer or relaxed control never costs more refresh
                e = {ct: R[(pl, ct)]['refresh_W'].sum() for ct in C.CONTROLLERS}
                assert e['stack_wide'] >= e['per_layer'] - 1e-9 >= e['per_layer_relaxed'] - 2e-9, (tag, case.name, pl, e)
                assert e['per_region'] >= e['per_region_relaxed'] - 1e-9, (tag, case.name, pl, e)
                same_gran = {ct: C.solve_steady(m, P0, TRAFFIC, case, pl, ct, 'hotcool', 'layer')['refresh_W'].sum() for ct in ('per_layer', 'per_region')}
                assert same_gran['per_layer'] >= same_gran['per_region'] - 1e-9, (tag, case.name, pl)
    assert count == len(TAGS) * 3 * len(C.PLACEMENTS) * len(C.CONTROLLERS)


def test_knobs_move_things_the_right_way():
    m = model('N08_kz10_h10000')
    base = C.solve_steady(m, P0, TRAFFIC, DECODE, 'all_kv_hot', 'per_layer_relaxed')
    P = params(); P['controller']['relaxed_cap_steps'] = 99                      # a cap that never binds = no relaxing at all
    r = C.solve_steady(m, P, TRAFFIC, DECODE, 'all_kv_hot', 'per_layer_relaxed'); s = C.solve_steady(m, P0, TRAFFIC, DECODE, 'all_kv_hot', 'per_layer')
    assert np.allclose(r['refresh_W'], s['refresh_W']) and r['p']['global_kv'] == 0.0
    prev_e, prev_p = base['refresh_W'].sum(), base['p']['global_kv']
    for cap in (1, 2, 3):                                                               # a higher cap: more refresh, fewer errors
        P = params(); P['controller']['relaxed_cap_steps'] = cap
        r = C.solve_steady(m, P, TRAFFIC, DECODE, 'all_kv_hot', 'per_layer_relaxed')
        assert r['refresh_W'].sum() >= prev_e - 1e-12 and r['p']['global_kv'] <= prev_p + 1e-30
        prev_e, prev_p = r['refresh_W'].sum(), r['p']['global_kv']
    assert prev_p == 0.0                                                                # cap 3 covers 106 C: strong again
    prev = base['refresh_W'].sum()
    for margin in (2.0, 5.0, 10.0):                                                     # a guard band on the sensor: never less refresh
        P = params(); P['controller']['sensor_margin_C'] = margin
        e = C.solve_steady(m, P, TRAFFIC, DECODE, 'all_kv_hot', 'per_layer_relaxed')['refresh_W'].sum()
        assert e >= prev - 1e-12; prev = e
    hot = C.solve_steady(m, P0, TRAFFIC, PREFILL, 'all_kv_hot', 'per_layer_relaxed'); cold = C.solve_steady(m, P0, TRAFFIC, IDLE, 'all_kv_hot', 'per_layer_relaxed')
    assert hot['p']['global_kv'] > base['p']['global_kv'] > cold['p']['global_kv'] == 0.0           # hotter: more errors; idle is below 85 C: none
    assert cold['refresh_W'].sum() < base['refresh_W'].sum() < hot['refresh_W'].sum()
    t2 = copy.deepcopy(TRAFFIC); t2['global_kv']['idle'] = [(0.005, 1.0)]                            # read every 5 ms: reads refresh the rows themselves
    assert C.solve_steady(m, P0, t2, DECODE, 'all_kv_hot', 'per_layer_relaxed')['p']['global_kv'] < base['p']['global_kv']
    P = params(); P['dram']['degC_per_doubling'] = 20.0                                       # gentler temperature schedule: less refresh
    assert C.solve_steady(m, P, TRAFFIC, DECODE, 'interleaved', 'stack_wide')['refresh_W'].sum() < C.solve_steady(m, P0, TRAFFIC, DECODE, 'interleaved', 'stack_wide')['refresh_W'].sum()
    fine = C.solve_steady(m, P0, TRAFFIC, DECODE, 'interleaved', 'per_region', 'tiles4', 'layer')['refresh_W'].sum()
    coarse = C.solve_steady(m, P0, TRAFFIC, DECODE, 'interleaved', 'per_region', 'hotcool', 'layer')['refresh_W'].sum()
    assert fine <= coarse + 1e-9                                                                     # 16 tiles per die never cost more than 2 regions


def test_fill_with_parked_kv_and_unused_rows():
    P = params(); P['stack']['kv_fill_fraction'] = 0.8
    t = C.fill_with_parked_kv(TRAFFIC, 128.0, P)
    assert close(sum(t[c]['stored_GB'] for c in C.CLASSES), 0.8 * 128.0)
    assert close(t['local_kv']['stored_GB'], t['global_kv']['stored_GB']) and t['weights'] == TRAFFIC['weights']
    for c in ('local_kv', 'global_kv'):
        assert close(sum(sh for _, sh in t[c]['idle']), 1.0) and t[c]['bytes_per_step_GB'] == TRAFFIC[c]['bytes_per_step_GB']
        active_before = sum(sh for i, sh in TRAFFIC[c]['idle'] if i < 1) * TRAFFIC[c]['stored_GB']
        assert close(sum(sh for i, sh in t[c]['idle'] if i < 1) * t[c]['stored_GB'], active_before)         # the active part is untouched
    assert C.fill_with_parked_kv(TRAFFIC, 10.0, P)['local_kv']['stored_GB'] == TRAFFIC['local_kv']['stored_GB']   # never shrinks
    m = model('N08_kz10_h10000')
    full = C.solve_steady(m, P, TRAFFIC, DECODE, 'kv_hot_regions', 'per_region_relaxed')
    assert close(sum(full['alloc'][c].sum() for c in C.CLASSES), 0.8 * 128.0) and (sum(full['alloc'].values()) <= full['cells'].cap + 1e-9).all()
    P2 = params(power_stack__unused_rows='relaxed')                      # empty rows hold nothing to lose: refresh them at the relaxed rate
    for ct in ('per_layer_relaxed', 'per_region_relaxed'):
        a = C.solve_steady(m, P0, TRAFFIC, PREFILL, 'interleaved', ct); b = C.solve_steady(m, P2, TRAFFIC, PREFILL, 'interleaved', ct)
        assert b['refresh_W'].sum() < a['refresh_W'].sum() and close(b['relaxed_GB'].sum(), b['cells'].cap.sum() - 5.2)
    for ct in ('stack_wide', 'per_layer', 'per_region'):                    # controllers without relaxed rows ignore it
        a = C.solve_steady(m, P0, TRAFFIC, PREFILL, 'interleaved', ct); b = C.solve_steady(m, P2, TRAFFIC, PREFILL, 'interleaved', ct)
        assert np.allclose(a['refresh_W'], b['refresh_W']) and b['relaxed_GB'].sum() == 0


def test_traffic_file_checks():
    def write(text):
        f = tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False); f.write(text); f.close(); return f.name
    good = '# comment\nclass,stored_GB,bytes_per_step_GB,gap_s,share\nweights,5,5,0.03,1\nlocal_kv,1,0.5,0.03,0.4\nlocal_kv,1,0.5,30,0.6\nglobal_kv,2,1,0.03,1\n'
    t = C.read_traffic(write(good)); assert t['local_kv']['idle'] == [(0.03, 0.4), (30.0, 0.6)] and t['global_kv']['stored_GB'] == 2.0
    for bad in (good.replace('global_kv,2,1,0.03,1\n', ''),                 # a class is missing
                good.replace('local_kv,1,0.5,30,0.6', 'local_kv,1,0.5,30,0.5'),   # shares do not sum to 1
                good.replace('local_kv,1,0.5,30,0.6', 'local_kv,2,0.5,30,0.6'),   # two sizes for one class
                good.replace('weights,5,5', 'wieghts,5,5'),                       # unknown class
                good.replace('weights,5,5,0.03,1', 'weights,-5,5,0.03,1')):       # negative size
        try: C.read_traffic(write(bad)); assert False, bad
        except ValueError: pass
    try: C.load_params(write('{"dram": {"tRFC": 1}}')); assert False
    except KeyError: pass
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'power')); import power_model as pm
    try: C.load_params('', write('{"stack": {"channels": 1}}')); assert False
    except pm.PowerError: pass


def test_loop_matches_steady_when_nothing_changes():
    for tag, pl, ct in (('N04_kz10_h10000', 'interleaved', 'stack_wide'), ('N08_kz10_h10000', 'all_kv_hot', 'per_layer_relaxed'), ('N08_kz10_h10000', 'kv_hot_regions', 'per_region_relaxed')):
        m = model(tag); st = C.solve_steady(m, P0, TRAFFIC, DECODE, pl, ct)
        lp = C.run_loop(m, P0, TRAFFIC, [('decode', 1.0, DECODE)], pl, ct, dt=0.01)
        assert np.allclose(lp['refresh_W_mean'], st['refresh_W'], rtol=1e-9), (tag, pl, ct)
        assert lp['switches'] == 0 and lp['under_refresh_s'] == 0.0
        for c in C.CLASSES: assert close(lp['p_mean'][c], st['p'][c], rel=1e-6, ab=1e-25)
        assert np.allclose(lp['rho_mean'], st['rho'])


def test_loop_bookkeeping_and_safety():
    m = model('N08_kz10_h10000'); phases = [('idle', 0.6, IDLE), ('prefill', 0.4, PREFILL), ('decode', 1.0, DECODE), ('idle', 1.0, IDLE)]
    dt = 0.005
    out = {}
    for ct in C.CONTROLLERS:
        r = C.run_loop(m, P0, TRAFFIC, phases, 'kv_hot_regions', ct, dt=dt); out[ct] = r
        rows = np.array([row[2:] for row in r['rows']], dtype=float); N = r['cells'].N
        assert len(r['rows']) == 600 and close(r['duration_s'], 3.0)
        assert np.allclose(rows[:, 4::5].sum(axis=0) * dt, r['refresh_J'], rtol=1e-4, atol=1e-6)          # energy = sum of power x time (file is rounded)
        assert close(r['k_time_s'].sum(), N * 3.0, rel=1e-9)                                              # every layer is at exactly one step at any time
        assert r['p_mean']['weights'] == 0.0 or r['under_refresh_s'] > 0                                  # weights only see errors if the controller was late
        steps = rows[:, 1::5]; assert steps.min() >= 0 and (np.abs(np.diff(steps, axis=0)).max() <= 6)
    e = {ct: out[ct]['refresh_J'].sum() for ct in C.CONTROLLERS}
    assert e['stack_wide'] >= e['per_layer'] - 1e-9 >= e['per_layer_relaxed'] - 2e-9 and e['per_region'] >= e['per_region_relaxed'] - 1e-9
    assert e['per_layer'] >= e['per_region'] - 1e-9
    # a slower controller is late more often; a faster one with a guard band is never late
    late = []
    for period in (0.2, 0.05, 0.005):
        P = params(); P['controller']['update_period_s'] = period
        late.append(C.run_loop(m, P, TRAFFIC, phases, 'kv_hot_regions', 'per_region', dt=dt, record=False)['under_refresh_s'])
    assert late[0] >= late[1] >= late[2] and late[0] > 0
    P = params(); P['controller']['update_period_s'] = 0.005; P['controller']['sensor_margin_C'] = 5.0
    safe = C.run_loop(m, P, TRAFFIC, phases, 'kv_hot_regions', 'per_region', dt=dt, record=False)
    assert safe['under_refresh_s'] == 0.0 and safe['p_mean']['weights'] == 0.0
    # hysteresis: a workload that wobbles across the 95 C threshold of DRAM 8 (328 W <-> 342 W every 0.3 s).
    # Without hysteresis the rate flips with every wobble; with a 6 C band it steps up once and stays, at the price of more refresh.
    wobble = [('lo', 0.3, C.Case('lo', 328.0, 30.0, dram_W=2.0)), ('hi', 0.3, C.Case('hi', 342.0, 30.0, dram_W=2.0))]
    sw, en = [], []
    for h in (0.0, 6.0):
        P = params(); P['controller']['hysteresis_C'] = h
        r = C.run_loop(m, P, TRAFFIC, wobble, 'interleaved', 'per_region', dt=dt, duration=6.0, record=False)
        sw.append(r['switches']); en.append(r['refresh_J'].sum())
    assert sw[0] >= 15 and sw[1] <= 3 and en[1] >= en[0], (sw, en)


def test_same_answer_twice():
    m = model('N06_kz5_h20000')
    a = C.solve_steady(m, P0, TRAFFIC, DECODE, 'global_kv_hot', 'per_region_relaxed'); b = C.solve_steady(m, P0, TRAFFIC, DECODE, 'global_kv_hot', 'per_region_relaxed')
    assert (a['ks'] == b['ks']).all() and np.array_equal(a['refresh_W'], b['refresh_W']) and a['p'] == b['p']


def test_output_files_are_consistent():
    m = model('N08_kz10_h10000'); out = tempfile.mkdtemp()
    res = [C.solve_steady(m, P0, TRAFFIC, case, pl, ct) for case in (DECODE, PREFILL) for pl in C.PLACEMENTS for ct in C.CONTROLLERS]
    C.write_steady(res, P0, out)
    rd = lambda n: list(csv.DictReader(open(os.path.join(out, n + '.csv'))))
    en, lay, reg, pla, err = rd('refresh_energy'), rd('refresh_per_layer'), rd('refresh_per_region'), rd('placement'), rd('error_rates')
    assert len(en) == len(res) and len(lay) == len(res) * 8 and len(reg) == len(res) * 16 and len(err) == len(res) * 3
    key = lambda r: (r['case'], r['placement'], r['controller'])
    for e in en:
        L = [r for r in lay if key(r) == key(e)]
        assert abs(sum(float(r['refresh_W']) for r in L) - float(e['refresh_W_total'])) < 1e-3
        assert abs(min(float(r['bandwidth_left']) for r in L) - float(e['bandwidth_left_min'])) < 1e-4
        for r in L: assert abs(float(r['busy_fraction']) - 280.0 / float(r['tREFI_effective_ns'])) < 2e-4
        G = [r for r in pla if key(r) == key(e)]
        for c, gb in (('weights', 5.2), ('local_kv', 3.25), ('global_kv', 3.25)):
            assert abs(sum(float(r['GB']) for r in G if r['class'] == c) - gb) < 1e-3 and abs(sum(float(r['share_of_class']) for r in G if r['class'] == c) - 1) < 1e-4
        if e['placement'] == 'interleaved' and e['controller'] == 'stack_wide': assert e['config'] == 'A' and abs(float(e['refresh_W_vs_A']) - 1) < 1e-9
    assert {r['config'] for r in en} == {'', 'A', 'B', 'C', 'D', 'E', 'F', 'G'}
    # the stack3d files: placement_units.csv lists the die of every piece of the randomly placed class, and agrees with placement.csv
    s3 = os.path.join(out, 'stack3d'); C.write_stack3d(res, P0, s3)
    d = os.path.join(s3, m.tag, 'decode'); info = __import__('json').load(open(os.path.join(d, 'args.json')))
    units = list(csv.DictReader(open(os.path.join(d, 'placement_units.csv')))); shares = list(csv.DictReader(open(os.path.join(d, 'placement.csv'))))
    ids = {cid for cid, c in info['configs'].items() if c['placement_units']}
    assert ids == {u['placement'] for u in units} and len(ids) == 2 * len(C.CONTROLLERS)
    for cid in ids:
        (cls,) = info['configs'][cid]['placement_units']; assert cls == C.RANDOM_PLACEMENTS[info['configs'][cid]['placement']][1]
        mine = [u for u in units if u['placement'] == cid]
        assert [int(u['unit']) for u in mine] == list(range(13)) and {u['class'] for u in mine} == {cls}
        for l in range(m.N):
            sh = [float(r['share']) for r in shares if r['placement'] == cid and r['class'] == cls and int(r['layer']) == l]
            assert abs(sum(sh) - sum(int(u['layer']) == l for u in mine) / 13) < 1e-8
    rng = rd('error_rate_range'); assert len(rng) == 2 and all(float(r['rate_1']) < float(r['rate_6']) <= 0.5 for r in rng)


if __name__ == '__main__':
    import time, traceback
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0; t_all = time.time()
    for n, f in tests:
        t0 = time.time()
        try:
            f(); print('ok    %-52s %6.1f s' % (n, time.time() - t0))
        except Exception:
            failed += 1; print('FAIL  %s' % n); traceback.print_exc()
    print('\n%d of %d tests passed (%.0f s)' % (len(tests) - failed, len(tests), time.time() - t_all))
    sys.exit(1 if failed else 0)
