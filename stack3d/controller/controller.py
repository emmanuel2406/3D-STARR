#!/usr/bin/env python3
"""
Workflow step 6: the refresh controller (policy model).

Given a stack design (step 2 network + step 3 thermal model), a serving run (step 4a) seen through the power model
(step 5), it decides

    where each kind of data lives      placement: which DRAM layer / region holds weights, local KV, global KV
    how fast every row is refreshed    controller: one rate for the stack, per layer or per region; KV rows optionally capped

and reports what that costs: refresh power (Eq 5), bandwidth lost to refresh (Eq 2), bit-error rate of the KV cache
(Eq 6) and a first-order time per token (Eq 4). Refresh power heats the DRAM, so temperature and refresh rate are
solved together. With --stack3d it also writes placement.csv and refresh_per_layer.csv in the format of
stack3d/tools/stack3d_prep.py and stack3d/power/power_model.py (step 9 runs and the power model read them as they are).

    python3 stack3d/controller/controller.py steady --net $NET --only '^N04_kz10_h10000' --run-dir RUN/ \
            --power-params stack3d/power/logic_params_a100.json --out OUT/ --stack3d
    python3 stack3d/controller/controller.py loop --net $NET/N04_kz10_h10000.npz --run-dir RUN/ \
            --power-params stack3d/power/logic_params_a100.json --placement kv_hot_regions --controller per_region_relaxed --out OUT/

$NET is the net/ folder of stack3d/thermal/sweep.py (step 2). RUN/ is a serving run from stack3d/workload/serve_trace.py.
Every number in DEFAULTS can be overridden with --params file.json (same nesting); the DRAM stack and energy constants
(channels per die, capacity, IDD currents, tRFC, base tREFI) are the power model's, overridden with --power-params.
"""
import argparse, copy, csv, glob, json, math, os, re, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, '..', 'thermal')):
    if _p not in sys.path: sys.path.insert(0, _p)
from thermal_model import StackModel, read_power_cases, read_workload   # noqa: E402
import from_run                                                         # noqa: E402

DEFAULTS = {
    'dram': {
        'window_base_ms': 32.0,        # every row is refreshed once per window up to T_base (DDR5: 32 ms = 8192 x 3.9 us)
        'T_base_C': 85.0,              # refresh rate doubles above this temperature ...
        'degC_per_doubling': 10.0,     # ... and again every this many degrees (specified only to 95 C; beyond is an extrapolation)
    },
    'stack': {
        'kv_fill_fraction': 0.0,       # 0: KV sizes from the run. >0: add parked KV until data fills this share of the stack
    },
    'retention': {                     # fraction of cells that fail when a row waits m times the specified window (at T_base)
        'anchors': [[2.0, 1.1e-10], [4.0, 3.6e-9]],     # RAIDR Fig. 1: about 30 and about 1000 cells of a 32 GB DRAM at 2x and 4x
        'pessimism': [1, 2, 5, 10],
    },
    'controller': {
        'relaxed_cap_steps': 0,        # relaxed rows are never refreshed more than 2^this times the base rate (0 = base rate)
        'relaxed_classes': ['local_kv', 'global_kv'],
        'hot_priority': ['global_kv', 'local_kv'],      # which KV class takes the hottest cells first
        'sensor_margin_C': 0.0,        # added to every temperature the controller reads (guard band)
        'hysteresis_C': 2.0,           # loop mode: a rate steps down only this far below the threshold
        'update_period_s': 0.01,       # loop mode: how often the controller looks at the temperatures
    },
    'placement': {
        'random_seed': 0,              # seed of a *_random placement named without a _s<seed> suffix
        'random_units': {'local_kv': 0, 'global_kv': 0},    # pieces a randomly placed class is cut into, each put whole on one die;
    },                                                      # 0: one piece per attention layer of the class (from the run's meta.json)
}
CLASSES = ('weights', 'local_kv', 'global_kv')
# The KV placement baselines:  uniform = interleaved,  high KV = all_kv_hot,  low KV = all_kv_cold,
# high global + random local = global_kv_hot_local_random,  high local + random global = local_kv_hot_global_random.
# "High" = the hottest dies, the ones that refresh most often. A random placement takes a seed: name_s<seed>.
PLACEMENTS = ('interleaved', 'global_kv_hot', 'local_kv_hot', 'all_kv_hot', 'weights_striped_kv_hot', 'kv_hot_regions',
              'all_kv_cold', 'global_kv_hot_local_random', 'local_kv_hot_global_random')
RANDOM_PLACEMENTS = {'global_kv_hot_local_random': ('global_kv', 'local_kv'),       # name: (class on the hottest dies, class placed at random)
                     'local_kv_hot_global_random': ('local_kv', 'global_kv')}
CONTROLLERS = ('stack_wide', 'per_layer', 'per_layer_relaxed', 'per_region', 'per_region_relaxed')
LETTER = {('interleaved', 'stack_wide'): 'A', ('interleaved', 'per_layer'): 'B', ('global_kv_hot', 'per_layer_relaxed'): 'C',
          ('local_kv_hot', 'per_layer_relaxed'): 'D', ('all_kv_hot', 'per_layer_relaxed'): 'E', ('weights_striped_kv_hot', 'per_layer_relaxed'): 'F',
          ('kv_hot_regions', 'per_region_relaxed'): 'G'}
BITS_PER_GB = 8e9


def load_params(path='', power_params=''):
    """Controller parameters (DEFAULTS, overridden by a JSON file) plus the power model's parameters under 'power'."""
    P = copy.deepcopy(DEFAULTS)
    if path:
        for sec, d in json.load(open(path)).items():
            if sec not in P: raise KeyError('unknown parameter section ' + sec)
            for k, v in d.items():
                if k not in P[sec]: raise KeyError('unknown parameter %s.%s' % (sec, k))
                P[sec][k] = v
    P['power'] = from_run.power_params(power_params)
    return P


def config_id(placement, controller):
    """Name of a placement + controller pair in the stack3d files: its letter (A-G) or 'placement+controller'."""
    return LETTER.get((placement, controller), '%s+%s' % (placement, controller))


# ---------------------------------------------------------------------- the equations
def refresh_step(t_c, P):
    """Eq 1: how many times the refresh rate has doubled at temperature t_c (array or scalar). 0 up to T_base."""
    d = P['dram']
    return np.maximum(0, np.ceil((np.asarray(t_c, dtype=float) - d['T_base_C']) / d['degC_per_doubling'] - 1e-9)).astype(int)


def trefi_ns(k, P):
    """Eq 1: time between refresh commands at step k (base: the power model's stack.trefi_ns, 3.9 us)."""
    return P['power']['stack']['trefi_ns'] / 2.0 ** np.asarray(k, dtype=float)


def busy_fraction(k, P):
    """Eq 2: share of time spent refreshing at step k (can exceed 1: the device cannot keep up)."""
    return P['power']['dram']['trfc_ns'] / trefi_ns(k, P)


def refresh_watts_per_layer(rho, P):
    """Eq 5 as a rate, with the power model's constants (power_model.refresh_power):
    channels x (IDD5B - IDD3N) x VDD x (share of time refreshing)."""
    d, s = P['power']['dram'], P['power']['stack']
    return s['channels_per_layer'] * d['idd5b_minus_idd3n_a'] * d['vdd'] * rho


def fail_fraction(m, P):
    """Eq 6: fraction of cells that lose their bit when a row waits m times the specified window, referred to T_base.
    Power law through the two RAIDR points; zero at or below the specified window (those cells are screened out at test)."""
    (m1, f1), (m2, f2) = P['retention']['anchors']
    a = math.log(f2 / f1) / math.log(m2 / m1)
    m = np.asarray(m, dtype=float)
    return np.where(m > 1.0 + 1e-12, np.minimum(f1 * (np.maximum(m, 1.0) / m1) ** a, 0.5), 0.0)


def wait_multiple(t_exposed_ms, t_c, P):
    """Eq 6: a wait of t_exposed at temperature t_c, expressed as a multiple of the specified window at T_base."""
    d = P['dram']
    return (t_exposed_ms / d['window_base_ms']) * 2.0 ** ((np.asarray(t_c, dtype=float) - d['T_base_C']) / d['degC_per_doubling'])


# ---------------------------------------------------------------------- power and data inputs
class Case:
    """One power level of the logic die and the DRAM dies without refresh.
    From a run (step 5): DRAM power follows the placement (background + each class's read/write power x its share on the die).
    Hand-written: DRAM power is fixed per die and does not follow the placement."""
    def __init__(self, name, compute_W, sram_W, bg_W=0.0, class_W=None, dram_W=None):
        self.name, self.compute_W, self.sram_W = name, float(compute_W), float(sram_W)
        self.bg_W, self.class_W, self.dram_W = float(bg_W), class_W, dram_W

    def dram(self, layer_shares, N):
        if self.class_W is None:
            d = np.broadcast_to(np.asarray(self.dram_W, dtype=float), (N,)) if np.ndim(self.dram_W) == 0 else np.asarray(self.dram_W, dtype=float)
            if d.shape != (N,): raise ValueError('case %s has %d DRAM values for %d dies' % (self.name, d.size, N))
            return d.copy()
        return self.bg_W + sum(self.class_W[c] * np.asarray(layer_shares[c], dtype=float) for c in CLASSES)


def even_shares(N):
    return {c: np.full(N, 1.0 / N) for c in CLASSES}


def cases_from_run(run, phases=None):
    out = []
    for name, ph in run.power.phases.items():
        if phases and name not in phases: continue
        out.append(Case(name, ph['compute_W'], ph['sram_W'], run.power.bg_w, ph['class_W']))
    return out


def workload_from_run(run):
    """Time bins of the run (power_model.bin_trace): list of (label, seconds, Case)."""
    b = run.power.bins
    return [('t=%g' % t, b['seconds'][i], Case('bin', b['compute_W'][i], b['sram_W'][i], run.power.bg_w,
                                                 {c: b['class_W'][c][i] for c in CLASSES})) for i, t in enumerate(b['t_s'])]


def read_traffic(path):
    """Hand-written data description, one row per read-gap bin:  class,stored_GB,bytes_per_step_GB,gap_s,share
    (shares of a class sum to 1). The same columns as `from_run.py summary --out`."""
    T = {}
    with open(path, newline='') as f:
        rows = [r for r in csv.DictReader(l for l in f if l.strip() and not l.lstrip().startswith('#'))]
    for r in rows:
        c = r['class'].strip()
        if c not in CLASSES: raise ValueError('%s: unknown class %r (use %s)' % (path, c, ', '.join(CLASSES)))
        st, bp = float(r['stored_GB']), float(r['bytes_per_step_GB'])
        t = T.setdefault(c, {'stored_GB': st, 'bytes_per_step_GB': bp, 'idle': []})
        if abs(t['stored_GB'] - st) > 1e-9 or abs(t['bytes_per_step_GB'] - bp) > 1e-9:
            raise ValueError('%s: class %s has rows with different stored_GB / bytes_per_step_GB' % (path, c))
        t['idle'].append((float(r['gap_s']), float(r['share'])))
    for c in CLASSES:
        if c not in T: raise ValueError('%s: class %s is missing' % (path, c))
        s = sum(sh for _, sh in T[c]['idle'])
        if abs(s - 1.0) > 1e-6: raise ValueError('%s: read-gap shares of %s sum to %g, not 1' % (path, c, s))
        if T[c]['stored_GB'] < 0 or T[c]['bytes_per_step_GB'] < 0 or any(i < 0 or sh < 0 for i, sh in T[c]['idle']):
            raise ValueError('%s: negative value for class %s' % (path, c))
    return T


def fill_with_parked_kv(traffic, capacity_GB, P):
    """Serving systems keep sessions until memory is full. If stack.kv_fill_fraction > 0, grow both KV classes (same ratio) with
    parked KV, i.e. rows in the longest read-gap bin, until weights + KV fill that share of the stack. Bytes per step do not change."""
    fill = P['stack']['kv_fill_fraction']
    if fill <= 0: return traffic
    T = copy.deepcopy(traffic)
    kv = T['local_kv']['stored_GB'] + T['global_kv']['stored_GB']
    target = fill * capacity_GB - T['weights']['stored_GB']
    if kv <= 0 or target <= kv: return T
    f = target / kv
    for c in ('local_kv', 'global_kv'):
        old = T[c]['stored_GB']; new = old * f; longest = max(i for i, _ in T[c]['idle'])
        bins = {}
        for i, sh in T[c]['idle']: bins[i] = bins.get(i, 0.0) + sh * old
        bins[longest] += new - old
        T[c]['stored_GB'] = new; T[c]['idle'] = [(i, g / new) for i, g in sorted(bins.items())]
    return T


# ---------------------------------------------------------------------- cells and placement
class Cells:
    """The DRAM stack cut into cells = (layer, region). All arrays are in cell order; layer 0 is dram_1 (next to the logic die)."""
    def __init__(self, model, scheme, P):
        reg = [(l, nm, idx) for l, nm, idx in model.regions(scheme) if l.startswith('dram_')]
        self.scheme = scheme
        self.N = model.N
        self.layer = np.array([int(l.split('_')[1]) - 1 for l, _, _ in reg])
        self.name = [nm for _, nm, _ in reg]
        self.idx = [idx for _, _, idx in reg]
        self.area = np.array([len(i) / model.nd for i in self.idx])
        self.cap = self.area * P['power']['stack']['layer_capacity_bytes'] / 1e9      # GB per cell (the power model's capacity per die)
        self.n = len(reg)
        self.layer_cap = np.array([self.cap[self.layer == l].sum() for l in range(self.N)])

    def tmax(self, T):
        return np.array([T[i].max() for i in self.idx])

    def per_layer(self, v):          # sum a per-cell quantity over the cells of each layer
        return np.bincount(self.layer, weights=v, minlength=self.N)


def _fill_uniform(amount, free):
    tot = free.sum()
    if amount > tot + 1e-9: raise ValueError('data does not fit: %.3f GB to place, %.3f GB free' % (amount, tot))
    return np.zeros_like(free) if tot <= 0 else amount * free / tot


def split_placement(name):
    """'global_kv_hot_local_random_s3' -> ('global_kv_hot_local_random', 3). Without a seed suffix: (name, None)."""
    m = re.match(r'^(.+_random)_s([0-9]+)$', name)
    return (m.group(1), int(m.group(2))) if m else (name, None)


def with_seeds(placements, seeds):
    """Every *_random placement named without a seed, once per seed: name_s<seed>. Other placements stay as they are."""
    out = []
    for p in placements:
        out += ['%s_s%d' % (p, k) for k in seeds] if seeds and p in RANDOM_PLACEMENTS else [p]
    return out


def random_units(c, traffic, P):
    """How many pieces a randomly placed class is cut into: placement.random_units, else its attention layers in the run."""
    n = int(P['placement']['random_units'].get(c, 0)) or int(traffic[c].get('attn_layers', 0))
    if n <= 0:
        raise ValueError('random placement of %s needs its number of pieces: give --run-dir (one piece per attention layer) '
                         'or set placement.random_units in --params' % c)
    return n


def _fill_random(amount, free, cells, units, rng):
    """Cut the data into `units` equal pieces and put each piece whole on one die. The die is drawn at random among the dies
    that still have room for the piece, with probability in proportion to their free space; inside the die the piece spreads in
    proportion to free space. A piece no die has room for is spread over all free space.
    Returns (GB per cell, die of each piece; -1 for a piece that was spread)."""
    out = np.zeros_like(free); where = []
    if amount <= 0: return out, where
    u = amount / units
    for _ in range(units):
        left = np.maximum(free - out, 0.0); lf = cells.per_layer(left)
        w = np.where(lf >= u * (1 - 1e-12), lf, 0.0)
        if w.sum() > 0:
            l = int(rng.choice(cells.N, p=w / w.sum())); g = np.flatnonzero(cells.layer == l)
            out[g] += u * left[g] / left[g].sum(); where.append(l)
        else:
            out += _fill_uniform(u, left); where.append(-1)
    return out, where


def _fill_ordered(amount, free, groups):
    """Fill group after group (hottest first). Inside a group, in proportion to free space."""
    out = np.zeros_like(free); left = amount
    for g in groups:
        take = min(left, free[g].sum())
        if take > 0: out[g] += _fill_uniform(take, free[g]); left -= take
        if left <= 1e-12: break
    if left > 1e-9: raise ValueError('data does not fit: %.3f GB left over' % left)
    return out


def make_placement(name, cells, traffic, t_cell, P, granularity='layer', detail=None):
    """GB of each class in each cell. t_cell = hottest-spot temperature of each cell, used to rank 'hot'.
    granularity 'layer': hot means the hottest layers (whole layers fill first). 'region': the hottest cells fill first.
    (kv_hot_regions always works region by region inside each layer.)
    A *_random placement puts one KV class down piece by piece (see _fill_random); name_s<seed> picks the seed. If `detail` is
    a dict, detail['units'] = {class: die of each piece} for the class placed that way."""
    name, seed = split_placement(name)
    size = {c: traffic[c]['stored_GB'] for c in CLASSES}
    free = cells.cap.copy()
    if sum(size.values()) > free.sum() + 1e-9:
        raise ValueError('data does not fit: %.2f GB of data, %.2f GB of DRAM' % (sum(size.values()), free.sum()))
    if granularity == 'layer':
        tl = np.array([t_cell[cells.layer == l].max() for l in range(cells.N)])
        groups = [np.flatnonzero(cells.layer == l) for l in np.argsort(-tl, kind='stable')]
    elif granularity == 'region':
        groups = [np.array([c]) for c in np.argsort(-t_cell, kind='stable')]
    else:
        raise ValueError('granularity must be layer or region')
    alloc = {c: np.zeros(cells.n) for c in CLASSES}

    def put(c, a):
        alloc[c] += a; free[:] = np.maximum(free - a, 0.0)

    prio = [c for c in P['controller']['hot_priority'] if c in ('local_kv', 'global_kv')]
    prio += [c for c in ('global_kv', 'local_kv') if c not in prio]
    if name == 'interleaved':
        share = cells.cap / cells.cap.sum()
        for c in CLASSES: put(c, size[c] * share)
    elif name in ('global_kv_hot', 'local_kv_hot'):
        hot = name[:-4]
        put(hot, _fill_ordered(size[hot], free, groups))
        rest = [c for c in CLASSES if c != hot]; f0 = free.copy(); tot = sum(size[c] for c in rest)
        for c in rest: put(c, _fill_uniform(size[c], f0) if tot > 0 else np.zeros(cells.n))
    elif name in ('all_kv_hot', 'all_kv_cold'):
        order = groups if name == 'all_kv_hot' else groups[::-1]          # cold: the coolest layers (or cells) fill first
        for c in prio: put(c, _fill_ordered(size[c], free, order))
        put('weights', _fill_uniform(size['weights'], free))
    elif name in RANDOM_PLACEMENTS:
        hot, rnd = RANDOM_PLACEMENTS[name]
        put(hot, _fill_ordered(size[hot], free, groups))
        rng = np.random.default_rng(P['placement']['random_seed'] if seed is None else seed)
        a, where = _fill_random(size[rnd], free, cells, random_units(rnd, traffic, P), rng)
        put(rnd, a)
        if detail is not None: detail['units'] = {rnd: where}
        put('weights', _fill_uniform(size['weights'], free))
    elif name == 'weights_striped_kv_hot':
        w = np.zeros(cells.n); per = size['weights'] / cells.N; spill = 0.0
        for l in range(cells.N):
            g = np.flatnonzero(cells.layer == l); take = min(per, free[g].sum()); spill += per - take
            w[g] += _fill_uniform(take, free[g])
        put('weights', w)
        if spill > 1e-12: put('weights', _fill_uniform(spill, free))
        for c in prio: put(c, _fill_ordered(size[c], free, groups))
    elif name == 'kv_hot_regions':
        # every layer holds an equal share of every class (traffic stays balanced across layers);
        # inside each layer the KV cache takes the hottest regions and the weights take what is left
        for l in range(cells.N):
            g = np.flatnonzero(cells.layer == l); order = [np.array([j]) for j in g[np.argsort(-t_cell[g], kind='stable')]]
            for c in prio:
                a = np.zeros(cells.n); a[g] = _fill_ordered(size[c] / cells.N, free[g], [np.searchsorted(g, o) for o in order]); put(c, a)
            a = np.zeros(cells.n); a[g] = _fill_uniform(size['weights'] / cells.N, free[g]); put('weights', a)
    else:
        raise ValueError('unknown placement ' + name)
    return alloc


# ---------------------------------------------------------------------- the controller
def control(t_cell, cells, controller, P, current=None):
    """Refresh step of the strong rows and of the relaxed rows in every cell.
    t_cell: hottest-spot temperature of each cell as the controller sees it. current = (ks, kr) of the previous decision:
    with it, a rate only steps down once the temperature is hysteresis_C below the threshold (loop mode)."""
    c = P['controller']
    t = np.asarray(t_cell, dtype=float) + c['sensor_margin_C']
    if controller == 'stack_wide':
        unit = np.zeros(cells.n, dtype=int)
    elif controller.startswith('per_layer'):
        unit = cells.layer
    elif controller.startswith('per_region'):
        unit = np.arange(cells.n)
    else:
        raise ValueError('unknown controller ' + controller)
    tu = np.full(unit.max() + 1, -np.inf); np.maximum.at(tu, unit, t)       # each control unit follows its hottest cell
    up = refresh_step(tu, P)
    if current is None:
        ku = up
    else:
        cur = np.zeros(unit.max() + 1, dtype=int); np.maximum.at(cur, unit, current[0])
        down = refresh_step(tu + c['hysteresis_C'], P)
        ku = np.where(up > cur, up, np.minimum(cur, down))
    ks = ku[unit]
    kr = np.minimum(ks, c['relaxed_cap_steps']) if controller.endswith('_relaxed') else ks.copy()
    return ks, kr


def row_groups(alloc, cells, controller, P):
    """GB of strong and of relaxed rows in each cell. Every row is refreshed, used or not; unused rows follow the strong
    rate, or the relaxed one if the power model's stack.unused_rows is 'relaxed' (as in stack3d_prep.relaxed_fractions)."""
    relaxed = np.zeros(cells.n)
    if controller.endswith('_relaxed'):
        for c in P['controller']['relaxed_classes']: relaxed = relaxed + alloc[c]
        if P['power']['stack']['unused_rows'] == 'relaxed':
            relaxed = relaxed + np.maximum(cells.cap - sum(alloc[c] for c in CLASSES), 0.0)
    return np.maximum(cells.cap - relaxed, 0.0), relaxed


def refresh_load(ks, kr, strong_GB, relaxed_GB, cells, P):
    """Per layer: busy fraction (Eq 2), effective time between refresh commands, refresh power (Eq 5)."""
    rate = cells.per_layer(strong_GB * 2.0 ** ks + relaxed_GB * 2.0 ** kr) / cells.layer_cap     # refresh commands relative to the base rate
    tref = P['power']['stack']['trefi_ns'] / rate
    rho = P['power']['dram']['trfc_ns'] / tref
    return rho, tref, refresh_watts_per_layer(np.minimum(rho, 1.0), P)


def layer_shares(alloc, cells):
    """Share of each class on each layer (an empty class counts as spread evenly)."""
    return {c: (cells.per_layer(alloc[c]) / alloc[c].sum() if alloc[c].sum() > 0 else np.full(cells.N, 1.0 / cells.N)) for c in CLASSES}


def error_rates(T, ks, kr, alloc, cells, traffic, controller, P):
    """Eq 6 for every class: mean bit-error probability of the stored bits (pessimism x1), node by node.
    A row is rewritten by its refresh and by every read, so it waits min(refresh window, time since last read)."""
    d = P['dram']; out = {}
    rel = set(P['controller']['relaxed_classes']) if controller.endswith('_relaxed') else set()
    for c in CLASSES:
        tot = alloc[c].sum(); p = 0.0
        if tot > 0:
            k = kr if c in rel else ks
            for j in np.flatnonzero(alloc[c] > 0):
                win = d['window_base_ms'] / 2.0 ** k[j]
                for idle_s, sh in traffic[c]['idle']:
                    m = wait_multiple(min(win, idle_s * 1e3), T[cells.idx[j]], P)
                    p += alloc[c][j] / tot * sh * float(fail_fraction(m, P).mean())
        out[c] = p
    return out


def time_per_token(alloc, rho, cells, traffic):
    """Eq 4, relative units: the layer with the most bytes per unit of remaining bandwidth sets the pace. inf if a layer cannot keep up."""
    sh = layer_shares(alloc, cells)
    D = sum(traffic[c]['bytes_per_step_GB'] * sh[c] for c in CLASSES)
    with np.errstate(divide='ignore', invalid='ignore'):
        t = np.where(D > 0, D / np.maximum(1.0 - rho, 0.0), 0.0)
    return float(t.max())


# ---------------------------------------------------------------------- steady state (temperature and refresh solved together)
def solve_steady(model, P, traffic, case, placement, controller, scheme='hotcool', granularity=None, max_iter=30):
    """case: a Case (or a hand-written tuple name, compute_W, sram_W, dram_W). Returns everything the output files need."""
    if not isinstance(case, Case): case = Case(case[0], case[1], case[2], dram_W=case[3])
    name, pc, ps = case.name, case.compute_W, case.sram_W
    cells = Cells(model, scheme, P)
    traffic = fill_with_parked_kv(traffic, cells.cap.sum(), P)
    if granularity is None: granularity = 'region' if controller.startswith('per_region') else 'layer'
    T0 = model.steady(model.watts(pc, ps, case.dram(even_shares(cells.N), cells.N)))      # ranks 'hot' before data is placed
    detail = {}
    alloc = make_placement(placement, cells, traffic, cells.tmax(T0), P, granularity, detail)
    strong, relaxed = row_groups(alloc, cells, controller, P)
    acc = case.dram(layer_shares(alloc, cells), cells.N)
    # Refresh heats the DRAM and a hotter DRAM needs more refresh, so the two are solved together. Start from no refresh heat and
    # only ever raise rates: each pass can only warm the stack, so this climbs to the lowest set of rates that covers the
    # temperatures those same rates produce, and it cannot oscillate.
    ks = np.zeros(cells.n, dtype=int); kr = np.zeros(cells.n, dtype=int); ref = np.zeros(cells.N); converged = False
    rho, tref, ref = refresh_load(ks, kr, strong, relaxed, cells, P)
    for it in range(1, max_iter + 1):
        T = model.steady(model.watts(pc, ps, acc + ref))
        ks2, kr2 = control(cells.tmax(T), cells, controller, P)
        if (ks2 <= ks).all() and (kr2 <= kr).all():
            converged = True; break
        ks, kr = np.maximum(ks, ks2), np.maximum(kr, kr2)
        rho, tref, ref = refresh_load(ks, kr, strong, relaxed, cells, P)
    return {'tag': model.tag, 'case': name, 'placement': placement, 'controller': controller, 'config': LETTER.get((placement, controller), ''),
            'granularity': granularity, 'cells': cells, 'alloc': alloc, 'traffic': traffic, 'T': T, 'ks': ks, 'kr': kr, 'rho': rho, 'trefi_eff_ns': tref,
            'refresh_W': ref, 'access_W': acc, 'strong_GB': strong, 'relaxed_GB': relaxed, 'iterations': it, 'converged': converged,
            'p': error_rates(T, ks, kr, alloc, cells, traffic, controller, P), 'time_per_token': time_per_token(alloc, rho, cells, traffic),
            'feasible': bool((rho < 1.0).all()), 'units': detail.get('units', {})}


# ---------------------------------------------------------------------- over time (closed loop)
def run_loop(model, P, traffic, phases, placement, controller, scheme='hotcool', granularity=None, dt=0.005, duration=0.0, record=True):
    """phases: list of (label, seconds, Case), e.g. workload_from_run(). Starts from the steady state of the first phase.
    Every step: power -> temperature (step 3 model) -> every update period the controller re-reads the temperatures -> refresh
    power goes back into the DRAM dies on the next step."""
    c = P['controller']
    first = solve_steady(model, P, traffic, phases[0][2], placement, controller, scheme, granularity)
    cells, alloc, traffic = first['cells'], first['alloc'], first['traffic']
    strong, relaxed = first['strong_GB'], first['relaxed_GB']
    sh = layer_shares(alloc, cells)
    sim = model.transient(dt)
    ks, kr = first['ks'].copy(), first['kr'].copy()
    rho, tref, ref = refresh_load(ks, kr, strong, relaxed, cells, P)
    x = sim.steady_state(model.watts(phases[0][2].compute_W, phases[0][2].sram_W, first['access_W'] + ref))
    ends = np.cumsum([p[1] for p in phases]); cyc = float(ends[-1]); dur = duration if duration > 0 else cyc
    acc_ph = [p[2].dram(sh, cells.N) for p in phases]
    steps = int(round(dur / dt)); every = max(1, int(round(c['update_period_s'] / dt)))
    E = np.zeros(cells.N); rho_sum = np.zeros(cells.N); psum = {k: 0.0 for k in CLASSES}; switches = 0
    under_s = 0.0; under_GBs = 0.0; kmax_seen = 0; infeasible_s = 0.0
    ktime = np.zeros((cells.N, 16)); rows = []
    for i in range(steps):
        j = min(int(np.searchsorted(ends, (i * dt) % cyc + 1e-12, side='right')), len(phases) - 1)
        ph = phases[j]
        x = sim.step(x, model.watts(ph[2].compute_W, ph[2].sram_W, acc_ph[j] + ref))
        T = sim.temps(x); tm = cells.tmax(T)
        if (i + 1) % every == 0:
            nks, nkr = control(tm, cells, controller, P, current=(ks, kr))
            switches += int((nks != ks).any() or (nkr != kr).any()); ks, kr = nks, nkr
            rho, tref, ref = refresh_load(ks, kr, strong, relaxed, cells, P)
        need = refresh_step(tm, P)                               # what the true temperature requires right now
        short = need > ks
        if short.any(): under_s += dt; under_GBs += dt * float(strong[short].sum())
        if (rho >= 1.0).any(): infeasible_s += dt
        E += ref * dt; rho_sum += rho * dt; kmax_seen = max(kmax_seen, int(ks.max()))
        kl = np.zeros(cells.N, dtype=int); np.maximum.at(kl, cells.layer, ks); ktime[np.arange(cells.N), np.minimum(kl, 15)] += dt
        p = error_rates(T, ks, kr, alloc, cells, traffic, controller, P)
        for k in CLASSES: psum[k] += p[k] * dt
        if record:
            tl = np.zeros(cells.N); np.maximum.at(tl, cells.layer, tm)
            rows.append([round((i + 1) * dt, 6), ph[0]] + [v for l in range(cells.N) for v in
                        (round(float(tl[l]), 3), int(kl[l]), round(float(tref[l]), 2), round(float(rho[l]), 5), round(float(ref[l]), 5))])
    return {'tag': model.tag, 'placement': placement, 'controller': controller, 'duration_s': steps * dt, 'dt': dt, 'cells': cells,
            'refresh_J': E, 'refresh_W_mean': E / (steps * dt), 'rho_mean': rho_sum / (steps * dt), 'p_mean': {k: v / (steps * dt) for k, v in psum.items()},
            'switches': switches, 'under_refresh_s': under_s, 'under_refresh_GB_s': under_GBs, 'cannot_keep_up_s': infeasible_s,
            'k_max': kmax_seen, 'k_time_s': ktime, 'rows': rows, 'first': first}


# ---------------------------------------------------------------------- output files
def write_steady(results, P, out):
    os.makedirs(out, exist_ok=True)
    d = P['dram']
    f = {n: open(os.path.join(out, n + '.csv'), 'w', newline='') for n in ('refresh_per_layer', 'refresh_per_region', 'placement', 'refresh_energy', 'error_rates')}
    w = {n: csv.writer(fh) for n, fh in f.items()}
    key = ['tag', 'case', 'placement', 'controller', 'config']
    w['refresh_per_layer'].writerow(key + ['layer', 'hottest_C', 'step_strong', 'tREFI_strong_ns', 'step_relaxed', 'tREFI_relaxed_ns', 'tREFI_effective_ns',
                                           'busy_fraction', 'bandwidth_left', 'refresh_W', 'access_W', 'can_keep_up'])
    w['refresh_per_region'].writerow(key + ['layer', 'region', 'hottest_C', 'step_strong', 'step_relaxed', 'window_strong_ms', 'window_relaxed_ms',
                                            'strong_GB', 'relaxed_GB'])
    w['placement'].writerow(key + ['granularity', 'class', 'layer', 'region', 'GB', 'share_of_class', 'row_class', 'cell_fill'])
    w['refresh_energy'].writerow(key + ['refresh_W_total', 'refresh_W_vs_A', 'bandwidth_left_min', 'time_per_token_vs_A', 'hottest_dram_C', 'max_step',
                                        'can_keep_up', 'iterations', 'converged'])
    w['error_rates'].writerow(key + ['class', 'row_class', 'bit_error_rate'] + ['x%g' % x for x in P['retention']['pessimism'][1:]] + ['flipped_bits_per_GB'])
    base = {(r['tag'], r['case']): r for r in results if r['placement'] == 'interleaved' and r['controller'] == 'stack_wide'}
    for r in results:
        k = [r[x] for x in key]; C = r['cells']; tm = C.tmax(r['T'])
        rel = set(P['controller']['relaxed_classes']) if r['controller'].endswith('_relaxed') else set()
        for l in range(C.N):
            g = np.flatnonzero(C.layer == l); ksl, krl = int(r['ks'][g].max()), int(r['kr'][g].max())
            w['refresh_per_layer'].writerow(k + ['dram_%d' % (l + 1), '%.3f' % tm[g].max(), ksl, '%.2f' % trefi_ns(ksl, P), krl, '%.2f' % trefi_ns(krl, P),
                                                 '%.2f' % r['trefi_eff_ns'][l], '%.5f' % r['rho'][l], '%.5f' % max(0.0, 1 - r['rho'][l]),
                                                 '%.5f' % r['refresh_W'][l], '%.4f' % r['access_W'][l], int(r['rho'][l] < 1)])
        for j in range(C.n):
            w['refresh_per_region'].writerow(k + ['dram_%d' % (C.layer[j] + 1), C.name[j], '%.3f' % tm[j], int(r['ks'][j]), int(r['kr'][j]),
                                                  '%.4g' % (d['window_base_ms'] / 2.0 ** r['ks'][j]), '%.4g' % (d['window_base_ms'] / 2.0 ** r['kr'][j]),
                                                  '%.4f' % r['strong_GB'][j], '%.4f' % r['relaxed_GB'][j]])
            for c in CLASSES:
                if r['alloc'][c][j] > 1e-12:
                    w['placement'].writerow(k + [r['granularity'], c, 'dram_%d' % (C.layer[j] + 1), C.name[j], '%.5f' % r['alloc'][c][j],
                                                 '%.6f' % (r['alloc'][c][j] / r['alloc'][c].sum()), 'relaxed' if c in rel else 'strong',
                                                 '%.4f' % (sum(r['alloc'][x][j] for x in CLASSES) / C.cap[j])])
        b = base.get((r['tag'], r['case']))
        vs = lambda a, bb: '' if b is None or not np.isfinite(a) or not np.isfinite(bb) or bb == 0 else '%.5f' % (a / bb)
        w['refresh_energy'].writerow(k + ['%.5f' % r['refresh_W'].sum(), vs(r['refresh_W'].sum(), b['refresh_W'].sum() if b else 0),
                                          '%.5f' % max(0.0, 1 - r['rho'].max()), vs(r['time_per_token'], b['time_per_token'] if b else 0),
                                          '%.3f' % tm.max(), int(r['ks'].max()), int(r['feasible']), r['iterations'], int(r['converged'])])
        for c in CLASSES:
            p = r['p'][c]
            w['error_rates'].writerow(k + [c, 'relaxed' if c in rel else 'strong', '%.4e' % p] +
                                      ['%.4e' % min(0.5, p * x) for x in P['retention']['pessimism'][1:]] + ['%.4g' % (p * BITS_PER_GB)])
    for fh in f.values(): fh.close()
    # the error-rate grid step 7 should cover: six log-spaced rates per KV class spanning what the configurations produce
    with open(os.path.join(out, 'error_rate_range.csv'), 'w', newline='') as fh:
        ww = csv.writer(fh); ww.writerow(['class', 'lowest_nonzero', 'highest_x%g' % max(P['retention']['pessimism'])] + ['rate_%d' % i for i in range(1, 7)])
        for c in ('local_kv', 'global_kv'):
            v = np.array([r['p'][c] for r in results]); nz = v[v > 0]
            if len(nz) == 0: ww.writerow([c, 0, 0] + [''] * 6); continue
            lo, hi = nz.min(), min(0.5, nz.max() * max(P['retention']['pessimism']))
            lo = min(lo, hi / 1e3)
            ww.writerow([c, '%.3e' % nz.min(), '%.3e' % hi] + ['%.2e' % x for x in np.logspace(math.log10(lo) - 0.5, math.log10(hi) + 0.5, 6).clip(max=0.5)])


def write_stack3d(results, P, out, gpgpusim_config=''):
    """For each (design, case): placement.csv and refresh_per_layer.csv in the stack3d format, one id per placement + controller
    pair (its letter A-G, otherwise 'placement+controller'); the same id goes to --placement-id and --controller of
    stack3d_prep.py and power_model.py. args.json holds the other options those tools need to agree with this run
    (class bytes, capacity, number of layers), and commands.txt ready-made command lines.
    placement_units.csv is for the *_random placements: the die of every piece of the class placed at random (piece u = the
    class's u-th attention layer in model order). stack3d_prep.py --placement-units puts each KV tensor on its die with it;
    placement.csv holds the same placement as shares per class, which is all the power model needs."""
    groups = {}
    for r in results: groups.setdefault((r['tag'], r['case']), []).append(r)
    cap_b = P['power']['stack']['layer_capacity_bytes']; base = P['power']['stack']['trefi_ns']
    for (tag, case), rs in groups.items():
        d = os.path.join(out, tag, case); os.makedirs(d, exist_ok=True)
        info = {'tag': tag, 'case': case, 'n_layers': rs[0]['cells'].N, 'layer_capacity': cap_b, 'unused_rows': P['power']['stack']['unused_rows'],
                'tRFC_ns': P['power']['dram']['trfc_ns'], 'channels_per_layer': rs[0].get('channels', P['power']['stack']['channels_per_layer']),
                'gpgpusim_config': os.path.abspath(gpgpusim_config) if gpgpusim_config else '', 'configs': {}}
        with open(os.path.join(d, 'placement.csv'), 'w', newline='') as fp, open(os.path.join(d, 'refresh_per_layer.csv'), 'w', newline='') as fr, \
                open(os.path.join(d, 'placement_units.csv'), 'w', newline='') as fu:
            wp, wr, wu = csv.writer(fp), csv.writer(fr), csv.writer(fu)
            wp.writerow(['placement', 'class', 'layer', 'share']); wr.writerow(['controller', 'layer', 'trefi_strong_ns', 'trefi_relaxed_ns'])
            wu.writerow(['placement', 'class', 'unit', 'layer'])
            for r in rs:
                C = r['cells']; cid = config_id(r['placement'], r['controller']); sh = layer_shares(r['alloc'], C)
                for c, where in r.get('units', {}).items():
                    for u, l in enumerate(where): wu.writerow([cid, c, u, l])
                for c in CLASSES:
                    if r['placement'] == 'interleaved':
                        wp.writerow([cid, c, 0, '*'])                  # identity: the stock address interleaving, an even split
                    else:
                        for l in range(C.N): wp.writerow([cid, c, l, '%.9f' % sh[c][l]])
                approx = False
                for l in range(C.N):
                    g = np.flatnonzero(C.layer == l)
                    s_gb, r_gb = r['strong_GB'][g], r['relaxed_GB'][g]
                    s_rate = (s_gb * 2.0 ** r['ks'][g]).sum() / s_gb.sum() if s_gb.sum() > 0 else 2.0 ** r['ks'][g].max()
                    r_rate = (r_gb * 2.0 ** r['kr'][g]).sum() / r_gb.sum() if r_gb.sum() > 0 else s_rate
                    if r_rate > s_rate * (1 + 1e-12): r_rate, approx = s_rate, True     # stack3d needs relaxed >= strong interval
                    wr.writerow([cid, l, '%.4f' % (base / s_rate), '%.4f' % (base / r_rate)])
                cb = {c: r['traffic'][c]['stored_GB'] * 1e9 for c in CLASSES}
                info['configs'][cid] = {'placement': r['placement'], 'controller': r['controller'],
                                        'placement_units': sorted(c for c, w in r.get('units', {}).items() if w),
                                        'class_bytes': ','.join('%s=%.0f' % (c, cb[c]) for c in CLASSES),
                                        'refresh_W_per_layer': [round(float(x), 6) for x in r['refresh_W']],
                                        'dram_W_per_layer_without_refresh': [round(float(x), 6) for x in r['access_W']],
                                        'per_region_rates_averaged': bool(r['controller'].startswith('per_region')), 'relaxed_rate_clamped': approx,
                                        # False: some die would refresh more than 100% of the time (tREFI < tRFC). The controller
                                        # counts refresh power at 100% busy; power_model.py's Eq 5 does not cap, so the two disagree
                                        # and the design point is not one the simulator should run
                                        'refresh_keeps_up': bool((r['rho'] < 1).all())}
        bad = [c for c, v in info['configs'].items() if not v['refresh_keeps_up']]
        if bad:
            print('warning: %s/%s: refresh cannot keep up (tREFI < tRFC) for %s; see refresh_keeps_up in args.json' % (tag, case, ', '.join(bad)))
        json.dump(info, open(os.path.join(d, 'args.json'), 'w'), indent=1)
        cid = next(iter(info['configs'])); cfg = info['configs'][cid]
        with open(os.path.join(d, 'commands.txt'), 'w') as f:
            f.write('# from the repo root; ID is any key of configs in args.json (here %s)\n' % cid)
            f.write('python3 stack3d/tools/stack3d_prep.py --gpgpusim-config <gpgpusim.config> --ranges <ranges.csv> '
                    '--placement %s/placement.csv --placement-id ID --refresh %s/refresh_per_layer.csv --controller ID '
                    '--class-bytes <class_bytes of ID> --layer-capacity %.0f --n-layers %d --unused-rows %s --tRFC-ns %g --out <run_inputs>\n'
                    % (d, d, cap_b, info['n_layers'], info['unused_rows'], info['tRFC_ns']))
            f.write('#   for an ID with placement_units in args.json (a *_random placement) add: --placement-units %s/placement_units.csv\n' % d)
            f.write('python3 stack3d/power/power_model.py run --run-dir <RUN> --out <POWER> --params <the --power-params used here> --n-layers %d '
                    '--placement %s/placement.csv --placement-id ID --refresh %s/refresh_per_layer.csv --controller ID --class-bytes <class_bytes of ID>%s\n'
                    % (info['n_layers'], d, d, ' --gpgpusim-config %s' % info['gpgpusim_config'] if gpgpusim_config else ''))


def designs(net, only):
    files = [net] if net.endswith('.npz') else sorted(glob.glob(os.path.join(net, '*.npz')))
    if only: files = [f for f in files if re.search(only, os.path.basename(f))]
    if not files: raise SystemExit('no design files match in %s' % net)
    return files


def inputs(a, P):
    """(traffic, cases or workload source) from --run-dir, or from hand-written --traffic and --power / --workload files."""
    if a.run_dir:
        run = from_run.Run(a.run_dir, a.power_params, getattr(a, 'bin_s', 0.1))
        return run.traffic, run
    if not a.traffic: raise SystemExit('give --run-dir, or --traffic with --power / --workload')
    return read_traffic(a.traffic), None


def for_design(P, cases, N, gpgpusim_config):
    """With --gpgpusim-config, channels per die = -gpgpu_n_mem / dies of this design (as power_model.py --gpgpusim-config does);
    background and refresh power scale with it. Returns (params, cases) for the design; ValueError if it does not divide."""
    if not gpgpusim_config: return P, cases
    import stack3d_prep as prep
    n_mem = int(prep.read_config_option(gpgpusim_config, '-gpgpu_n_mem'))
    if n_mem % N: raise ValueError('-gpgpu_n_mem %d is not divisible by %d dies' % (n_mem, N))
    Q = copy.deepcopy(P); Q['power']['stack']['channels_per_layer'] = n_mem // N
    d = Q['power']['dram']; bg = Q['power']['stack']['channels_per_layer'] * d['idd3n_a'] * d['vdd']
    return Q, [c if c.class_W is None else Case(c.name, c.compute_W, c.sram_W, bg, c.class_W) for c in cases]


def seeds_of(a):
    return [int(x) for x in a.seeds.split(',')] if a.seeds else []


def cmd_steady(a):
    P = load_params(a.params, a.power_params)
    traffic, run = inputs(a, P)
    phases = a.phases.split(',') if a.phases else None
    cases = cases_from_run(run, phases) if run else [Case(n, c, s, dram_W=d) for n, c, s, d in read_power_cases(a.power)]
    files = designs(a.net, a.only)
    pls = with_seeds(PLACEMENTS if a.placements == 'all' else a.placements.split(','), seeds_of(a))
    cts = CONTROLLERS if a.controllers == 'all' else a.controllers.split(',')
    res = []; skipped = []; t0 = time.time()
    for f in files:
        m = StackModel(f)
        try:
            Pd, cases_d = for_design(P, cases, m.N, a.gpgpusim_config)
        except ValueError as e:
            skipped.append((m.tag, '*', '*', '*', str(e))); continue
        for case in cases_d:
            for pl in pls:
                for ct in cts:
                    try:
                        r = solve_steady(m, Pd, traffic, case, pl, ct, a.regions); r['channels'] = Pd['power']['stack']['channels_per_layer']
                        res.append(r)
                    except ValueError as e:
                        skipped.append((m.tag, case.name, pl, ct, str(e)))
    write_steady(res, P, a.out)
    if a.stack3d: write_stack3d(res, P, os.path.join(a.out, 'stack3d'), a.gpgpusim_config)
    json.dump(P, open(os.path.join(a.out, 'params_used.json'), 'w'), indent=1)
    with open(os.path.join(a.out, 'skipped.csv'), 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['tag', 'case', 'placement', 'controller', 'reason']); w.writerows(skipped)
    print('%d designs x %d cases x %d placements x %d controllers: %d solved, %d skipped (see skipped.csv), %d not converged  (%.1f s) -> %s'
          % (len(files), len(cases), len(pls), len(cts), len(res), len(skipped), sum(not r['converged'] for r in res), time.time() - t0, a.out))


def cmd_loop(a):
    P = load_params(a.params, a.power_params)
    traffic, run = inputs(a, P)
    m = StackModel(a.net, a.heatsink_J_per_K)
    phases = workload_from_run(run) if run else [(n, s, Case(n, c, sr, dram_W=d)) for n, s, c, sr, d in read_workload(a.workload)]
    P, cs = for_design(P, [ph[2] for ph in phases], m.N, a.gpgpusim_config)
    phases = [(ph[0], ph[1], c) for ph, c in zip(phases, cs)]
    pls = with_seeds(PLACEMENTS if a.placement == 'all' else a.placement.split(','), seeds_of(a))
    cts = CONTROLLERS if a.controller == 'all' else a.controller.split(',')
    os.makedirs(a.out, exist_ok=True); summ = []
    for pl in pls:
        for ct in cts:
            t0 = time.time()
            try:
                r = run_loop(m, P, traffic, phases, pl, ct, a.regions, dt=a.dt, duration=a.duration)
            except ValueError as e:                  # e.g. a random placement without the number of pieces, or data that does not fit
                print('%-24s %-20s skipped: %s' % (pl, ct, e)); continue
            N = r['cells'].N
            with open(os.path.join(a.out, 'timeseries_%s_%s.csv' % (pl, ct)), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['t_s', 'phase'] + ['dram_%d.%s' % (l + 1, x) for l in range(N) for x in ('hottest_C', 'step', 'tREFI_eff_ns', 'busy_fraction', 'refresh_W')])
                w.writerows(r['rows'])
            summ.append([m.tag, pl, ct, LETTER.get((pl, ct), ''), r['duration_s'], '%.4f' % r['refresh_J'].sum(), '%.5f' % r['refresh_W_mean'].sum(),
                         '%.5f' % (1 - r['rho_mean'].max()), r['k_max'], r['switches'], '%.4f' % r['under_refresh_s'], '%.4f' % r['cannot_keep_up_s']] +
                        ['%.4e' % r['p_mean'][c] for c in CLASSES])
            print('%-24s %-20s refresh %.3f J (%.4f W mean), worst-layer bandwidth left %.3f, max step %d, %d rate changes, under-refreshed %.3f s  (%.1f s)'
                  % (pl, ct, r['refresh_J'].sum(), r['refresh_W_mean'].sum(), 1 - r['rho_mean'].max(), r['k_max'], r['switches'], r['under_refresh_s'], time.time() - t0))
    with open(os.path.join(a.out, 'loop_summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['tag', 'placement', 'controller', 'config', 'duration_s', 'refresh_J', 'refresh_W_mean', 'bandwidth_left_worst_layer', 'max_step', 'rate_changes',
                    'under_refreshed_s', 'cannot_keep_up_s'] + ['bit_error_rate_' + c for c in CLASSES])
        w.writerows(summ)
    json.dump(P, open(os.path.join(a.out, 'params_used.json'), 'w'), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--run-dir', default='', help='step 4a serving run (traffic.csv, kv_idle.csv, meta.json)')
        p.add_argument('--power-params', default='', help='power_model.py --params JSON, e.g. stack3d/power/logic_params_a100.json')
        p.add_argument('--traffic', default='', help='hand-written data description instead of --run-dir (see read_traffic)')
        p.add_argument('--params', default='', help='JSON overriding DEFAULTS of this file')
        p.add_argument('--gpgpusim-config', default='', help='the simulator config of step 9: channels per die = its -gpgpu_n_mem / dies '
                       '(as power_model.py --gpgpusim-config); default channels_per_layer from the power parameters (8)')
        p.add_argument('--out', required=True); p.add_argument('--regions', default='hotcool', help='die regions: hotcool, die, or tilesK')
        p.add_argument('--seeds', default='', help='run every *_random placement once per seed, e.g. 0,1,2,3,4, as name_s<seed> '
                       '(default: once, with placement.random_seed)')

    p = sub.add_parser('steady'); common(p)
    p.add_argument('--net', required=True, help='step 2 net folder or one .npz'); p.add_argument('--only', default='', help='regex on design file names')
    p.add_argument('--power', default='', help='hand-written power cases instead of --run-dir (case,compute_W,sram_W,dram_W_per_die)')
    p.add_argument('--phases', default='', help='with --run-dir: which phases to solve (default all present: prefill,decode,mixed,idle,busy,all)')
    p.add_argument('--placements', default='all'); p.add_argument('--controllers', default='all')
    p.add_argument('--stack3d', action='store_true', help='also write placement.csv / refresh_per_layer.csv for stack3d_prep.py and power_model.py')
    p = sub.add_parser('loop'); common(p)
    p.add_argument('--net', required=True, help='one .npz'); p.add_argument('--workload', default='', help='hand-written workload instead of --run-dir')
    p.add_argument('--placement', default='all'); p.add_argument('--controller', default='all')
    p.add_argument('--dt', type=float, default=0.005); p.add_argument('--duration', type=float, default=0.0)
    p.add_argument('--bin-s', type=float, default=0.1, help='with --run-dir: power time bin (power_model.py --dt)')
    p.add_argument('--heatsink_J_per_K', type=float, default=0.0)
    a = ap.parse_args(argv)
    {'steady': cmd_steady, 'loop': cmd_loop}[a.cmd](a)


if __name__ == '__main__':
    main()
