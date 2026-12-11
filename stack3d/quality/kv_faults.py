"""Step 7: bit flips in a stored KV cache (Eq 6 error rates applied to bf16 K and V).

Every stored bit of a layer's K and V flips independently with probability p, p_local for sliding-window
(local) layers and p_global for full-attention (global) layers. Instead of one Bernoulli draw per bit:

    K = Poisson inverse CDF at a seeded uniform u, with mean n_bits * p     how many bits flip
    the first K distinct positions of a seeded stream of bit positions

Neither u nor the stream depends on p, and the inverse CDF never decreases as the mean grows, so for the same
(seed, item, layer, tensor) a larger rate flips a superset of the bits a smaller rate flips (common random
numbers: neighbouring grid cells differ only by the extra flips). This matters most at low rates, where a tensor
sees about 0.01 flips and independent draws would make neighbouring cells unrelated.
The flip is an XOR on the 16-bit pattern; a NaN or inf it creates is kept, as real hardware would.

The math works on numpy uint16 arrays and needs no torch (tests run without it). flip_cache() applies it to a
transformers cache on the GPU.
"""
import math
from statistics import NormalDist

import numpy as np

BITS = 16
CLASSES = ('local_kv', 'global_kv')


def layer_classes(config):
    """Class of each decoder layer from config.layer_types (Gemma 2: sliding_attention / full_attention).
    Without layer_types, Gemma 2's pattern: even layers sliding (local), odd layers global."""
    types = getattr(config, 'layer_types', None)
    if types:
        return ['local_kv' if 'sliding' in t else 'global_kv' for t in types]
    return ['local_kv' if i % 2 == 0 else 'global_kv' for i in range(config.num_hidden_layers)]


def rngs(seed, item, layer, tensor):
    """(count rng, position rng) for one tensor. Neither depends on p (nested flip sets)."""
    base = [int(seed), int(item), int(layer), int(tensor)]
    return np.random.default_rng(base + [1]), np.random.default_rng(base + [0])


EXACT_MEAN = 50.0          # up to this mean the Poisson inverse CDF is summed exactly; above, the normal approximation


def flip_count(n_bits, p, u):
    """Bits that flip out of n_bits at rate p: the Poisson(n_bits * p) inverse CDF at u (uniform in [0, 1)).
    Non-decreasing in p for a fixed u."""
    if p <= 0 or n_bits <= 0:
        return 0
    if p >= 1:
        return int(n_bits)
    lam = n_bits * p
    if lam <= EXACT_MEAN:
        k, term = 0, math.exp(-lam)
        cdf = term
        while cdf <= u and k < n_bits:
            k += 1
            term *= lam / k
            cdf += term
        return k
    z = NormalDist().inv_cdf(min(max(u, 1e-15), 1 - 1e-15))
    return int(min(n_bits, max(0, math.floor(lam + math.sqrt(lam) * z + 0.5))))


def distinct_positions(n_bits, k, rng):
    """The first k distinct values of a uniform stream over [0, n_bits). Draws about 2k at a time: callers keep
    k / n_bits below DENSE_P, so repeats are rare (a large fixed draw made every call cost a 1M-element sort)."""
    if k <= 0:
        return np.zeros(0, dtype=np.int64)
    if k > n_bits:
        raise ValueError('more flips than bits')
    if 2 * k > n_bits:                      # dense: a permutation prefix is exact and cheap enough
        return rng.permutation(n_bits)[:k].astype(np.int64)
    got = np.zeros(0, dtype=np.int64)
    while True:
        draw = rng.integers(0, n_bits, size=2 * (k - len(got)) + 16, dtype=np.int64)
        allp = np.concatenate([got, draw])
        _, first = np.unique(allp, return_index=True)
        got = allp[np.sort(first)]
        if len(got) >= k:
            return got[:k]


def element_masks(positions):
    """Bit positions -> (element index, uint16 XOR mask), one entry per element hit."""
    if len(positions) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.uint16)
    elem = positions // BITS
    mask = np.left_shift(np.uint16(1), (positions % BITS).astype(np.uint16)).astype(np.uint16)
    order = np.argsort(elem, kind='stable')
    elem, mask = elem[order], mask[order]
    uniq, start = np.unique(elem, return_index=True)
    return uniq, np.bitwise_or.reduceat(mask, start).astype(np.uint16)    # distinct bits: OR == XOR


# ECC: 0 = none (every flip reaches the model). N > 0 = single-error-correcting code over N-bit words: a word with one
# flipped bit is corrected on read, a word with two or more is not (SECDED detects a double error; the data is still
# wrong), so only those flips stay. Set from the command line (quality_grid.py run --ecc 64).
ECC_WORD_BITS = 0


def ecc_filter(positions, word_bits):
    """Keep the bit positions whose word (position // word_bits) was hit at least twice."""
    if word_bits <= 0 or len(positions) < 2:
        return positions if word_bits <= 0 else positions[:0]
    word = positions // word_bits
    _, inv, cnt = np.unique(word, return_inverse=True, return_counts=True)
    return positions[cnt[inv] >= 2]


def plan_flips(n_elems, p, seed, item, layer, tensor):
    """Which elements of one tensor flip and with which mask; also the number of bits flipped (after ECC, if any)."""
    rc, rp = rngs(seed, item, layer, tensor)
    k = flip_count(n_elems * BITS, p, rc.random())
    pos = ecc_filter(distinct_positions(n_elems * BITS, k, rp), ECC_WORD_BITS)
    idx, masks = element_masks(pos)
    return idx, masks, len(pos)


def flip_u16(arr, p, seed, item, layer, tensor):
    """Flip bits of a flat uint16 numpy array in place. Returns bits flipped."""
    idx, masks, k = plan_flips(arr.size, p, seed, item, layer, tensor)
    arr[idx] ^= masks
    return k


def bf16_nonfinite(u16):
    """bf16 bit patterns that are inf or NaN: exponent bits (14..7) all ones."""
    return int(np.count_nonzero((u16 & 0x7F80) == 0x7F80))


# --------------------------------------------------------------------------------------------- torch / transformers
def cache_tensors(cache):
    """[(layer, tensor index 0=K 1=V, tensor)] for a transformers cache (5.x: cache.layers[i].keys/.values;
    older: cache.key_cache[i] / value_cache[i])."""
    out = []
    layers = getattr(cache, 'layers', None)
    if layers is not None:
        for i, L in enumerate(layers):
            for j, name in enumerate(('keys', 'values')):
                t = getattr(L, name, None)
                if t is not None and t.numel():
                    out.append((i, j, t))
        return out
    for i, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
        out += [(i, 0, k), (i, 1, v)]
    return out


# At and above this rate the positions come from one uniform number per bit on the GPU (flip where u < p) instead of
# a list of distinct positions, which gets slow at millions of flips per tensor. Both are exact Bernoulli(p) per bit
# and both keep the nested property; they use different random streams, so a rate just below and one just above
# this threshold do not share flips.
DENSE_P = 1e-4


def _torch_seed(seed, item, layer, tensor):
    return int(np.random.SeedSequence([int(seed), int(item), int(layer), int(tensor), 7]).generate_state(1, np.uint64)[0] >> 1)


def _flip_dense(flat, p, seed, item, layer, tensor, chunk=1 << 22):
    """flat: int16 view of one tensor. Returns bits flipped."""
    import torch
    gen = torch.Generator(device=flat.device); gen.manual_seed(_torch_seed(seed, item, layer, tensor))
    w = (2 ** torch.arange(BITS, device=flat.device, dtype=torch.int32))
    k = 0
    for s in range(0, flat.numel(), chunk):
        n = min(chunk, flat.numel() - s)
        hit = torch.rand((n, BITS), generator=gen, device=flat.device, dtype=torch.float64) < p
        k += int(hit.sum().item())
        m = (hit.to(torch.int32) * w).sum(dim=1)
        m = torch.where(m >= 32768, m - 65536, m).to(torch.int16)
        flat[s:s + n] ^= m
    return k


def flip_cache(cache, classes, rates, seed, item):
    """Flip bits in every stored K and V of a transformers cache, in place, on its device.
    classes: layer -> 'local_kv' | 'global_kv'; rates: class -> p. Returns per-class counts:
    bits stored, bits flipped, values that are inf/NaN after flipping."""
    import torch
    stats = {c: {'bits': 0, 'flipped': 0, 'nonfinite': 0} for c in CLASSES}
    for layer, j, t in cache_tensors(cache):
        c = classes[layer]; p = float(rates.get(c, 0.0)); s = stats[c]
        if t.dtype != torch.bfloat16:
            raise TypeError('KV cache is %s, expected bfloat16' % t.dtype)
        s['bits'] += t.numel() * BITS
        if p <= 0:
            continue
        # sliding-window layers hold a view (the last window - 1 positions) of the prefill's K/V: flip a contiguous
        # copy and write it back through the view, into the storage the next forward pass reads
        work = t if t.is_contiguous() else t.contiguous()
        flat = work.view(torch.int16).view(-1)
        if p >= DENSE_P and not ECC_WORD_BITS:      # with ECC the sparse path filters word by word
            k = _flip_dense(flat, p, seed, item, layer, j)
        else:
            idx, masks, k = plan_flips(t.numel(), p, seed, item, layer, j)
            if k:
                flat[torch.from_numpy(idx).to(t.device)] ^= torch.from_numpy(masks.view(np.int16)).to(t.device)
        if work is not t:
            t.copy_(work)
        s['flipped'] += k
        if k:
            s['nonfinite'] += int((~torch.isfinite(t)).sum().item())
    return stats


def count_bit_differences(a, b):
    """Bits that differ between two bf16 tensors of the same shape (torch)."""
    import torch
    x = (a.view(torch.int16) ^ b.view(torch.int16)).to(torch.int32) & 0xFFFF
    return int(sum(((x >> i) & 1).sum().item() for i in range(BITS)))
