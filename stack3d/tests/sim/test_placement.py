"""S8-S11: tensor placement routes bytes to the layers it should."""
import os
import subprocess
import sys

import pytest

from conftest import H200_OVERRIDES, REPO, WORK, refresh_file, run_sim
from collect_results import layer_map

SHARES = [0.5, 0.3, 0.2, 0.0]


def stream_range(variants, key="stream"):
    s, e = open(os.path.join(variants[key], "stream_range.csv")).read().splitlines()[1].split(",")[:2]
    return int(s, 16), int(e, 16)


def pmap_line(start, end, shares, cls="weights"):
    tail = " ".join(str(x) for x in shares) if shares else "*"
    return f"0x{start:x} 0x{end:x} {cls} {tail}\n"


def place_opts(extra=()):
    return H200_OVERRIDES + ["-stack3d_n_layers 4", "-stack3d_layer_map block",
                             "-stack3d_placement_file placement.map", *extra]


def read_dump(path):
    g, ranges, chunks = None, [], []
    for line in open(path):
        t = line.split()
        if t[0] == "G":
            g = (int(t[1]), int(t[2], 16), int(t[3]))
        elif t[0] == "R":
            ranges.append(t[1:])
        elif t[0] == "C":
            chunks.append((int(t[1], 16), int(t[2], 16), int(t[3]), int(t[4])))
    return g, ranges, chunks


@pytest.mark.parametrize("config,n_mem,exp_chunk", [("SM90_H200", 48, None),
                                                     ("SM80_A100", 40, 256)])
def test_S8_placement_dump(builds, variants, config, n_mem, exp_chunk):
    s, e = stream_range(variants)
    opts = place_opts(["-stack3d_placement_dump placement.dump"])
    if config == "SM80_A100":
        opts = [o for o in opts if "chiplet" not in o and "simple_dram" not in o]
    r = run_sim("patched", variants["stream"], opts, f"P_dump_{config}", config=config,
                files={"placement.map": pmap_line(s, e, SHARES)})
    (chunk, base, nl), ranges, chunks = read_dump(os.path.join(r["dir"], "placement.dump"))
    print(f"{config}: probed chunk = {chunk} B")
    if exp_chunk:
        assert chunk == exp_chunk
    assert 128 <= chunk <= 4096
    lm = layer_map("block", n_mem, 4)
    n = (e - s) // chunk
    counts = [int(x) for x in ranges[0][3:]]
    assert sum(counts) == n
    for l, sh in enumerate(SHARES):
        assert abs(counts[l] - sh * n) <= 1
    assert len(chunks) == n
    pas = [c[1] for c in chunks]
    assert len(set(pas)) == n                      # injective
    assert all(pa >= base for pa in pas)           # never collides with user VAs
    assert all(lm[ch] == layer for _, _, ch, layer in chunks)
    got = [0] * 4
    for _, _, _, layer in chunks:
        got[layer] += 1
    assert got == counts


def test_S9_bytes_follow_placement(builds, variants):
    s, e = stream_range(variants)
    r = run_sim("patched", variants["stream"], place_opts(), "P_bytes",
                files={"placement.map": pmap_line(s, e, SHARES)})
    tot = sum(r["bytes_layer"])
    share = [b / tot for b in r["bytes_layer"]]
    print(f"S9 per-layer DRAM byte share {share} vs placement {SHARES}")
    for l in range(4):
        assert abs(share[l] - SHARES[l]) <= 0.02
    assert r["placement"][0] > 0


def test_S9b_identity_spreads_evenly(builds, variants):
    r = run_sim("patched", variants["stream"], H200_OVERRIDES + ["-stack3d_n_layers 4"],
                "P_bytes_identity")
    tot = sum(r["bytes_layer"])
    share = [b / tot for b in r["bytes_layer"]]
    print(f"S9b identity per-layer byte share {share}")
    assert all(abs(x - 0.25) <= 0.03 for x in share)


@pytest.fixture(scope="module")
def decode_ranges(variants):
    out = os.path.join(WORK, "variants", "decode_ranges.csv")
    if not os.path.exists(out):
        tool = os.path.join(REPO, "stack3d", "tools", "make_variant_traces.py")
        subprocess.run([sys.executable, "-I", tool, "ranges", variants["decode"], "--out", out],
                       check=True)
    rows = [l.split(",") for l in open(out).read().splitlines()[1:]]
    return [(int(a, 16), int(b, 16), c) for a, b, c, _ in rows]


def test_S10_routing_on_real_decode_kernels(builds, variants, decode_ranges):
    weights = [(a, b) for a, b, c in decode_ranges if c == "weights"]
    if not weights:
        pytest.skip("no read-only weight regions found in the truncated decode kernels")
    pmap = "".join(pmap_line(a, b, [0, 0, 0, 1]) for a, b in weights)
    ident = run_sim("patched", variants["decode"], H200_OVERRIDES + ["-stack3d_n_layers 4"],
                    "P_decode_identity")
    placed = run_sim("patched", variants["decode"], place_opts(), "P_decode_L3",
                     files={"placement.map": pmap})
    bi, bp = ident["bytes_layer"], placed["bytes_layer"]
    moved_in = bp[3] - bi[3]
    moved_out = sum(bi[:3]) - sum(bp[:3])
    print(f"S10 identity bytes {bi}  weights->L3 bytes {bp}  translated={placed['placement']}")
    assert placed["placement"][0] > 0
    assert moved_in > 0
    assert abs(moved_in - moved_out) <= 0.05 * sum(bi)   # bytes are moved, not created
    assert bp[3] / sum(bp) > bi[3] / sum(bi) + 0.05


def test_S11_placement_meets_refresh(builds, variants):
    s, e = stream_range(variants, "stream_long")
    from test_refresh import I_195, I_39, refresh_opts
    cfg = refresh_file([(I_195, I_195, 0.0)] + [(I_39, I_39, 0.0)] * 3)
    files_hot = {"refresh.cfg": cfg, "placement.map": pmap_line(s, e, [1, 0, 0, 0])}
    files_cool = {"refresh.cfg": cfg, "placement.map": pmap_line(s, e, [0, 0, 0, 1])}
    opts = refresh_opts() + ["-stack3d_placement_file placement.map"]
    hot = run_sim("patched", variants["stream_long"], opts, "P_refresh_hot", files=files_hot)
    cool = run_sim("patched", variants["stream_long"], opts, "P_refresh_cool", files=files_cool)
    print(f"S11 cycles: data in fast-refresh layer {hot['tot_cycles']}, "
          f"in slow-refresh layer {cool['tot_cycles']}")
    assert hot["tot_cycles"] > cool["tot_cycles"]
