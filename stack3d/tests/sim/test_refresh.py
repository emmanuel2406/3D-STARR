"""S4-S7, S12, S13: per-layer refresh behaves as the model says.

Refresh times are scaled down 4x (same tRFC/tREFI ratio) so a short kernel
still sees ~100 REFs per channel. The model is linear in the REF rate, so the
ratio-based checks are unaffected; only the fixed per-REF drain/precharge cost
is relatively larger, which the upper tolerances allow for.
"""
import math

import pytest

from conftest import H200_OVERRIDES, refresh_file, run_sim, stats_section

# H200 DRAM clock 3106 MHz: tREFI 3.9 us = 12113, 1.95 us = 6057, tRFC 280 ns = 870.
SCALE = 4
I_39 = 12113 // SCALE   # 3028
I_195 = 6057 // SCALE   # 1514
T_RFC = 870 // SCALE    # 217
T_RP = 19               # SM90_H200 gpgpu_dram_timing_opt RP


def refresh_opts(mode=1, seed=0):
    return H200_OVERRIDES + [
        "-stack3d_n_layers 4", "-stack3d_layer_map block",
        f"-stack3d_refresh_mode {mode}", "-stack3d_refresh_file refresh.cfg",
        f"-stack3d_tRFC {T_RFC}", f"-stack3d_tRFCpb {T_RFC // 2}",
        f"-stack3d_refresh_phase_seed {seed}"]


@pytest.fixture(scope="module")
def off(builds, variants):
    return run_sim("patched", variants["stream_long"], H200_OVERRIDES, "R_off")


@pytest.fixture(scope="module")
def uniform39(builds, variants):
    cfg = refresh_file([(I_39, I_39, 0.0)] * 4)
    return run_sim("patched", variants["stream_long"], refresh_opts(), "R_uniform39",
                   files={"refresh.cfg": cfg})


def test_S4_ref_count(uniform39):
    ref = uniform39["ref"]
    assert len(ref) == 48
    per_layer = 12
    for ch, r in ref.items():
        rank = ch % per_layer
        phi = (rank + 0.5) / per_layer * I_39
        expect = math.floor((r["n_cmd"] - 1 - phi) / I_39) + 1
        assert expect - 1 <= r["n_ref"] <= expect, (ch, r["n_ref"], expect)
    # enough events for the +-1 check to mean something (stream_long gives ~29 per channel)
    assert min(r["n_ref"] for r in ref.values()) >= 20


@pytest.mark.parametrize("interval", [I_39, I_195], ids=["3.9us", "1.95us"])
def test_S5_eq2_emerges(builds, variants, off, interval):
    cfg = refresh_file([(interval, interval, 0.0)] * 4)
    on = run_sim("patched", variants["stream_long"], refresh_opts(),
                 f"R_eq2_{interval}", files={"refresh.cfg": cfg})
    rho_model = T_RFC / interval
    for l in range(4):
        rho = on["rho_layer"][l]
        # each REF blocks a bank for tRFC, plus tRP if that bank had a row open
        assert rho_model * 0.97 <= rho <= (T_RFC + T_RP) / interval * 1.03, (l, rho, rho_model)
    slow = on["tot_cycles"] / off["tot_cycles"]
    bound = 1 / (1 - rho_model)
    print(f"interval={interval}: rho_model={rho_model:.4f} measured={on['rho_layer']} "
          f"slowdown={slow:.4f} 1/(1-rho)={bound:.4f}")
    assert bound * 0.97 <= slow <= bound * 1.25


def test_S6_per_layer_independent(builds, variants, uniform39):
    cfg = refresh_file([(I_195, I_195, 0.0)] + [(I_39, I_39, 0.0)] * 3)
    r = run_sim("patched", variants["stream_long"], refresh_opts(), "R_perlayer",
                files={"refresh.cfg": cfg})
    rate = {ch: x["n_ref"] / x["n_cmd"] for ch, x in r["ref"].items()}
    for ch, x in r["ref"].items():
        expect = 1 / I_195 if x["layer"] == 0 else 1 / I_39
        assert abs(rate[ch] - expect) <= 2 / x["n_cmd"], (ch, rate[ch], expect)
    assert r["rho_layer"][0] > 1.8 * max(r["rho_layer"][1:])


def test_S7_relaxed_rows(builds, variants):
    fs = [0.0, 0.5, 1.0, 0.25]
    cfg = refresh_file([(I_195, I_39, f) for f in fs])
    r = run_sim("patched", variants["stream_long"], refresh_opts(), "R_relaxed",
                files={"refresh.cfg": cfg})
    for l, f in enumerate(fs):
        expect_rate = (1 - f) / I_195 + f / I_39  # Eq 2' REF rate
        chans = [x for x in r["ref"].values() if x["layer"] == l]
        n = sum(x["n_ref"] for x in chans)
        t = sum(x["n_cmd"] for x in chans)
        assert abs(n / t - expect_rate) <= 3 * len(chans) / t, (l, n / t, expect_rate)
        rho_model = T_RFC * expect_rate
        assert rho_model * 0.97 <= r["rho_layer"][l] <= (T_RFC + T_RP) * expect_rate * 1.03


def test_S7b_per_bank_mode(builds, variants):
    cfg = refresh_file([(I_39, I_39, 0.0)] * 4)
    r = run_sim("patched", variants["stream_long"], refresh_opts(mode=2), "R_perbank",
                files={"refresh.cfg": cfg})
    for ch, x in r["ref"].items():
        # nbk REFpb per tREFI, each blocking one bank for tRFCpb
        expect = x["n_cmd"] * x["nbk"] / I_39
        assert abs(x["n_ref"] - expect) <= x["nbk"] + 1, (ch, x["n_ref"], expect)


def test_S12_deterministic(builds, variants, uniform39):
    cfg = refresh_file([(I_39, I_39, 0.0)] * 4)
    again = run_sim("patched", variants["stream_long"], refresh_opts(), "R_uniform39_again",
                    files={"refresh.cfg": cfg})
    assert again["tot_cycles"] == uniform39["tot_cycles"]
    assert stats_section(again["text"]) == stats_section(uniform39["text"])
    assert again["ref"] == uniform39["ref"]


def test_S13_phase_sensitivity(builds, variants):
    """Not a pass/fail physics check: reports how much REF phase moves a short run."""
    cfg = refresh_file([(I_195, I_39, 0.3)] + [(I_39, I_39, 0.3)] * 3)
    cyc = []
    for seed in (0, 1, 2, 3):
        r = run_sim("patched", variants["decode"], refresh_opts(seed=seed),
                    f"R_phase_{seed}", files={"refresh.cfg": cfg})
        cyc.append(r["tot_cycles"])
    spread = (max(cyc) - min(cyc)) / min(cyc)
    print(f"S13 decode cycles by phase seed {cyc}: spread {100 * spread:.2f}%")
    assert spread < 0.10
