"""S1-S3: with the features off, the patched simulator must be identical to stock."""
import pytest

from conftest import H200_OVERRIDES, run_sim, stats_section


@pytest.mark.parametrize("trace", ["stream", "decode"])
@pytest.mark.parametrize("overrides", [False, True], ids=["stock-cfg", "h200-overrides"])
def test_S1_refresh_off_identical(builds, variants, trace, overrides):
    opts = H200_OVERRIDES if overrides else []
    tag = f"S1_{trace}_{'ovr' if overrides else 'cfg'}"
    a = run_sim("stock", variants[trace], opts, tag + "_stock")
    b = run_sim("patched", variants[trace], opts, tag + "_patched")
    assert a["tot_cycles"] == b["tot_cycles"]
    sa, sb = stats_section(a["text"]), stats_section(b["text"])
    diff = [(x, y) for x, y in zip(sa, sb) if x != y]
    assert len(sa) == len(sb) and not diff, diff[:5]


@pytest.mark.parametrize("trace", ["stream", "decode"])
def test_S2_layers_without_refresh_identical(builds, variants, trace):
    a = run_sim("stock", variants[trace], H200_OVERRIDES, f"S2_{trace}_stock")
    b = run_sim("patched", variants[trace],
                H200_OVERRIDES + ["-stack3d_n_layers 4", "-stack3d_layer_map block"],
                f"S2_{trace}_patched")
    assert a["tot_cycles"] == b["tot_cycles"]
    assert stats_section(a["text"]) == stats_section(b["text"])


def test_S3_placement_A_identical(builds, variants):
    rng = open(f"{variants['stream']}/stream_range.csv").read().splitlines()[1].split(",")
    pmap = f"0x{rng[0]} 0x{rng[1]} weights *\n"
    a = run_sim("stock", variants["stream"], H200_OVERRIDES, "S3_stock")
    b = run_sim("patched", variants["stream"],
                H200_OVERRIDES + ["-stack3d_n_layers 4",
                                  "-stack3d_placement_file placement.map"],
                "S3_patched", files={"placement.map": pmap})
    assert a["tot_cycles"] == b["tot_cycles"]
    assert stats_section(a["text"]) == stats_section(b["text"])
    assert b["placement"][0] == 0  # nothing translated
