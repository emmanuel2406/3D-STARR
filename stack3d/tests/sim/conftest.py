"""Tier-1 simulator test harness.

Environment
  STACK3D_BUILD   build root from stack3d/scripts/build.sh (default: <repo>/../3D-STARR-build)
  STACK3D_TRACES  pre-collected trace root (default: <repo>/../3D-STARR-traces)
  STACK3D_WORK    scratch dir for runs (default: <build>/test-runs)

The tests are skipped (not failed) when a build or the traces are missing.
"""
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "stack3d", "tools"))
import collect_results  # noqa: E402

BUILD = os.environ.get("STACK3D_BUILD", os.path.join(REPO, "..", "3D-STARR-build"))
TRACES = os.environ.get("STACK3D_TRACES", os.path.join(REPO, "..", "3D-STARR-traces"))
WORK = os.environ.get("STACK3D_WORK", os.path.join(BUILD, "test-runs"))
LLAMA = "H200/traces/device-0"  # prefix; the set is found by search below

# Options that make an H200 config usable for refresh/placement (see doc §2.3).
H200_OVERRIDES = ["-gpgpu_simple_dram_model 0", "-gpgpu_n_chiplet_partition 1"]

# Lines that legitimately differ between two otherwise identical runs:
#  - wall-clock rates and times;
#  - Bank_Level_Parallism_Col / GrpLevelPara / write_to_read_ratio_blp_rw_average:
#    upstream dram_t never initialises banks_time_rw / banks_access_rw_total
#    (gpgpu-sim dram.cc constructor), so these print uninitialised memory.
#    They are diagnostics only and do not feed back into timing.
VOLATILE = re.compile(
    r"gpgpu_simulation_time|gpgpu_simulation_rate|gpgpu_silicon_slowdown|"
    r"gpu_total_sim_rate|Bank_Level_Parallism_Col|GrpLevelPara|"
    r"write_to_read_ratio_blp_rw_average|"
    r"Accel-Sim \[build|GPGPU-Sim: \*\*\* simulation thread|STACK3D_|stack3d|"
    r"Simulation time|^Processing kernel|^\s*$")


def sim_dir(variant):
    return os.path.join(BUILD, variant, "accel-sim-framework", "gpu-simulator")


def binary(variant):
    return os.path.join(sim_dir(variant), "bin", "release", "accel-sim.out")


def find_trace_set(name_regex):
    for root, dirs, files in os.walk(TRACES):
        if "kernelslist.g" in files and re.search(name_regex, root):
            return root
    return None


@pytest.fixture(scope="session")
def builds():
    missing = [v for v in ("stock", "patched") if not os.path.exists(binary(v))]
    if missing:
        pytest.skip(f"missing builds: {missing} (run stack3d/scripts/build.sh)")
    return {v: binary(v) for v in ("stock", "patched")}


@pytest.fixture(scope="session")
def llama_trace():
    d = find_trace_set(r"inference_llama_3\.1_8b\.sh/256_255_1")
    if not d:
        pytest.skip("llama_3.1_8b 256_255_1 traces not downloaded (see doc §9.1)")
    return d


@pytest.fixture(scope="session")
def variants(llama_trace):
    """Generated once per session: stream kernels and truncated decode kernels."""
    tool = os.path.join(REPO, "stack3d", "tools", "make_variant_traces.py")
    out = os.path.join(WORK, "variants")
    os.environ.setdefault("STACK3D_TMP", os.path.join(WORK, "tmp"))
    v = {
        # ~16.5 MiB streamed once; DRAM-bound on the H200 config
        "stream": (os.path.join(out, "stream"),
                   ["stream", llama_trace, "--ctas", "264", "--warps", "8", "--loads", "16"]),
        "stream_long": (os.path.join(out, "stream_long"),
                        ["stream", llama_trace, "--ctas", "528", "--warps", "8", "--loads", "32"]),
        "decode": (os.path.join(out, "decode"),
                   ["truncate", llama_trace, "--kernels", os.environ.get(
                       "STACK3D_DECODE_KERNELS", "nvjet|FlashAttn"),
                    "--max-kernels", "4", "--tbs", "64"]),
    }
    res = {}
    for k, (d, args) in v.items():
        if not os.path.exists(os.path.join(d, "kernelslist.g")):
            os.makedirs(d, exist_ok=True)
            subprocess.run([sys.executable, "-I", tool, *args, "--out", d], check=True)
        res[k] = d
    return res


def prepare_run(variant, trace_dir, opts, name, config="SM90_H200", files=None):
    """Create a run dir with the variant's stock configs plus extra options."""
    d = os.path.join(WORK, "runs", name)
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    gs_cfg = os.path.join(sim_dir(variant), "gpgpu-sim", "configs", "tested-cfgs", config)
    for f in os.listdir(gs_cfg):
        shutil.copy(os.path.join(gs_cfg, f), d)
    shutil.copy(os.path.join(sim_dir(variant), "configs", "tested-cfgs", config,
                             "trace.config"), d)
    with open(os.path.join(d, "extra.config"), "w") as f:
        f.write("\n".join(opts) + "\n")
    for fname, text in (files or {}).items():
        with open(os.path.join(d, fname), "w") as f:
            f.write(text)
    return d


def run_sim(variant, trace_dir, opts, name, config="SM90_H200", files=None,
            n_layers=4, layer_map="block", timeout=3600):
    d = prepare_run(variant, trace_dir, opts, name, config, files)
    log = os.path.join(d, "sim.log")
    cmd = [binary(variant), "-trace", os.path.join(trace_dir, "kernelslist.g"),
           "-config", "gpgpusim.config", "-config", "trace.config",
           "-config", "extra.config"]
    with open(log, "w") as f:
        p = subprocess.run(cmd, cwd=d, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    text = open(log, errors="replace").read()
    assert p.returncode == 0, f"{name}: simulator exited {p.returncode}\n{text[-3000:]}"
    r = collect_results.parse_log(log, n_layers, layer_map)
    assert r["finished"], f"{name}: no exit marker\n{text[-3000:]}"
    r["text"] = text
    r["dir"] = d
    return r


def stats_section(text):
    """Everything from the first kernel's stats on, minus volatile lines."""
    i = text.find("kernel_name =")
    body = text[i:] if i >= 0 else text
    return [l for l in body.splitlines() if not VOLATILE.search(l)]


def refresh_file(layers):
    """layers: list of (trefi_strong, trefi_relaxed, relaxed_frac) in DRAM cycles."""
    lines = ["# layer trefi_strong trefi_relaxed relaxed_frac"]
    for l, (s, r, f) in enumerate(layers):
        lines.append(f"{l} {s} {r} {f}")
    return "\n".join(lines) + "\n"
