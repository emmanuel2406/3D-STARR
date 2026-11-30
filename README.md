# 3D-STARR: 3D-Selective Temperature Aware Refresh Rate for LLM inference memory

## Vendored sources

These directories are copies of upstream repositories, with their git history removed.

| Directory | Upstream | Commit (branch) |
|---|---|---|
| `MFIT/` | https://github.com/AlishKanani/MFIT | `4444336d95fe7e9a3bf440c96937831126c6a37f` (main) |
| `accel-sim-framework/` | https://github.com/accel-sim/accel-sim-framework | `7ba54ded60c4ba0083410c37d22d719166acd6dc` (dev) |

## Accel-Sim patch

We extended Accel-Sim so its memory behaves like a 3D DRAM stack whose layers (or HBM stacks)
refresh at different rates, and so LLM tensors can be placed on chosen layers. The full design,
tests and results are in [Accel-sim-patch.md](Accel-sim-patch.md); the code is under `stack3d/`.

What we changed, and why:

- **Per-layer DRAM refresh (GPGPU-Sim).** Stock GPGPU-Sim does not model refresh at all. We
  added refresh that blocks banks for tRFC every tREFI, with each channel group (one DRAM layer
  or HBM stack) on its own interval, plus separate rates for strong rows and relaxed (KV) rows.
  This lets the bandwidth lost to refresh emerge from the simulation instead of being assumed.
- **Tensor placement (Accel-Sim trace front end).** CUDA hides which physical memory a tensor
  lives in. We added a small simulated page table that moves each tensor's addresses onto the
  layers its placement asks for. It works by choosing physical addresses that the unmodified
  address decoder already maps to those layers. That keeps the L2 cache and DRAM consistent;
  forcing the channel inside the decoder would cause false L2 cache hits.
- **Minimal upstream changes.** New logic is in new files. The upstream code only gets a few
  one-line hooks (about 20 lines in GPGPU-Sim, kept as a patch applied to a pinned commit, and
  about 50 in Accel-Sim). With both features off, the simulator is cycle-for-cycle identical to
  stock, which the tests check.
- **Simple simulator, smart scripts.** The simulator only reads refresh intervals in DRAM cycles
  and per-tensor layer shares. Temperature to tREFI (Eq 1), the relaxed-row fraction and the unit
  conversion live in Python (`stack3d/tools/`), so changing the model never needs a rebuild.
- **Energy and temperature outside Accel-Sim.** Accel-Sim's power model is not calibrated for
  recent GPUs, has no refresh energy and has no thermal model. So refresh and DRAM energy are
  computed from the simulator's counters, and temperature is meant to come from MFIT.
- **Faster runs.** Accel-Sim runs on one core. `run_trace.py --layer-simulation` simulates one
  layer of each type and scales the results. `--parallel-kernels` runs each kernel as its own
  process, and is only allowed after a validation run shows the error is within 1%.
- **H100/H200 configs need two overrides** (`-gpgpu_simple_dram_model 0
  -gpgpu_n_chiplet_partition 1`). Their default fixed-latency DRAM model would ignore refresh, and
  their chiplet setting makes an address's channel depend on which SM reads it, so placement
  would be undefined.
