# 3D-STARR: 3D-Selective Temperature Aware Refresh Rate for LLM inference memory

A project by Emmanuel Rassou, Tarun Sasirekha, and Heorhii Ambartsumov.

3D-STARR studies DRAM refresh in **3D DRAM-on-logic stacks** that serve LLM inference. In such a
stack the DRAM die right above the logic die runs much hotter than the dies further up, and hot
DRAM must refresh more often. Today's controllers set **one refresh rate for the whole stack**,
dictated by its hottest spot, so every die pays the hottest die's bandwidth and energy cost.

We ask how much is gained by refreshing **each die at the rate its own temperature needs**, and by
**placing LLM data** (weights, local and global KV cache) on dies according to how it is accessed.
The project couples a thermal model of the stack, a power model of the workload, a refresh
controller and a **patched cycle-level GPU simulator** (Accel-Sim) in which every DRAM die
refreshes at its own rate and every tensor can be placed on chosen dies.

## Result: per-die refresh on a hot 4-high stack

<p align="center">
  <img src="docs/figures/step9_pareto.png" alt="Pareto frontier of tokens/s slowdown against DRAM energy per token for each KV placement and refresh controller" width="900">
</p>

One simulated decode step of **Gemma 3 270M** (batch 1, context 2,048; A100 configuration) on
stack design `N04_kz1p5_h2500` (4 DRAM dies, poor bond layer, weak heatsink), for 5 KV placements
× 5 refresh controllers. Both axes are relative to the same run with refresh off (dashed line).

- **One rate for the whole stack is expensive.** Refreshing every die at the rate the hottest one
  needs (4× the base rate here) costs **4.7–6.9 %** in tokens/s and **+58–62 %** DRAM energy per token.
- **Per-die rates recover most of it:** **1.8–2.5 %** slowdown and **+20–26 %** energy, i.e. 2.1–3.4×
  less slowdown and about 3× less refresh energy overhead than the stack-wide rate.
- **Placement matters on top of that.** Putting global KV on the hot die and spreading local KV at
  random gives the fastest per-die point (1.83 %); relaxing refresh on KV rows helps a little more.
- The 1× and 2× points fix every die at a multiple of the base rate. They are reference points
  only: they were not chosen by the controller and may refresh the hot die too rarely to be safe.

Data: [`stack3d/experiments/step9_pareto/`](stack3d/experiments/step9_pareto/). Regenerate the
figure with `python3 stack3d/experiments/step9_pareto/plot_pareto.py`.

## How it works

The workflow ([`docs/per_layer_refresh_workflow_v2.pdf`](docs/per_layer_refresh_workflow_v2.pdf))
connects the steps through files, so each step can be rerun on its own:

| Step | What it does | Code | Guide |
|---|---|---|---|
| 1–2 | Define stack designs (dies, bond conductivity, heatsink) and run MFIT on each: 392 designs | `stack3d/thermal/sweep.py` | [thermal](docs/thermal.md) |
| 3 | Fast thermal model from the MFIT networks: steady state and reduced-order transients | `stack3d/thermal/thermal_model.py` | [thermal](docs/thermal.md) |
| 4 | Serve a multi-turn workload in vLLM (`traffic.csv`, KV idle times) and trace one decode step with NVBit (`*.tracez`, `ranges.csv`) | `stack3d/workload/` | [workload](docs/workload.md) |
| 5 | Power per heat source (logic blocks, each DRAM die), calibrated against measured GPU energy | `stack3d/power/power_model.py` | [power](docs/power.md) |
| 6 | Refresh controller: temperatures and refresh rates consistent with each other, per placement × controller; refresh energy, bandwidth lost, bit-error rates | `stack3d/controller/controller.py` | [controller](docs/controller.md) |
| 7 | Quality grid: Gemma 2 2B with bit flips injected into its KV cache at the predicted error rates | `stack3d/quality/` | [quality](docs/quality.md) |
| 8 | Patched Accel-Sim: per-die refresh and tensor placement | `stack3d/gpgpu-sim/`, `accel-sim-framework/` | [simulator](docs/simulator.md), [design](docs/accel-sim-patch.md) |
| 9 | Simulate the traced decode step for every placement × controller | `stack3d/tools/run_trace.py`, `stack3d/scripts/step9_modal.py` | [simulator](docs/simulator.md), [Modal](docs/modal.md) |
| 10 | Join speed, energy and quality into a verdict per configuration | `quality_grid.lookup` + step 9 results | — |

### Equation 1: refresh interval per die

Hotter DRAM cells leak charge faster, so a die's refresh interval halves for every 10 °C above 85 °C:

$$
t_{\mathrm{REFI}}(T) = \frac{3.9\ \mu\mathrm{s}}{2^{k}}, \qquad
k = \max\left(0, \left\lceil \frac{T - 85\,^{\circ}\mathrm{C}}{10\,^{\circ}\mathrm{C}} \right\rceil\right)
$$

| Die temperature T | k | tREFI |
|---|---|---|
| ≤ 85 °C | 0 | 3.9 µs |
| 91 °C | 1 | 1.95 µs |
| 97 °C | 2 | 0.975 µs |

Strong rows follow this rule. Relaxed rows (KV cache) can be capped at the base rate. The thermal
model gives each die's temperature; the patched simulator refreshes each die at the resulting tREFI.

### The simulator patch in brief

- **Per-die refresh (GPGPU-Sim).** Stock GPGPU-Sim does not model refresh. Banks are now blocked for
  tRFC every tREFI, each channel group (one die or HBM stack) on its own interval, with separate
  rates for strong and relaxed rows. Lost bandwidth emerges from the simulation.
- **Tensor placement (Accel-Sim front end).** A simulated page table moves each tensor's addresses
  onto the dies its placement asks for, choosing physical addresses that the *unmodified* address
  decoder already maps there, so L2 and DRAM stay consistent.
- **Small and checkable.** New logic lives in new files; upstream gets about 20 hook lines in
  GPGPU-Sim (a patch applied to a pinned commit) and about 50 in Accel-Sim. With both features off
  the simulator is cycle-for-cycle identical to stock, which the tests verify.

Details and validation: [docs/accel-sim-patch.md](docs/accel-sim-patch.md).

## Getting started

### Requirements

- Linux, GCC ≥ 9, CMake ≥ 3.17, a CUDA toolkit (headers only: simulation needs no GPU), `bison`,
  `flex`, `zlib`, `zstd`, Python ≥ 3.9.
- Python packages: `pip install -r requirements.txt`.
- Optional: SuperLU 7 to rerun MFIT (step 2, see `MFIT/INSTALL_SuperLU.md`); a CUDA GPU with vLLM
  for steps 4 and 7; a [Modal](https://modal.com) account to run everything in the cloud.

### Install and test

```bash
git clone https://github.com/emmanuel2406/3D-STARR.git
cd 3D-STARR
pip install -r requirements.txt
stack3d/scripts/run_tests.sh 0          # unit tests: C++ core + Python tools, about a minute
```

Builds, traces and run outputs live **next to** the repository, in `../3D-STARR-build/` and
`../3D-STARR-traces/` (override with `STACK3D_BUILD`), so nothing large is committed.

### Build and run the simulator

```bash
stack3d/scripts/build.sh patched        # Accel-Sim + GPGPU-Sim with the 3D-STARR patch (~10 min)
stack3d/scripts/build.sh stock          # optional: unmodified copy, for the identity tests

# a pre-collected trace to try it on (1.1 GB)
python3 accel-sim-framework/get-accel-sim-traces.py \
    -a H200/inference_llama_3.1_8b.sh/256_255_1 -d ../3D-STARR-traces

# 4 dies, each refreshed at 3.9 us (12113 DRAM cycles), simulating one layer and scaling
T=$(dirname "$(find ../3D-STARR-traces -name kernelslist.g | head -1)")
printf "0 12113 12113 0\n1 12113 12113 0\n2 12113 12113 0\n3 12113 12113 0\n" > refresh.cfg
python3 stack3d/tools/run_trace.py run --trace-dir "$T" --name demo --config SM90_H200 \
    --opt "-gpgpu_simple_dram_model 0" --opt "-gpgpu_n_chiplet_partition 1" \
    --opt "-stack3d_n_layers 4" --opt "-stack3d_refresh_mode 1" \
    --opt "-stack3d_refresh_file refresh.cfg" --opt "-stack3d_tRFC 870" \
    --file refresh.cfg=refresh.cfg --layer-simulation
python3 stack3d/tools/collect_results.py ../3D-STARR-build/runs/demo/aggregate.log --n-layers 4
```

The full guide, from step 4/6 inputs to results, is in [docs/simulator.md](docs/simulator.md).
Accel-Sim runs on one core per process at about 200 simulated cycles per second, so real runs go
through a batch scheduler (`stack3d/scripts/*.sbatch`) or Modal ([docs/modal.md](docs/modal.md)).

## Repository layout

```
3D-STARR/
├── stack3d/                     3D-STARR code
│   ├── gpgpu-sim/               refresh model: new sources + hooks.patch for GPGPU-Sim (pinned commit)
│   ├── accel-sim/hooks.patch    reference copy of the Accel-Sim hooks (applied in accel-sim-framework/)
│   ├── tools/                   simulator inputs (stack3d_prep), runs (run_trace), results, trace variants
│   ├── thermal/                 steps 2-3: MFIT sweep and fast thermal model
│   ├── workload/                step 4: vLLM serving runs and decode-step tracing
│   ├── power/                   step 5: power model and A100 calibration
│   ├── controller/              step 6: refresh controller
│   ├── quality/                 step 7: KV bit-flip quality grid
│   ├── experiments/             experiment drivers and saved results (incl. the figure above)
│   ├── modal_app/               everything on Modal
│   ├── scripts/                 build, tests, batch jobs, step 9 orchestration
│   └── tests/                   C++ unit tests, Python tests, simulator tests, small thermal networks
├── accel-sim-framework/         Accel-Sim (vendored) with the placement front end
├── MFIT/                        MFIT thermal simulator (vendored)
├── docs/                        guides per step, simulator design, workflow, figures
├── requirements.txt
└── LICENSE                      BSD 2-Clause (3D-STARR code)
```

## Documentation

| Guide | Contents |
|---|---|
| [docs/simulator.md](docs/simulator.md) | Build, prepare inputs, run and collect results with the patched simulator |
| [docs/accel-sim-patch.md](docs/accel-sim-patch.md) | Simulator design, code changes, tests and validation results |
| [docs/thermal.md](docs/thermal.md) | Steps 2–3: stack designs, MFIT sweep, thermal model |
| [docs/workload.md](docs/workload.md) | Step 4: serving runs and decode-step traces |
| [docs/power.md](docs/power.md) | Step 5: power model and calibration |
| [docs/controller.md](docs/controller.md) | Step 6: refresh controller, placements, running steps 3 → 6 |
| [docs/quality.md](docs/quality.md) | Step 7: quality grid and results |
| [docs/modal.md](docs/modal.md) | Running every step on Modal |
| [docs/per_layer_refresh_workflow_v2.pdf](docs/per_layer_refresh_workflow_v2.pdf) | The workflow and its equations |

## Tests

```bash
stack3d/scripts/run_tests.sh 0     # C++ core + Python tools (about a minute)
stack3d/scripts/run_tests.sh 1     # simulator tests against stock Accel-Sim (~2 h; needs both builds and a trace)
```

## License

3D-STARR's own code is released under the [BSD 2-Clause License](LICENSE).

## Third-party code

These directories are copies of upstream projects, with their git history removed. They keep their
own licenses.

| Directory | Upstream | Commit (branch) | License |
|---|---|---|---|
| `accel-sim-framework/` | [accel-sim/accel-sim-framework](https://github.com/accel-sim/accel-sim-framework) | `7ba54de` (dev) | BSD 2-Clause |
| `MFIT/` | [AlishKanani/MFIT](https://github.com/AlishKanani/MFIT) | `4444336` (main) | GPL-3.0 |
| GPGPU-Sim (cloned by `build.sh`) | [accel-sim/gpgpu-sim_distribution](https://github.com/accel-sim/gpgpu-sim_distribution) | `4195dd4` (dev) | BSD |

```bash
git pull
# step 2 once (or after changing the stack): sbatch stack3d/scripts/thermal_sweep.sbatch
# steps 5 + 3 + 6 on any serving run, all designs:
SIMCFG=<gpgpusim.config of step 9> LOOP=N04_kz10_h10000,N12_kz3_h10000 \
    stack3d/scripts/thermal_controller.sh RUN/        # -> ../3D-STARR-build/controller/<run>/
# step 9: copy the lines from steady/stack3d/<design>/<phase>/commands.txt
stack3d/scripts/run_tests.sh 0                        # before pushing
```

Tests for these steps (numpy and scipy; `run_tests.sh` installs them):
`test_thermal.py` (step 2 files against MFIT, reduced model against the exact network),
`test_controller.py` (Eq 1–6, placements, solver, loop, and a comparison with a naive
re-implementation) and `test_step6_integration.py` (controller against `power_model.py` and
`stack3d_prep.py` on a synthetic run). `python3 stack3d/tests/mutation_controller.py` plants 57
bugs in the controller one at a time and checks that a test catches every one.

## Quality grid (workflow step 7)

`stack3d/quality/` measures how much Gemma 2 2B's output changes when bits of its stored KV cache
flip at the rates step 6 predicts (Eq 6). It needs nothing from steps 8 and 9: the rates come from
step 6 (temperatures from step 3, refresh intervals from the controller, read gaps from the step 4a
serving run), and step 10 joins the two.

**Flip model.** Hugging Face transformers, bf16, eager attention (Gemma 2 has no SDPA path). The
context is prefilled; then every stored bit of K and V flips independently with probability
`p_local` on the 13 sliding-window layers and `p_global` on the 13 full-attention layers (the same
split as `local_kv` / `global_kv` in `ranges.csv`); then the rest of the text is fed through the
flipped cache. KV written after the flip is never flipped (rows that are read get rewritten).
The number of flips is the Poisson(bits × p) inverse CDF at a seeded uniform, and the positions
come from a seeded stream; neither depends on p, so a larger rate flips a superset of the bits a
smaller one does. A flip that makes
a NaN or inf is kept.

| Metric | Data | Per item |
|---|---|---|
| `nll` | WikiText-103 test, 40 windows: 6,144 tokens prefilled (local layers keep the last 4,095), 512 scored | mean NLL per token (nats); `quality_grid.csv` also gives perplexity |
| `mmlu`, `mmlu_nll` | MMLU test, 500 questions (fixed seed), 5-shot from dev; examples + question prefilled, then `Answer:` fed through the flipped cache | right letter most likely (0/1); −log P(right letter) |

**Grid.** `quality_grid.py grid` reads step 6's `error_rates.csv` and `refresh_energy.csv`, keeps
the configurations whose refresh keeps up (the rest are not physical), takes the ×1 to ×10
pessimism rates, and puts 0 plus 6 log-spaced rates on each class axis, from the larger of the
lowest rate and about one expected flip per item (below that, an item sees no flip at all) up to
the highest rate. On both FASRC calibration runs:

| Class | Grid |
|---|---|
| local KV | 0, 5.73e-10, 1.37e-8, 3.25e-7, 7.75e-6, 1.85e-4, 4.40e-3 |
| global KV | 0, 3.82e-10, 1.75e-8, 8.02e-7, 3.68e-5, 1.68e-3, 7.72e-2 |

That range sits almost entirely where outputs are NaN (grid1, below). grid3 therefore uses
`--rates 1e-11,2.5e-11,6.3e-11,1.6e-10,4e-10,1e-9` on both axes, chosen from grid1's measured
share of flips that make an inf or NaN (about 1%) so that every cell is expected to have at
most about 2 NaN items. Above 1e-9, grid1 is the record: `lookup` raises there, and step 10
should count such a configuration as a fail.

**Pass rule.** For every cell, the per-item change against the no-flip run (averaged over 3
flip seeds) gets a paired bootstrap 95% CI; `within_noise` = 1 if it contains 0 and no item
produced NaN. Step 10 maps a configuration's `(p_local, p_global)` to a cell with
`quality_grid.lookup`, which rounds each rate up to the next grid point.

```bash
modal run stack3d/modal_app/starr.py::quality_fetch                       # once: datasets -> starr-hf:/quality
python3 stack3d/quality/quality_grid.py grid --step6 STEADY_CHAT/ STEADY_PREFILL/ --out q/
modal volume put starr-runs q/grid.csv /quality/NAME/grid.csv
modal run stack3d/modal_app/starr.py::gpu --cmd "\$PYTHON stack3d/quality/quality_grid.py check --data /data/hf/quality"
# shards I = 0 ... 3, each its own container; a rerun skips finished cells
modal run --detach stack3d/modal_app/starr.py::quality --name NAME --args "--task_id I --num_tasks 4"
modal run stack3d/modal_app/starr.py::cpu --cmd "python stack3d/quality/quality_grid.py summarize --out /data/runs/quality/NAME"
```

| Output | What it holds |
|---|---|
| `grid.csv`, `grid_meta.json` | the rates and the step 6 files they came from |
| `raw/cells_<task>.csv`, `raw/*.npy` | one row per cell × seed × metric (flipped bits, non-finite KV values, NaN items, seconds), per-item values |
| `quality_grid.csv` | **to step 10**: per cell and metric, baseline, mean, delta, CI, `within_noise`, seed spread, perplexity |
| `meta.json` | model revision, library versions, GPU, dataset SHA-256s, eval sizes |

`check` verifies, on the GPU: the cached path gives the same NLL as one forward pass, the no-flip
score repeats exactly, the bits that differ after flipping equal the reported count (sparse and
dense rates), and a larger rate flips a superset. `test_quality.py` covers the flip math, the grid,
the bootstrap and the lookup without a GPU.

**Results, grid3 (`starr-runs:/quality/grid3`, 2026-12-09).** All 49 cells × 3 seeds on 4 A100
containers. Without flips: NLL 2.2564 (perplexity 9.55) on the 40 windows, MMLU 57.0%. Each cell
shows the change against no flips, or `NaN k` when k items gave NaN; `*` = outside noise.

| NLL: p_local \ p_global | 0 | 1e-11 | 2.5e-11 | 6.3e-11 | 1.6e-10 | 4e-10 | 1e-9 |
|---|---|---|---|---|---|---|---|
| 0, 1e-11 | 0 | 0 | 0 | +0.0002 | +0.0018 | +0.0059 * | +0.0165 * |
| 2.5e-11 | 0.0000 * | 0.0000 * | 0 | +0.0003 | +0.0018 | +0.0060 * | +0.0165 * |
| 6.3e-11 | 0 | 0 | 0 | +0.0003 | +0.0018 | +0.0060 * | +0.0165 * |
| 1.6e-10 | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * | NaN 1/40 * |
| 4e-10, 1e-9 | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * | NaN 2/40 * |

| MMLU: p_local \ p_global | 0 … 1.6e-10 | 4e-10 | 1e-9 |
|---|---|---|---|
| 0 … 1.6e-10 | 0 (accuracy unchanged) | NaN 1/500 * | NaN 3/500 * |
| 4e-10 | NaN 1/500 * | NaN 2/500 * | NaN 4/500 * |
| 1e-9 | NaN 6/500 * | NaN 7/500 * | NaN 9/500 * |

- **Passes on both metrics: p_local ≤ 6.3e-11 and p_global ≤ 1.6e-10.** The exceptions are
  (2.5e-11, 0) and (2.5e-11, 1e-11): NLL moves by less than 1e-4 nats, consistently enough
  that the CI excludes 0. The pass rule flags any consistent change; a tolerance would be
  step 10's call.
- **Of the step 6 configurations that keep up and have a non-zero KV rate, about 60% fall in
  the passing region** (2,488 of 4,007 on the chat run, 2,358 of 4,230 on prefill). The rest
  fail: either inside the grid but outside noise or NaN, or above 1e-9. `N12_kz3_h10000`
  config C (1.1e-9 local, 4.0e-8 global) is above the grid.
- Finite flips cost little: up to p_global = 1e-9 (about 100 flips over the 40 windows), NLL
  rises by 0.0165 and nothing goes NaN. Failure comes from the rare flip that makes an inf or
  NaN (0.69% of the 16,184 flips here). At these rates that is a handful of events, so the NaN
  onset (p_local 1.6e-10 on NLL, p_global 4e-10 on MMLU) does not show that one class is more
  fragile than the other.
- Flips and NaN items never decrease as either rate grows, for every seed (the flip count is
  nested). grid2, run with the earlier count, did not have that property.

**Results, grid1 (`starr-runs:/quality/grid1`), the full step 6 range.** 3.2 A100-hours.

| p_local \ p_global | 0 | 3.8e-10 | 1.8e-8 | 8.0e-7 | ≥ 3.7e-5 |
|---|---|---|---|---|---|
| **NLL** 0 | 0 | NaN 1/40 * | NaN 34/40 * | NaN 40/40 * | NaN 40/40 * |
| 5.7e-10 | +0.0050 * | NaN 1/40 * | NaN 34/40 * | NaN 40/40 * | NaN 40/40 * |
| 1.4e-8 | NaN 13/40 * | NaN 13/40 * | NaN 35/40 * | NaN 40/40 * | NaN 40/40 * |
| ≥ 3.3e-7 | NaN 40/40 * | NaN 40/40 * | NaN 40/40 * | NaN 40/40 * | NaN 40/40 * |
| **MMLU** 0 | 0 | −0.0007 | NaN 79/500 * | NaN 495/500 * | NaN 500/500 * |
| 5.7e-10 | NaN 3/500 * | NaN 3/500 * | NaN 80/500 * | NaN 495/500 * | NaN 500/500 * |
| 1.4e-8 | NaN 59/500 * | NaN 59/500 * | NaN 125/500 * | NaN 495/500 * | NaN 500/500 * |
| 3.3e-7 | NaN 443/500 * | NaN 443/500 * | NaN 448/500 * | NaN 498/500 * | NaN 500/500 * |
| ≥ 7.8e-6 | NaN 500/500 * | NaN 500/500 * | NaN 500/500 * | NaN 500/500 * | NaN 500/500 * |

- **bf16 KV does not degrade gracefully; it fails.** 1.1% of flips (112,157 of 10.1 million in
  the cells below 1e6 flips) make a K or V value inf or NaN, and one such value turns every
  later token of that item into NaN through the attention softmax. The items that go NaN are
  the items that received at least one non-finite value. Flips that stay finite are mostly
  harmless: (0, 3.8e-10) moves MMLU accuracy by −0.0007, within noise, although −log P(answer)
  moves by +0.0009, which is outside it.
- **No grid1 point above zero passes on NLL.** Every non-zero cell is outside noise, from
  5.7e-10 (about 1 flip per window) upward; grid3 resolves the region below. Example:
  `N12_kz3_h10000` config C (1.1e-9 local, 4.0e-8 global) rounds up to (1.4e-8, 8.0e-7):
  every item NaN. Configurations with rate 0 pass: on both calibration runs about 89% of the
  KV rates of configurations that keep up are 0 (for example every configuration of
  `N04_kz10_h10000`), at every stack height.
- The chance that an item fails is about 1 − exp(−0.011 · bits · p): for a 6,144-token
  context (4.3e9 KV bits) that is 50% at p ≈ 1.5e-8. Below the grid, step 10 can use that
  expression instead of the lookup.

### Step 7 from the step 6 rates (cases)

Instead of a grid, `cases` tests each configuration at exactly the rates step 6 gives it
(`error_rates.csv`, feasible rows only, ×1 and ×10 pessimism), and `run --ecc 64` models a
single-error-correcting code over 64-bit words: a word with one flipped bit is corrected on
read, only words with two or more flips reach the model. Without `--ecc` the raw model runs
as before.

```bash
python3 stack3d/quality/quality_grid.py cases --step6 STEADY_CHAT/ \
    --designs '^(N04_kz1p5_h5000|N08_kz3_h10000)$' --phases decode --configs C,D,E,F,G --out q/
modal run --detach stack3d/modal_app/starr.py::quality --name NAME --args "--ecc 64"   # or without
```

`quality_grid.csv` then carries a `cases` column naming the configuration(s) of each cell.

**Pilot result (2026-12-10, 10 items, 1 seed; files in `stack3d/quality/results/cases_2026-12-10/`):**
C–G on `N04_kz1p5_h5000` (111 °C, KV rates 4e-11 to 1.3e-9) and `N08_kz3_h10000` (100 °C,
2e-12 to 5e-11), chat run, decode.

- **Raw (no ECC):** 14 of 63 cells outside noise, every one of them because an item produced
  NaN; every cell with no NaN item passes, with NLL changes under 0.03 nats. The cooler stack
  passes everything at ×1 and ×10; the hot stack fails most ×10 cases and some ×1 cases
  (1 to 5 NaN items of 10). The mechanism is one bit: a flip of bit 14 (the top exponent bit of
  bf16) turns a value into ~10³⁸, the next attention matmul overflows, and the sequence's
  output is NaN. That needs a value in [1, 2), so about 1 flip in 90 does it (grid1 measured 1.1%);
  one evaluation item holds 5.2×10⁹ KV bits, so at 1e-9 per bit a few percent of 6,144-token contexts are hit. This is why the earlier grid
  (lowest rate 5.7e-10) failed from its first non-zero cell.
- **With 64-bit ECC:** 0 of 63 cells outside noise; every output is bit-identical to the
  no-flip baseline (no double flip occurred in any word: expected ~10⁻⁷ per item at these rates).

So relaxed KV refresh is lossless with the ECC that HBM stacks ship with, and without ECC it
needs a KV error rate below about 1e-10 (the 100 °C stack) to be safe. The full-size run
(40 windows, 500 questions, 3 seeds) is still to do; the pilot's ×1 passes on the hot stack are
partly luck at 10 items.

What it does not model:
- Flips land once, evenly over the stored KV. Eq 6 is an average per bit read, and the bits really
  at risk are those of KV that sat idle between turns.
- The model is the instruction-tuned `gemma-2-2b-it`, scored without the chat template, so only
  relative changes are meaningful.
- KV is bf16 only (no INT8 / INT4).
- The grid should be rebuilt once step 6 is rerun with `--gpgpusim-config`: the channel count
  changes power and temperatures slightly.
