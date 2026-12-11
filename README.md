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
