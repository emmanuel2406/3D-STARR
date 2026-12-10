# 3D-STARR: 3D-Selective Temperature Aware Refresh Rate for LLM inference memory

## Vendored sources

These directories are copies of upstream repositories, with their git history removed.

| Directory | Upstream | Commit (branch) |
|---|---|---|
| `MFIT/` | https://github.com/AlishKanani/MFIT | `4444336d95fe7e9a3bf440c96937831126c6a37f` (main) |
| `accel-sim-framework/` | https://github.com/accel-sim/accel-sim-framework | `7ba54ded60c4ba0083410c37d22d719166acd6dc` (dev) |

## Equation 1: refresh interval per layer

Hotter DRAM cells leak charge faster, so a layer's refresh interval halves for every 10 °C
above 85 °C:

$$
t_{\mathrm{REFI}}(T) = \frac{3.9\ \mu\mathrm{s}}{2^{k}}, \qquad
k = \max\left(0, \left\lceil \frac{T - 85\,^{\circ}\mathrm{C}}{10\,^{\circ}\mathrm{C}} \right\rceil\right)
$$

| Layer temperature T | k | tREFI |
|---|---|---|
| ≤ 85 °C (e.g. 80 °C) | 0 | 3.9 µs |
| 91 °C | 1 | 1.95 µs |
| 97 °C | 2 | 0.975 µs |

Strong rows follow this rule. Relaxed rows (KV cache) never refresh more often than a cap:
they stay at 3.9 µs even when hot. The temperature T of each layer comes from MFIT; the
resulting tREFI per layer is what the patched Accel-Sim simulates.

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

## Usage guide

All paths are relative to the repo root. Builds, traces and run outputs live **outside** the
repo, in `../3D-STARR-build/` and `../3D-STARR-traces/`, so nothing large is committed.

### 1. Environment (Harvard FASRC)

```bash
module load gcc/12.2.0-fasrc01 cmake/3.31.6-fasrc01 cuda/12.4.1-fasrc01
```

The simulator binaries need this GCC at run time too (GLIBCXX ≥ 3.4.29). Accel-Sim is
**CPU-only**; a full-layer run needs about 8–16 GB of RAM. Run heavy jobs through SLURM
(an interactive session's 16 GB is not enough for several runs at once).

### 2. Build the simulator

```bash
stack3d/scripts/build.sh patched          # Accel-Sim + GPGPU-Sim with the stack3d patch
stack3d/scripts/build.sh stock            # unmodified copy, only needed for identity tests
INCREMENTAL=1 stack3d/scripts/build.sh patched   # fast rebuild after editing code
```

`build.sh` clones GPGPU-Sim at the pinned commit, adds `stack3d/gpgpu-sim/src/*` and applies
`stack3d/gpgpu-sim/hooks.patch`. The binary ends up in
`../3D-STARR-build/patched/accel-sim-framework/gpu-simulator/bin/release/accel-sim.out`.

### 3. Get traces

Pre-collected Accel-Sim traces (H200 only in release v2.0.1):

```bash
python3 accel-sim-framework/get-accel-sim-traces.py -l                       # list sets
python3 accel-sim-framework/get-accel-sim-traces.py \
    -a H200/inference_llama_3.1_8b.sh/256_255_1 -d ../3D-STARR-traces
```

Note that `256_255_1` is a ~256-token **prefill**, not decode. For your own model (e.g. Gemma 2
2B decode), trace with Accel-Sim's NVBit tracer (`accel-sim-framework/util/tracer_nvbit/`) on an
A100, H100 or H200, and limit tracing to one step with `DYNAMIC_KERNEL_RANGE`. Dump each tensor's
address range (`ranges.csv`) **from the same process** you trace, because addresses change between
runs. Blackwell GPUs (`kempner_rtx`) cannot be simulated: Accel-Sim has no config for them.

### 4. Prepare inputs

From the workflow's step-4 and step-6 files:

```bash
python3 stack3d/tools/stack3d_prep.py \
    --gpgpusim-config path/to/gpgpusim.config \
    --ranges ranges.csv --placement placement.csv --placement-id B \
    --refresh refresh_per_layer.csv --controller per-layer-relaxed \
    --class-bytes weights=5.2e9,local_kv=1e9,global_kv=2e9 --layer-capacity 4e9 \
    --n-layers 4 --h100-overrides --out run_inputs/
```

This writes `stack3d_placement.map`, `stack3d_refresh.cfg` (Eq 1 intervals in DRAM cycles) and
`stack3d.config` (option lines). For a step 6 random placement add
`--placement-units placement_units.csv`: every tensor of that class then goes whole to the layer
of its piece (piece k = the class's k-th tensor name in model order) instead of being split by
the class shares. Without a real `ranges.csv`, a test-only one can be derived
from a trace:

```bash
python3 stack3d/tools/make_variant_traces.py ranges <trace_dir> --out ranges.csv
```

### 5. Run a simulation

```bash
python3 stack3d/tools/run_trace.py run --trace-dir <trace_dir> --name my_run \
    --config SM90_H200 \
    --opt "-gpgpu_simple_dram_model 0" --opt "-gpgpu_n_chiplet_partition 1" \
    --opt "-stack3d_n_layers 4" --opt "-stack3d_refresh_mode 1" \
    --opt "-stack3d_refresh_file stack3d_refresh.cfg" --opt "-stack3d_tRFC 870" \
    --opt "-stack3d_placement_file stack3d_placement.map" \
    --file stack3d_refresh.cfg=run_inputs/stack3d_refresh.cfg \
    --file stack3d_placement.map=run_inputs/stack3d_placement.map \
    --layer-simulation --layer-classes 2 -j 8
```

- `--layer-simulation` simulates one layer per layer type and scales; `--layer-classes 2` is for
  Gemma 2's alternating local/global layers. Drop both to simulate every layer.
  **For traces made by `trace_decode.sh`, use `--layer-simulation` without `--layer-classes`:**
  local and global layers launch different kernels there, so the tool finds a local + global
  pair as its repeating block (13 repeats) and `--layer-classes 2` stops with "13 layers are
  not divisible into 2 classes". Check with `run_trace.py plan --trace-dir <dir> --layer-simulation`.
- `--parallel-kernels` runs each kernel separately. It is refused until
  `run_trace.py validate` passes for that trace (it failed on prefill, so prefer sequential).
- Output: `../3D-STARR-build/runs/my_run/aggregate.log`, in the simulator's own stats format.

Main simulator options:

| Option | Meaning |
|---|---|
| `-stack3d_n_layers N` | number of refresh domains (DRAM layers or HBM stacks); 0 = off |
| `-stack3d_layer_map` | `block`, `interleave`, or one layer id per channel |
| `-stack3d_refresh_mode` | 0 off, 1 all-bank REF, 2 per-bank REF |
| `-stack3d_refresh_file` | per layer: `trefi_strong trefi_relaxed relaxed_frac` (DRAM cycles) |
| `-stack3d_tRFC`, `-stack3d_tRFCpb` | refresh cycle time in DRAM cycles |
| `-stack3d_placement_file` | tensor ranges → layer shares (`*` = leave in place) |

### 6. Collect results

```bash
python3 stack3d/tools/collect_results.py ../3D-STARR-build/runs/*/aggregate.log \
    --n-layers 4 --dram-mhz 3106 --csv results.csv
```

This gives cycles, DRAM bytes per layer, measured refresh busy fraction (ρ), refresh counts and
DRAM energy per layer, including refresh energy (Eq 5). The per-layer power column (`P_L*_W`) is
what to feed MFIT for temperatures.

### 7. Ready-made experiment and tests

```bash
python3 stack3d/experiments/hbm_stacks.py --list    # per-HBM-stack refresh scenarios
sbatch stack3d/scripts/packed_runs.sbatch           # kempner_rtx, 15 CPUs, 180G: tests + scenarios
stack3d/scripts/run_tests.sh 0                      # unit tests, seconds
stack3d/scripts/run_tests.sh 1                      # simulator tests, ~2 h (needs both builds + traces)
```

Saved results from the first run are in `stack3d/experiments/results/hbm_stacks_2026-11-30/`.

## Running on Modal

Steps 4 and 5 (workload, kernel traces, power model), steps 2, 3 and 6 (thermal sweep,
thermal model, refresh controller) and the patched simulator for step 9 also run on
[Modal](https://modal.com), with
all data on shared volumes so that each of us can work on a different step from the same files. Everything is in
`stack3d/modal_app/starr.py`; nothing has to be installed or built by hand.

```bash
pip install modal && modal token new          # once; pick the team workspace
modal run --detach stack3d/modal_app/starr.py::tests
```

`--detach` keeps the run going when your laptop sleeps; `modal app logs starr` shows its output.
In Git Bash on Windows, set `MSYS_NO_PATHCONV=1` first, or volume paths get rewritten.

| Volume | Mounted at | Holds |
|---|---|---|
| `starr-traces` | `/data/traces` | kernel traces, one directory per traced step |
| `starr-runs` | `/data/runs` | every other output: serving runs, calibration, power |
| `starr-hf` | `/data/hf` | Hugging Face cache with the Gemma weights |

What is there now:

| Path | Content |
|---|---|
| `starr-traces:/trace_b1_c512` | decode step, batch 1, context 512 (FASRC A100): `traces/`, `ranges.csv`, `step.json`, `check.json` |
| `starr-traces:/trace_b16_c4096` | decode step, batch 16, context 4096 (FASRC A100) |
| `starr-runs:/steps45/cal3` | calibration serving runs and the fit behind `stack3d/power/logic_params_a100.json` |
| `starr-runs:/steps45/dry2_*` | dry runs (ranges and byte counts, no tracer) |
| `starr-runs:/steps45/superseded` | earlier calibrations and dry runs, kept for the record |
| `starr-runs:/steps45/fasrc_logs` | job logs and SHA-256 lists of everything copied from FASRC |
| `starr-runs:/dry/b1_c512` | the batch 1 dry run repeated on Modal: same ranges and byte counts as on FASRC |
| `starr-traces:/trace_b1_c512_modal` | the batch 1 trace repeated on Modal (A100-SXM4-80GB) |
| `starr-runs:/cal_modal` | the calibration repeated on Modal (A100 80GB PCIe): runs, fit, power |
| `starr-traces:/trace_gemma3_270m_b1_c2048` | Gemma 3 270M decode step, batch 1, context 2048, made on Modal (A100) |
| `starr-runs:/dry/gemma3_270m_b1_c2048` | its dry run: ranges and byte counts (local KV read 4x, global 1x) |
| `starr-runs:/cal_gemma3_270m` | step 4a + 5 for Gemma 3 270M on Modal (A100-SXM4-80GB), same workloads as `cal_modal`: runs, fit, power. The fit is weak (R² 0.80, GPU at 73–104 W against 70 W idle): the model is launch-bound, so prefer the Gemma 2 fit |
| `starr-hf:/hub/models--google--gemma-3-270m-it` | Gemma 3 270M weights (`model_fetch`) |
| `starr-runs:/thermal/sweep` | step 2, all 392 designs, made on Modal: `net/` (the design files, 200 MB), `index.csv`, `layer_temps.csv`, `figs/` |
| `starr-runs:/thermal/validation` | step 3 checked against MFIT: `validation.json`, MFIT's transient runs, `figs/` |
| `starr-runs:/controller/cal3_chat`, `/controller/cal3_prefill` | steps 5 + 3 + 6 on the two FASRC calibration serving runs, all designs: `power_interleaved/`, `run_summary/`, `step3_tables/`, `steady/`, and the closed loop in `loop/N04_kz10_h10000` and `loop/N12_kz3_h10000` |
| `starr-runs:/thermal/modal_check` | step 2 for one design (`N04_kz10_h10000`), the first check on Modal |
| `starr-hf:/quality` | step 7 datasets: `wikitext103_test.txt`, `mmlu_test.jsonl`, `mmlu_dev.jsonl`, `sources.json` (SHA-256s) |
| `starr-runs:/quality/grid1` | step 7 on the error rates of `controller/cal3_chat` + `cal3_prefill`: `grid.csv`, `raw/`, `quality_grid.csv`, `meta.json` |
| `starr-runs:/quality/grid3` | step 7 below 1e-9, where outputs stay finite: the grid step 10 should use (same files) |
| `starr-runs:/quality/grid2` | grid3's rates with the earlier, non-nested flip count; superseded, kept for the record |

Browse with `modal volume ls starr-runs /steps45`, download with `modal volume get`.

| Function | Runs on | Does | Writes |
|---|---|---|---|
| `tests` | CPU | `run_tests.sh 0` | nothing |
| `calibrate --name N` | A100 | step 4a serving runs (chat, prefill) and the step 5 fit | `starr-runs:/N/` |
| `trace --name N --batch B --context C` | A100 | step 4b decode-step trace with NVBit, post-processing, `check_trace.py` | `starr-traces:/N/` |
| `trace ... --dry` | A100 | ranges and byte counts only | `starr-runs:/dry/N/` |
| `sweep [--name N] [--only REGEX]` | CPU (8 cores, 100 GB) | step 2 MFIT sweep; finished designs are skipped on a rerun | `starr-runs:/thermal/N/` (default `sweep`) |
| `sim --trace T --name N [--args "..."]` | CPU | step 9: `run_trace.py run` on `starr-traces:/T/traces` with the patched simulator; output is saved every two minutes; a restarted run keeps its finished segments and starts the others again from their first kernel | `starr-runs:/sim/N/` |
| `sim_np` (same options) | CPU, not preempted | `sim` on a container Modal does not preempt, billed at 3x. Modal preempts ordinary containers often (about one in ten per hour on 2026-12-09) and a segment can take hours | `starr-runs:/sim/N/` |
| `cpu --cmd "..."` | CPU | any command in the repo (`power_model.py`, `check_trace.py`, `thermal_controller.sh` ...) | whatever the command writes under `/data` |
| `gpu --cmd "..." [--tracer]` | A100 | any command with the vLLM Python (`$PYTHON`) | same |
| `quality_fetch` | CPU | step 7 datasets (WikiText-103 test, MMLU test/dev) | `starr-hf:/quality/` |
| `quality --name N [--args "..."]` | A100 | step 7 bit-flip quality grid (`quality_grid.py run`) | `starr-runs:/quality/N/` |

```bash
# step 5: power for a serving run that is already on the volume
modal run stack3d/modal_app/starr.py::cpu --cmd "python stack3d/power/power_model.py run \
  --run-dir /data/runs/steps45/cal3/chat --out /data/runs/power/chat_default \
  --params stack3d/power/logic_params_a100.json"

# step 2: one design (drop --only for all 392), then steps 5 + 3 + 6 on a serving run
modal run stack3d/modal_app/starr.py::sweep --only '^N04_kz10_h10000$'
modal run stack3d/modal_app/starr.py::cpu --cmd "NET=/data/runs/thermal/sweep/net   bash stack3d/scripts/thermal_controller.sh /data/runs/steps45/cal3/chat /data/runs/controller/cal3_chat"
```

Without `NET`, `thermal_controller.sh` falls back to the 13 small designs in
`stack3d/tests/data/nets`.

Both steps split across containers, each started with its own `modal run --detach`:

```bash
# step 2 in 8 shards (I = 0 ... 7), then one plain `sweep` call to rebuild index.csv from all of them
modal run --detach stack3d/modal_app/starr.py::sweep --args=" --task_id I --num_tasks 8"
# closed loop: one container per placement, each with its own --out (30 cases on a 12-high
# stack and a 234 s run take about 6.5 hours in one container); join the loop_summary.csv files after
modal run --detach stack3d/modal_app/starr.py::cpu --cmd "python -u stack3d/controller/controller.py loop   --net /data/runs/thermal/sweep/net/N12_kz3_h10000.npz --run-dir /data/runs/steps45/cal3/chat   --power-params stack3d/power/logic_params_a100.json --placement interleaved --out /data/runs/controller/NAME/interleaved"
```

Both steps were repeated on Modal to check them against FASRC (2026-12-08):

- **Trace, batch 1 / context 512.** Same 1,478 kernels; the weight and KV classes read,
  write and touch exactly the same number of bytes; untracked scratch memory differs by
  about 1%. The traced step took 16 minutes (20 on FASRC).
- **Calibration.** Modal gave an A100 80GB PCIe (300 W limit) where FASRC has the SXM4 card
  (400 W). The dynamic coefficients carry over: 1.93 pJ/FLOP and 0.226 nJ/byte against 2.10
  and 0.220, R² 0.976, mean error 2.9 W over 200 windows. Static power does not: 69 W
  against 106 W, and the peak while executing is 277 W against 345 W.
  `stack3d/power/logic_params_a100.json` is still the FASRC (SXM4) fit.

Steps 2, 3 and 6 were run on Modal the same day, on CPU containers only:

- **Step 2.** All 392 designs, no failures, in 8 shards of about 75 seconds each. The MFIT
  re-run test passes on Modal (99 Python tests, none skipped).
- **Step 3.** `validate_against_mfit.py`: steady state within 0.0003 K of MFIT's solver; the
  reduced model within 0.05 K of the exact network over 9 stacks.
- **Step 6, steady state.** `thermal_controller.sh` on both FASRC calibration runs
  (`starr-runs:/steps45/cal3/chat` and `/prefill`): 44,400 cases solved per run, all
  converged, in 13 and 9 minutes. 14,400 more per run are skipped because the data does not
  fit in the 1- and 2-die stacks (12.86 GB against 4 and 8 GB on the chat run).
- **Step 6, closed loop.** `N04_kz10_h10000` and `N12_kz3_h10000` on both runs, 30 cases each.
  On the chat run the 4-high stack peaks at 72.8 C and every configuration needs about the
  same refresh power (0.64 to 0.76 W). The 12-high stack falls from 22.3 W with stock refresh
  (A) to 10.1 W with per-die control (B) and 7.4 to 8.5 W with the KV-aware placements (C to
  G), but refresh cannot keep up for 98 to 159 of the 234 seconds in every configuration, so
  that design is not physical on this workload.

The simulator build was checked on Modal on 2026-12-09 with one kernel (7668 of
`trace_b1_c512`); no full step 9 run has been made there.

- **Same result as FASRC.** With refresh off the kernel takes 269,616 cycles, the FASRC
  number, in 12 minutes of one core, through `cpu` and through `sim`
  (`starr-traces:/check_k7668` is that one kernel, `starr-runs:/sim/check_k7668` its output).
- **Step 4 and step 6 files go straight in.** `stack3d_prep.py` took the trace's `ranges.csv`
  and the step 6 `placement.csv` and `refresh_per_layer.csv` of a hot design
  (`N04_kz1p5_h5000`, decode, configuration E); with its output the kernel takes 586,293
  cycles and every die refreshes at its own rate.

```bash
# step 9: simulator inputs for one design and configuration, then the simulation
S=/data/runs/controller/cal3_chat/steady/stack3d/N04_kz1p5_h5000/decode    # class bytes: its args.json
modal run stack3d/modal_app/starr.py::cpu --cmd "python stack3d/tools/stack3d_prep.py   --gpgpusim-config /build/patched/accel-sim-framework/gpu-simulator/gpgpu-sim/configs/tested-cfgs/SM80_A100/gpgpusim.config   --ranges /data/traces/trace_b1_c512/ranges.csv --placement $S/placement.csv --placement-id E   --refresh $S/refresh_per_layer.csv --controller E   --class-bytes weights=5228683776,local_kv=3815112704,global_kv=3815112704   --layer-capacity 4000000000 --n-layers 4 --unused-rows strong --tRFC-ns 280 --out /data/runs/sim_inputs/NAME"
modal run --detach stack3d/modal_app/starr.py::sim --trace trace_b1_c512 --name NAME --args "--config SM80_A100   --opt '-stack3d_n_layers 4' --opt '-stack3d_layer_map block' --opt '-stack3d_placement_file stack3d_placement.map'   --opt '-stack3d_refresh_mode 1' --opt '-stack3d_refresh_file stack3d_refresh.cfg' --opt '-stack3d_tRFC 423'   --file stack3d_refresh.cfg=/data/runs/sim_inputs/NAME/stack3d_refresh.cfg   --file stack3d_placement.map=/data/runs/sim_inputs/NAME/stack3d_placement.map --layer-simulation"
```

The `--opt` lines are the ones `stack3d_prep.py` writes to `stack3d.config`.

How it is put together:

- **Images.** The NVBit tracer and its post-processing tools are built inside the image
  (`nvidia/cuda:12.4.1-devel`). The CPU image adds what steps 2, 3 and 6 need (scipy, pyyaml,
  matplotlib, the vendored `MFIT/` and SuperLU 7.0.0 built as in `MFIT/INSTALL_SuperLU.md`,
  `SUPERLU_LIB=/usr/local/lib`) and the patched simulator, built by
  `stack3d/scripts/build.sh patched` into `/build` (`STACK3D_BUILD`); it rebuilds, in about
  two minutes, only when `accel-sim-framework/` or `stack3d/gpgpu-sim/` change. The GPU image adds the
  Python environment from `stack3d/modal_app/conda-linux-64.lock`: the exact conda packages
  (vLLM 0.32.0, PyTorch 2.13.0, CUDA 13.3) the FASRC traces were made with, so new traces
  stay comparable. The first build takes about 10 minutes; after that only changed layers
  rebuild (Python changes: seconds).
- **Sources.** The image is built from the tracked and new files of your working tree, with LF
  line endings, so uncommitted edits are included and a Windows checkout works.
- **Limits.** One function call can run for at most 24 hours.
- **GPU.** `A100-80GB` on Modal is an A100-SXM4-80GB (the FASRC card) or an A100 80GB PCIe,
  whichever is free. Kernel traces do not depend on that; measured power does (the cards have
  different power limits), so check the `nvidia-smi` line in the log of a calibration run.
- **Cost.** CPU is billed per core actually used, the A100 per second while a function runs.
  Stop anything you no longer need with `modal app stop`.

## Workload and traces (workflow step 4)

Code in `stack3d/workload/`, written against vLLM 0.33. It runs the real model in vLLM on a GPU;
prompts are random tokens of chosen lengths, because KV traffic depends on token counts, not on
what the tokens say.

### 4a. Serving run → `traffic.csv`, `kv_idle.csv`

```bash
# 1. A multi-turn workload (no GPU needed). Length defaults are placeholders: sweep them.
python3 stack3d/workload/sessions.py --rate 0.5 --duration 120 --think human-mild \
    --max-context 8192 --out workload.jsonl

# 2. Serve it (any CUDA GPU with vLLM installed).
python3 stack3d/workload/serve_trace.py --workload workload.jsonl --out run_dir/ \
    --model google/gemma-2-2b-it --dtype bfloat16
```

- Think-time presets: `human-mild` N(5 s, 2²), `human-rapid` N(1 s, 0.1²), `agent`
  (10 ms – 2 s, covers gaps below a 64 ms refresh cap), `none`, or a spec like `lognormal:3,1`.
- Requests run on a **simulated clock**: a step advances it by the step's measured GPU time, a
  follow-up turn arrives `think_s` after the previous answer, and idle gaps are skipped. Think
  times cost no real time.
- Follow-up turns resend the whole history, so they hit vLLM's prefix cache. That parked KV is
  what the idle times measure.

| File | One row per | Main columns |
|---|---|---|
| `traffic.csv` | engine step (or idle gap) | `t_start_s`, `dt_s`, `phase`, `prefill_tokens`, `decode_seqs`, `weights_read_bytes`, `{local,global}_kv_read_bytes`, `{local,global}_kv_write_bytes`, live / new / reread / evicted block counts, `attn_pairs`, `gpu_energy_j`, `wall_s`, `gpu_energy_total_j` (NVML) |
| `kv_idle.csv` | group of KV blocks unread for more than one step | `class`, `n_blocks`, `bytes`, `idle_s`, `ended_by` (`reread`, `evicted`, `end`) |
| `meta.json` | run | model, KV groups (class, layers, bytes per token), weight bytes, totals |

Only `reread` gaps can turn a bit flip into a wrong answer; `evicted` data was overwritten
before anyone read it.

KV read bytes are an estimate from token and block counts, not a measurement: a step reads
the KV of every live token, the ones it writes included. Global layers read it once and local
(sliding-window) layers once per query head sharing a KV head (`engine_tap.kv_reads`): twice
for Gemma 2 2B (8 query / 4 KV heads), four times for Gemma 3 270M (4 / 1). FlashAttention 2
folds a KV head's query heads into one pass at decode only when there is no sliding window.
That rule comes from the traced decode steps (the two Gemma 2 ones below and
`starr-traces:/trace_gemma3_270m_b1_c2048`) and matches them to the byte; prefill steps were not
traced and are assumed to follow it. Step 9 measures the
real traffic.

`gpu_energy_j` is the change of the GPU's NVML energy counter over one step. The counter
moves about every 65 ms on an A100, so for a 20 ms step it is usually 0 and sometimes a
whole jump: do not read it per step. `gpu_energy_total_j` is the counter's running total at
the end of each step and `wall_s` the wall-clock time; the power model calibrates on
differences of those over a second or more.

### 4b. Trace run → `kernelslist.g`, `*.tracez`, `ranges.csv`

```bash
# Check ranges.csv and the byte counts on any GPU, without the tracer:
python3 stack3d/workload/trace_decode.py --dry-run --batch 2 --context 512 --out dry/

# Real trace (A100 / H100 / H200; build the NVBit tracer once first):
stack3d/scripts/trace_decode.sh ../3D-STARR-traces/gemma2_b16_n4096 --batch 16 --context 4096

# Check the trace against ranges.csv and the predicted byte counts (needs traceDsm):
python3 stack3d/workload/check_trace.py ../3D-STARR-traces/gemma2_b16_n4096 --jobs 16
```

It warms up, then traces exactly one decode step of all layers and writes `ranges.csv` from
the same process, so the addresses match the trace. Local and global KV share one buffer in
vLLM, so KV ranges are classed per block by the group that owns the block at that step. The
script checks its address arithmetic against vLLM's tensors and aborts on a mismatch.

`check_trace.py` looks up every traced memory instruction in `ranges.csv` and prints, per
class, the bytes touched, read and written next to what `step.json` predicted.

**Measured on an A100 80 GB** (FASRC, driver 610.57, NVBit 1.8, vLLM 0.32.0, Gemma 2 2B
bf16), one decode step each, checked with `check_trace.py`:

| | batch 1, context 512 | batch 16, context 4096 |
|---|---|---|
| kernels in the step | 1,478 | 1,530 |
| memory instructions | 38.9 M | 37.7 M |
| time: traced step / whole job | 20 min / 31 min | 37 min / 52 min |
| `.tracez` size | 2.4 GB | 4.5 GB |
| weights read (predicted 5,228,683,776) | 5,228,688,384 | 5,228,757,504 |
| global KV read / `traffic.csv` estimate | 27,475,968 / 27,475,968 | 3,493,068,800 / 3,493,068,800 |
| local KV read / `traffic.csv` estimate | 54,951,936 / 54,951,936 | 6,986,137,600 / 6,986,137,600 |
| KV written per class / estimate | 53,248 / 53,248 | 851,968 / 851,968 |

Weights are read exactly once per step whatever the batch, and every listed weight byte and
every KV token written so far is touched (97.7% of the live KV blocks at batch 1: the last
block is partly filled). Each layer reads the KV of all live tokens, including the token
written in the same step; global layers read it once and local (sliding-window) layers
**twice**, in both traces. Local layers are not cut at the 4,096-token window: they read
every block vLLM still holds, and vLLM drops a block only once all of it is outside the
window. The `traffic.csv` estimate uses exactly this rule (`engine_tap.kv_step_bytes`), so
it equals the traced bytes at both points; the earlier estimate (earlier tokens only, once,
cut at the window) was 2x low for local KV. At batch 16 / context 4096 a step moves 10.5 GB
of KV against 5.2 GB of weights; at batch 1 / context 512 KV is 1.5% of the traffic.

For batches whose prompts do not fit one engine step, `trace_decode.py` raises the
scheduler's token budget (`--max-batched-tokens`, default batch x context) so all
sequences prefill together and reach a full decode step.

In the simulator, both traces have the same shape: 13 kernels of prologue, one local +
global layer pair repeated 13 times (111 kernels at batch 1, 115 at batch 16), and 22
kernels of epilogue (final norm and output layer). `run_trace.py --layer-simulation`
finds this by itself and simulates 146 or 150 kernels instead of all of them. The traces
were made on an A100 (`-binary version = 80`), which the simulator accepts.

#### On a Slurm cluster (FASRC)

`stack3d/scripts/trace_job.sbatch` runs either form as a job. It expects one directory
(`STARR_ROOT`) holding `env/` (Python with vLLM), `hf/` (`HF_HOME` with the model) and
`3D-STARR/` (this repo with the tracer built):

```bash
export STARR_ROOT=/n/holylabs/<lab>/Users/<you>/3d-starr
# once, on a login node (the node has no GPU, so force the CUDA builds):
CONDA_OVERRIDE_CUDA=13.3 mamba create -y -p $STARR_ROOT/env -c conda-forge --override-channels \
  python=3.12 "vllm=0.32.0=cuda130*" "pytorch=*=cuda*" "cuda-version=13.3" pytest pip
mamba remove -y -p $STARR_ROOT/env --force torchaudio   # needs a newer glibc than Rocky 8 has
module load gcc/13.2.0 cuda/13.3.1
(cd $STARR_ROOT/3D-STARR/accel-sim-framework/util/tracer_nvbit && ./install_nvbit.sh && \
  CXX=g++ make -C tracer_tool && make -C tracer_tool/traces-processing && make -C others/traceDsm_tool)

sbatch -A <account> -p gpu -o $STARR_ROOT/logs/%x-%j.out \
  --export=ALL,OUT=$STARR_ROOT/runs/b1_c512,ARGS="--batch 1 --context 512" \
  stack3d/scripts/trace_job.sbatch            # add DRY=1 to skip NVBit
```

Things that bit on FASRC: pip has no `llguidance` wheel for glibc 2.28 (use conda-forge);
conda picks CPU builds of PyTorch on a login node unless `CONDA_OVERRIDE_CUDA` is set;
vLLM's sampler compiles a Triton helper that needs `cuda.h` and `ptxas` (the job loads the
`cuda` module); `others/torch_hook/run.sh` sets `SPINLOCK_HANDLING_MODE=2`, which segfaults
the tracer unless a spinlock-detection pass was run first (`trace_decode.sh` sets it to 0).

Tests: `python3 -m pytest stack3d/tests/py/test_workload.py` (no GPU, no vLLM).

## Power model (workflow step 5)

`stack3d/power/power_model.py` turns a step 4a run into power per heat source: the compute
block and the SRAM strip of the logic die, and each DRAM die. Pure Python, no GPU. HotSpot is
not used: MFIT already models the logic die from these block powers.

```bash
# Optional but recommended: fit the logic coefficients to the GPU energy NVML measured.
python3 stack3d/power/power_model.py calibrate --run-dir run_dir/ --out logic_params.json

# Power for one placement and controller (defaults: interleaved data, 3.9 us everywhere).
python3 stack3d/power/power_model.py run --run-dir run_dir/ --out power_dir/     --params logic_params.json --n-layers 4     --placement placement.csv --placement-id C     --refresh refresh_per_layer.csv --controller per-layer-relaxed
```

| File | What it holds |
|---|---|
| `power_trace.csv` | `P_compute_W`, `P_sram_W`, `P_dram_L*_W` in 0.1 s bins (`--dt`), the thermal model's time step; energy is conserved |
| `power_steady.csv` | time-weighted average per phase (prefill, decode, mixed, idle, busy, all), for steady-state temperatures |
| `power_steps.csv` | the same per engine step, with FLOPs and bytes |
| `power_summary.json` | parameters used, relaxed-row fraction and refresh power per die, DRAM breakdown (background / activate / read-write / refresh) |

- **DRAM die:** background + activations + read/write + refresh (Eq 5), with the constants of
  `collect_results.py`. Bytes per die = bytes per class from `traffic.csv` × the placement's
  share. It reads the same `placement.csv` and `refresh_per_layer.csv` as `stack3d_prep.py`,
  so step 6 can loop: power → temperature → tREFI → power.
- **Logic die:** `idle_w` when nothing runs, otherwise
  `active_w + e_flop·FLOPs/dt + e_byte·bytes/dt`, capped at 300 W (compute) and 30 W (SRAM).
  **The default coefficients are placeholders.** `calibrate` fits them to measured GPU energy
  and rescales so the GPU's peak maps to the 330 W design point; do it on the GPU and workload
  mix you report.
- **A100 calibration** (`stack3d/power/logic_params_a100.json`, pass it with `--params`):
  fitted on an A100 80 GB (FASRC) to two Gemma 2 2B serving runs, a chat mix (790 requests,
  9,726 steps) and a prefill-heavy mix (175 requests of ~1,900 prompt tokens). 179
  two-second windows, R² 0.97, mean error 3.5 W. GPU fit: 106 W all the time while serving
  (98 W measured idle after model load), plus 2.1 pJ per FLOP and 0.22 nJ per byte moved.
  The GPU was inside a step 72% of the wall-clock time (the rest is vLLM scheduling the next
  step); averaged over wall-clock time it drew 187 W, and 219 W while executing. The highest
  executing power over the windows (345 W) maps to the 330 W design point (scale 0.957).
  With these coefficients the chat run gives compute 181 W + SRAM 17 W in decode (198 W
  against 203 W measured after scaling) and 276 W + 17 W in mixed steps; idle is 85 W + 9 W;
  DRAM is 1.0 W per die idle and 3.6 W per die in decode (4 dies, 8 channels per die, data
  spread evenly, 3.9 µs refresh). Only the decode figure can be compared per phase: the
  energy counter moves every 65 ms, too coarse to split single prefill or mixed steps from
  their neighbours, so those are checked through the window fit only.
- **How the calibration measures energy.** It differences the NVML energy counter's running
  total (`gpu_energy_total_j`) over windows of `--window` seconds (default 2) of wall-clock
  time, and fits `E = active·t_wall + e_flop·FLOPs + e_byte·bytes`. `active` therefore
  includes the pauses between steps, and the design point is matched to the power while
  executing, because `run` models back-to-back steps. Summing the per-step `gpu_energy_j`
  instead (the fallback for logs without the running total) misses counter updates that fall
  between steps: on the same workloads it gave R² 0.62 and 24 W mean error.
- The per-byte energy is split between compute and SRAM in proportion to their caps (9% to
  SRAM); `--sram-byte-share` changes it. A 50/50 split pinned SRAM at its cap on A100 decode
  steps and lost a fifth of the measured power.
- Stack and energy parameters (`channels_per_layer`, `bytes_per_act`, DRAM currents, caps) are
  in `DEFAULT_PARAMS`; override any of them with `--params file.json`.
- **Channels per die must match the simulator.** `collect_results.py` charges background and
  refresh energy per channel of the simulator config, so pass that config with
  `--gpgpusim-config`: channels per die become its `-gpgpu_n_mem` / layers (12 for
  SM90_H200 and 10 for SM80_A100 with 4 dies). Without it the default is 8, which is what
  the DRAM numbers above use; background and refresh power scale with this count.
- `P_dram_L0_W` is the die next to the logic die (DRAM 1, the hottest), the same layer
  numbering as `placement.csv` and `refresh_per_layer.csv`.

Tests: `python3 -m pytest stack3d/tests/py/test_power.py`.

## Thermal sweep (workflow step 2)

`stack3d/thermal/sweep.py` runs MFIT (`MFIT/`) on 392 DRAM-on-logic stack designs and saves,
for each, MFIT's thermal network and its response to one watt of every heat source. Everything
after this step uses those files instead of calling MFIT again.

```bash
# FASRC: numpy, scipy, pyyaml, matplotlib + SuperLU 7 (see MFIT/INSTALL_SuperLU.md)
SUPERLU_LIB=$HOME/superlu/lib64 sbatch stack3d/scripts/thermal_sweep.sbatch
# one design only, e.g. to check a change:
python3 stack3d/thermal/sweep.py --only '^N04_kz10_h10000$' --out ../3D-STARR-build/thermal/sweep
python3 stack3d/thermal/figures_sweep.py ../3D-STARR-build/thermal/sweep figs/
```

- **Designs.** Main grid: DRAM dies N ∈ {1, 2, 4, 6, 8, 12, 16} × bond-layer vertical
  conductivity kz ∈ {1.5 … 100} W/m·K × heatsink coefficient h ∈ {2,500 … 80,000} W/m²·K
  (336 points), plus one-at-a-time changes around the 4- and 8-high baselines (die, bond and
  logic thickness, TIM, die size, floorplan), a mesh check (10 / 30 grid) and logic-on-top
  stacks. Tags read `N08_kz10_h10000[_variant]`.
- **Stack.** Logic die at the bottom (330 W design point: 300 W compute block, 30 W SRAM
  strip), DRAM dies above it, heatsink on the lid. `dram_1` is the die next to the logic die,
  the same numbering as `P_dram_L0_W`, `placement.csv` and `refresh_per_layer.csv` (layer 0).
- **Output** (`--out`, default `../3D-STARR-build/thermal/sweep`): `index.csv`,
  `layer_temps.csv` (temperature per layer for each heat source alone and all on) and
  `net/<tag>.npz` (G, C, the response matrix R with G·R = B, node coordinates). Finished
  designs are skipped, so a timed-out job just resubmits. The full `net/` folder is over 100 MB
  and stays out of git; `stack3d/tests/data/nets/` holds 13 small (10×10 grid) designs for
  tests and quick runs.

## Thermal model (workflow step 3)

`stack3d/thermal/thermal_model.py` turns one design file into a model that answers in
microseconds, with numpy and scipy only (no MFIT, no SuperLU):

- **Steady state:** T = ambient + R · watts, exactly MFIT's numbers (superposition).
- **Over time:** a reduced model (rational Krylov projection, < 80 states instead of
  thousands of nodes) stepped exactly for piecewise-constant power, so any time step works.
  Against the full network it stays within 0.02 K on the 4-high stack (0.08 K on the
  poorest-conducting design); `validate_against_mfit.py` checks it against MFIT's own
  transient solver.
- **Regions:** temperatures per die or per region (`hotcool` = over the compute block / over the
  SRAM strip, or `tilesK`), the granularity a refresh controller could act on.

```bash
NET=../3D-STARR-build/thermal/sweep/net           # or stack3d/tests/data/nets
python3 stack3d/thermal/thermal_model.py check  --net $NET/N08_kz10_h10000.npz
python3 stack3d/thermal/thermal_model.py tables --net $NET --only '^N04_' --out temps/ --power power_dir/power_steady.csv
python3 stack3d/thermal/thermal_model.py run    --net $NET/N04_kz10_h10000.npz --workload power_dir/power_trace.csv --out run/
```

It reads step 5's files directly (`power_steady.csv` for steady cases, `power_trace.csv` for a
time series); the power file's die count must match the design's. Hand-written examples are in
`stack3d/thermal/examples/`.

## Refresh controller (workflow step 6)

`stack3d/controller/controller.py` closes the loop between power, temperature and refresh. For
every design × data placement × refresh controller it finds the temperatures and refresh rates
that are consistent with each other (refresh heats the DRAM; hotter DRAM needs more refresh),
then reports refresh power (Eq 5), bandwidth lost (Eq 2, Eq 4) and bit-error rates (Eq 6).

| | Placement | Controller |
|---|---|---|
| A | `interleaved` (stock address mapping) | `stack_wide`: one rate for the whole stack, set by its hottest spot |
| B | `interleaved` | `per_layer`: each die follows its own hottest spot |
| C | `global_kv_hot` | `per_layer_relaxed`: per die; KV rows stay at the base rate (Eq 6 decides if that is safe) |
| D | `local_kv_hot` | `per_layer_relaxed` |
| E | `all_kv_hot` | `per_layer_relaxed` |
| F | `weights_striped_kv_hot` | `per_layer_relaxed` |
| G | `kv_hot_regions` | `per_region_relaxed`: per region of each die |
| H | `all_kv_cool` | `per_layer_relaxed`: the opposite of E, KV on the coolest dies (negative control) |

All 9 × 5 combinations are solved; the other pairs are named `placement+controller`.

**KV placement baselines.** "High" means the hottest dies, the ones that refresh most often.

| Baseline | `--placements` | Where the KV cache goes |
|---|---|---|
| Uniform | `interleaved` | every class evenly over all dies (the stock address mapping) |
| High KV | `all_kv_hot` | global KV, then local KV, fill the hottest dies first |
| Low KV | `all_kv_cold` | global KV, then local KV, fill the coolest dies first |
| High global, random local | `global_kv_hot_local_random` | global KV on the hottest dies; each local-attention layer's KV whole on a die drawn at random |
| High local, random global | `local_kv_hot_global_random` | local KV on the hottest dies; each global-attention layer's KV whole on a die drawn at random |

- Weights go evenly over the space that is left, in all five.
- **Random** = the class is cut into one piece per attention layer (15 local and 3 global for
  Gemma 3 270M; the count comes from `kv_groups` in the run's `meta.json`, or
  `placement.random_units` in `--params`). Each piece lands whole on one die, drawn with
  probability in proportion to the die's free space.
- **Seeds:** `--seeds 0,1,2,3,4` solves every random placement once per seed, named
  `<placement>_s<seed>`. Without `--seeds` there is one draw, with `placement.random_seed` (0).
  One draw is one sample; report the spread over seeds.
- For step 9, `stack3d/<design>/<phase>/placement_units.csv` lists the die of every piece;
  pass it to `stack3d_prep.py --placement-units` so each KV tensor sits on its own die.
  `power_model.py` needs only `placement.csv`, which holds the same placement as class shares.

**Inputs come straight from steps 4 and 5.** `--run-dir` takes a step 4a serving run
(`traffic.csv`, `kv_idle.csv`, `meta.json`) and `from_run.py` reads it through
`power_model.py`: logic power per phase, DRAM background and read/write/activate power per data
class, stored bytes per class (`peak_class_bytes`), bytes per decode step, and a histogram of
how long each byte sits between reads (rows reread after a user's think time come from
`kv_idle.csv`). DRAM power then follows each placement; refresh power is the controller's own
(Eq 5 with the power model's constants).

```bash
# steady state, every design and config; --stack3d also writes the step 9 inputs
python3 stack3d/controller/controller.py steady --net $NET --run-dir RUN/ \
    --power-params stack3d/power/logic_params_a100.json --phases decode,prefill,idle --out ctrl/ --stack3d \
    [--gpgpusim-config gpgpusim.config]
# closed loop over the whole run (0.1 s power bins, 5 ms thermal steps, controller every update period)
python3 stack3d/controller/controller.py loop --net $NET/N12_kz3_h10000.npz --run-dir RUN/ \
    --power-params stack3d/power/logic_params_a100.json --out loop/
```

| Output | What it holds |
|---|---|
| `refresh_per_layer.csv` | per die: hottest °C, refresh step k, tREFI (strong / relaxed / effective), busy fraction ρ, refresh W |
| `refresh_energy.csv` | per config: total refresh W, ratio to config A, worst-die bandwidth left, time per token vs A |
| `error_rates.csv`, `error_rate_range.csv` | Eq 6 bit-error rate per class, and the grid of rates step 7 should inject |
| `placement.csv`, `refresh_per_region.csv` | GB of every class in every region, refresh step per region |
| `stack3d/<design>/<phase>/` | `placement.csv` and `refresh_per_layer.csv` in the format of `stack3d_prep.py` and `power_model.py`, one id per config (A–G); `placement_units.csv` (die of every piece of a randomly placed class); `args.json` (class bytes, capacity, layers, channels) and `commands.txt` with the exact command lines |

- **Agreement with steps 5 and 9 is tested.** For every config, `power_model.py run` fed the
  exported files gives the controller's DRAM power per die (within 2 mW), and
  `stack3d_prep.py` accepts them with the same tREFI in cycles and the same blended interval.
- **Channels per die:** pass the same `--gpgpusim-config` as to `power_model.py`; channels per
  die become `-gpgpu_n_mem` / dies of each design (otherwise 8).
- **`refresh_keeps_up: false`** in `args.json` marks configs where some die would need
  tREFI < tRFC (more than 100% of the time refreshing). The controller counts that die at 100%;
  `power_model.py` does not cap Eq 5. Those design points are not physical and should not go
  to the simulator.
- Knobs (`--params`): sensor margin, hysteresis and update period of the loop, relaxed cap,
  which classes are relaxed, `kv_fill_fraction` (fill the stack with parked KV, as a busy
  server would). Rows nobody uses are refreshed at the strong rate unless the power model's
  `stack.unused_rows` is `relaxed`, the same rule as `stack3d_prep.py`.
- **First numbers (synthetic Gemma 2 2B run, A100-calibrated power, decode):** 4-high stacks
  stay below 85 °C except with a poor bond layer (kz 1.5, h 2,500: 120 °C, configs A–D cannot
  keep up, E–G can). The 12-high kz 3 stack reaches 104 °C: per-die control (B) halves refresh
  power against A, and G cuts it to 41%. These come from `stack3d/tests/py/sample_run.py`, a
  synthetic run; rerun on a real step 4a run before quoting them.

## Running steps 3 → 6 on a new run

The pieces connect through files, so each person runs their step and the rest reruns on the
newest outputs:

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
