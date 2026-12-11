# Running on Modal

Steps 4 and 5 (workload, kernel traces, power model), steps 2, 3 and 6 (thermal sweep,
thermal model, refresh controller) and the patched simulator for step 9 also run on
[Modal](https://modal.com), with
all data on shared volumes so that several people can work on different steps from the same files. Everything is in
`stack3d/modal_app/starr.py`; nothing has to be installed or built by hand.

```bash
pip install modal && modal token new          # once; pick your workspace
modal run --detach stack3d/modal_app/starr.py::tests
```

`--detach` keeps the run going when your laptop sleeps; `modal app logs starr` shows its output.
In Git Bash on Windows, set `MSYS_NO_PATHCONV=1` first, or volume paths get rewritten.

| Volume | Mounted at | Holds |
|---|---|---|
| `starr-traces` | `/data/traces` | kernel traces, one directory per traced step |
| `starr-runs` | `/data/runs` | every other output: serving runs, calibration, power |
| `starr-hf` | `/data/hf` | Hugging Face cache with the Gemma weights |

What the project's own workspace holds (in a new workspace the volumes start empty; the functions
below create everything):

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

**A whole design at once.** `stack3d/scripts/step9_modal.py` does both commands for every KV placement ×
refresh controller of one design, one detached app per run, so the runs go on when your machine is off:

```bash
python stack3d/scripts/step9_modal.py survey                                   # optional: die temperatures of the 4-high designs, hottest first
python stack3d/scripts/step9_modal.py prep    --design N04_kz1p5_h2500         # step 6, simulator inputs, manifest -> starr-runs:/step9_gemma3/
python stack3d/scripts/step9_modal.py launch  --design N04_kz1p5_h2500 --dry   # print the 26 runs; without --dry, start them (a regex picks some)
python stack3d/scripts/step9_modal.py watch   --design N04_kz1p5_h2500         # or status (apps, restarts) / progress (kernels done, time left)
python stack3d/scripts/step9_modal.py collect --design N04_kz1p5_h2500         # -> starr-runs:/step9_gemma3/sim_results_<design>.csv, and a table
```

The 26 runs are refresh off, the 5 placement baselines × 3 controllers (`stack_wide`, `per_layer`,
`per_layer_relaxed`), and the 5 baselines with every die fixed at 1× and at 2× the base refresh rate. The fixed
rates are reference points: step 6 did not choose them, so a hot die may be refreshed too rarely. The defaults
are the Gemma 3 270M trace and serving run with the Gemma 2 power fit (`prep --help` lists the options). A run
takes 40 minutes to 2 hours on 5 cores. The results for `N04_kz1p5_h2500` are on the volume.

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
