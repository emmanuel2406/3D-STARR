# Refresh controller (workflow step 6)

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
