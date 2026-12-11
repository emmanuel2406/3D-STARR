# Power model (workflow step 5)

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
