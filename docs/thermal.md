# Thermal sweep and thermal model (workflow steps 2 and 3)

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
