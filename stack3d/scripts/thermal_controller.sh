#!/bin/bash
# Workflow steps 3 + 6 on one serving run: power (step 5) -> temperatures (step 3) -> refresh controller (step 6) ->
# placement.csv / refresh_per_layer.csv for stack3d_prep.py and power_model.py (step 9).
#
#   stack3d/scripts/thermal_controller.sh RUN_DIR [OUT]
#
#   RUN_DIR   a step 4a serving run (traffic.csv, kv_idle.csv, meta.json)
#   OUT       default ../3D-STARR-build/controller/<run name>
# Environment (all optional):
#   NET        step 2 design files (default ../3D-STARR-build/thermal/sweep/net; stack3d/tests/data/nets has 13 small ones)
#   ONLY       regex on design names (default: every design)
#   PARAMS     power_model.py --params (default stack3d/power/logic_params_a100.json)
#   SIMCFG     the step 9 gpgpusim.config: channels per die = -gpgpu_n_mem / dies, as power_model.py --gpgpusim-config
#   PHASES     phases to solve (default decode,prefill,mixed,idle,all)
#   LOOP       design names (comma-separated) to also run in closed loop over the whole run, e.g. N04_kz10_h10000,N12_kz3_h10000
#   STACK3D_PYTHON  Python with numpy and scipy
set -euo pipefail
RUN=${1:?usage: thermal_controller.sh RUN_DIR [OUT]}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BUILD=${STACK3D_BUILD:-$REPO/../3D-STARR-build}
OUT=${2:-$BUILD/controller/$(basename "$(cd "$RUN" && pwd)")}
NET=${NET:-$BUILD/thermal/sweep/net}
PARAMS=${PARAMS:-$REPO/stack3d/power/logic_params_a100.json}
PHASES=${PHASES:-decode,prefill,mixed,idle,all}
PY=${STACK3D_PYTHON:-python3}
SIM=(); [ -n "${SIMCFG:-}" ] && SIM=(--gpgpusim-config "$SIMCFG")
[ -d "$NET" ] || NET=$REPO/stack3d/tests/data/nets
[ -d "$NET" ] || { echo "no design files: run step 2 (sbatch stack3d/scripts/thermal_sweep.sbatch) or set NET"; exit 1; }
mkdir -p "$OUT"
export MPLBACKEND=Agg OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

echo "== step 5: power of the run ($PARAMS)"
"$PY" "$REPO/stack3d/power/power_model.py" run --run-dir "$RUN" --out "$OUT/power_interleaved" --params "$PARAMS" "${SIM[@]}"   # 4 dies, as a reference
"$PY" "$REPO/stack3d/controller/from_run.py" summary --run-dir "$RUN" --params "$PARAMS" --out "$OUT/run_summary"

echo "== steps 3 + 6: temperatures and controller, every design x placement x controller, phases $PHASES"
"$PY" "$REPO/stack3d/controller/controller.py" steady --net "$NET" ${ONLY:+--only "$ONLY"} --run-dir "$RUN" --power-params "$PARAMS" \
      --phases "$PHASES" --out "$OUT/steady" --stack3d "${SIM[@]}"

if [ -n "${LOOP:-}" ]; then
  IFS=, read -ra DESIGNS <<< "$LOOP"
  for d in "${DESIGNS[@]}"; do
    echo "== step 6: closed loop over the run on $d"
    "$PY" "$REPO/stack3d/controller/controller.py" loop --net "$NET/$d.npz" --run-dir "$RUN" --power-params "$PARAMS" \
          --out "$OUT/loop/$d" "${SIM[@]}"
  done
fi

echo
echo "done: $OUT"
echo "  steady/refresh_per_layer.csv    temperature, refresh step and tREFI of every die (config A = interleaved data, stock refresh)"
echo "  steady/refresh_energy.csv       refresh power and bandwidth of every config, vs config A"
echo "  steady/error_rates.csv          Eq 6 bit-error rates per class (step 7 input)"
echo "  steady/stack3d/<design>/<phase> placement.csv, refresh_per_layer.csv, args.json, commands.txt for step 9"
