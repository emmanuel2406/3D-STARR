#!/bin/bash
# Step 4b: trace one Gemma decode step with the Accel-Sim NVBit tracer, dump the
# matching ranges.csv, and post-process the trace for Accel-Sim.
#
#   stack3d/scripts/trace_decode.sh <out_dir> [trace_decode.py options]
#   stack3d/scripts/trace_decode.sh ../3D-STARR-traces/gemma2_b16_n4096 --batch 16 --context 4096
#
# Needs an A100, H100 or H200 (Accel-Sim has configs for those), a Python with
# vLLM (PYTHON=..., default python3), and the tracer built once:
#   (cd accel-sim-framework/util/tracer_nvbit && ./install_nvbit.sh && make)
#
# Output in <out_dir>: ranges.csv, step.json, traces/kernelslist*.g, traces/*.tracez
set -euo pipefail
if [ $# -lt 1 ]; then
  sed -n 2,12p "$0"; exit 1
fi
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TRACER=$REPO/accel-sim-framework/util/tracer_nvbit
OUT=$(mkdir -p "$1" && cd "$1" && pwd); shift
PY=${PYTHON:-python3}

if [ ! -f "$TRACER/tracer_tool/tracer_tool.so" ]; then
  echo "tracer not built: (cd $TRACER && ./install_nvbit.sh && make)" >&2; exit 1
fi
POST=$TRACER/tracer_tool/traces-processing/post-traces-processing
if [ ! -x "$POST" ]; then
  echo "post-traces-processing not built: (cd $TRACER && make)" >&2; exit 1
fi

# The tracer writes to $TRACES_FOLDER/traces/. run.sh loads it with tracing off;
# trace_decode.py switches it on for exactly one decode step.
#
# Same environment as others/torch_hook/run.sh, except SPINLOCK_HANDLING_MODE:
# run.sh sets it to 2, which needs $TRACES_FOLDER/spinlock_detection/
# spinlock_instructions.txt from a separate spinlock_tool pass and segfaults in
# the tracer's receive thread without it. A decode step has no spinlocks.
export TRACES_FOLDER=$OUT
export PYTHONPATH="$TRACER/others:$TRACER/tracer_tool:${PYTHONPATH:-}"
export CUDA_INJECTION64_PATH="$TRACER/tracer_tool/tracer_tool.so"
export NVBIT_INSTRUMENTATION_ENABLED=0
export ALLOW_REG_VAL_TRACING=1
export SPINLOCK_HANDLING_MODE=${SPINLOCK_HANDLING_MODE:-0}
export VLLM_ENABLE_V1_MULTIPROCESSING=0
"$PY" "$REPO/stack3d/workload/trace_decode.py" --out "$OUT" "$@"

shopt -s nullglob
lists=("$OUT"/traces/kernelslist "$OUT"/traces/kernelslist_ctx_*)
found=0
for kl in "${lists[@]}"; do
  [ -f "$kl" ] || continue
  case "$kl" in *.g) continue ;; esac
  echo "post-processing $kl"
  "$POST" "$kl"
  found=1
done
if [ "$found" = 0 ]; then
  echo "no kernelslist in $OUT/traces: the tracer recorded nothing" >&2; exit 1
fi
echo "done: $OUT"
ls "$OUT"
echo "traces/: $(ls "$OUT/traces" | wc -l) files, $(du -sh "$OUT/traces" | cut -f1)"
