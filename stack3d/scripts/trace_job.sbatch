#!/bin/bash
# Step 4b on a Slurm cluster (written for FASRC): one Gemma decode step on a GPU,
# dry (ranges.csv + byte counts only) or under the NVBit tracer.
#
#   export STARR_ROOT=/path/with/env+hf+3D-STARR
#   sbatch -A <account> -p gpu_test -o $STARR_ROOT/logs/%x-%j.out \
#     --export=ALL,OUT=$STARR_ROOT/runs/b1_c512,ARGS="--batch 1 --context 512",DRY=1 \
#     stack3d/scripts/trace_job.sbatch
#
# STARR_ROOT holds: env/ (Python with vLLM), hf/ (HF_HOME with the model),
# 3D-STARR/ (this repo, tracer built). DRY=1 skips NVBit.
#SBATCH --job-name=starr-trace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
set -euo pipefail
ROOT=${STARR_ROOT:?set STARR_ROOT}
REPO=${STARR_REPO:-$ROOT/3D-STARR}
OUT=${OUT:?set OUT}
ARGS=${ARGS:-}
# cuda module: cuda.h and ptxas for the Triton JIT kernels vLLM compiles at start-up.
module load cuda/13.3.1-fasrc01 >/dev/null 2>&1 || true
# conda libstdc++ (newer than the system one) for Python, the tracer and post-processing
export LD_LIBRARY_PATH=$ROOT/env/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHON=$ROOT/env/bin/python
export HF_HOME=$ROOT/hf HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export XDG_CACHE_HOME=$ROOT/cache XDG_CONFIG_HOME=$ROOT/cache/config
mkdir -p "$OUT"
echo "node $(hostname)  start $(date)  job ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cd "$REPO"
t0=$SECONDS
if [ "${DRY:-0}" = 1 ]; then
  "$PYTHON" stack3d/workload/trace_decode.py --out "$OUT" --dry-run $ARGS
else
  stack3d/scripts/trace_decode.sh "$OUT" $ARGS
fi
echo "done in $((SECONDS - t0)) s  $(date)"
du -sh "$OUT" "$OUT"/traces 2>/dev/null || true
