#!/bin/bash
# One packed job:
#   phase A  validate per-kernel parallel simulation on the decode-layer trace
#            (refresh off + per-stack refresh), and finish the tier-1 tests
#   phase B  per-HBM-stack refresh matrix (9 scenarios), with --parallel-kernels
#            only if phase A's validation passed, else sequential
#
# Submit from the repo root, with your cluster's partition and account:
#   sbatch -p <partition> -A <account> stack3d/scripts/packed_runs.sbatch
# Accel-Sim is CPU-only: add --gres=gpu:1 only if your partition requires a GPU.
# A full-layer sequential run peaks at ~16-20 GB, so 9 in parallel need ~180 GB.
# Outputs go to $STACK3D_BUILD (default: <repo>/../3D-STARR-build).
#SBATCH --job-name=stack3d
#SBATCH --cpus-per-task=15
#SBATCH --mem=180G
#SBATCH --time=10:00:00
#SBATCH --output=stack3d-%j.out

set -uo pipefail
REPO=${STARR_REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}
[ -d "$REPO/stack3d" ] || { echo "submit from the repo root (or set STARR_REPO)" >&2; exit 1; }
BUILD=${STACK3D_BUILD:-$REPO/../3D-STARR-build}
export STACK3D_BUILD=$BUILD
mkdir -p "$BUILD/test-runs" "$BUILD/hbm-stacks"
W=$BUILD/hbm-stacks
TESTS=${TESTS:-1}
MATRIX=${MATRIX:-1}
module load gcc/12.2.0-fasrc01 >/dev/null 2>&1 || true   # FASRC; elsewhere use any GCC >= 9
cd "$REPO"
echo "node $(hostname)  start $(date)"

if [ ! -s "$W/layer0_ranges.csv" ]; then
  STACK3D_TMP=$W/tmp python3 -I stack3d/tools/make_variant_traces.py ranges \
    "$W/traces/layer0" --out "$W/layer0_ranges.csv" > "$W/ranges.log" 2>&1
fi

# ---- phase A
if [ "$TESTS" = 1 ]; then
  stack3d/scripts/run_tests.sh 1 -n 3 > "$BUILD/test-runs/tier1_batch.log" 2>&1 &
  T_PID=$!
fi
if [ "$MATRIX" = 1 ]; then
  python3 stack3d/experiments/hbm_stacks.py --validate -j 12 > "$W/validate.log" 2>&1
  V=$?
  echo "validation exit $V ($(tail -1 "$W/validate.log"))"
fi

# ---- phase B
if [ "$MATRIX" = 1 ]; then
  if [ "$V" = 0 ]; then
    python3 stack3d/experiments/hbm_stacks.py --parallel-kernels -j 12 > "$W/matrix.log" 2>&1
  else
    python3 stack3d/experiments/hbm_stacks.py -j 7 > "$W/matrix.log" 2>&1
  fi
  echo "matrix exit $?"
fi
[ "$TESTS" = 1 ] && { wait $T_PID; echo "tier-1 tests exit $?"; }
echo "end $(date)"
