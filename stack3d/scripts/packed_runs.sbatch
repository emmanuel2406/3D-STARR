#!/bin/bash
# One packed job: remaining tier-1 tests + the per-HBM-stack refresh matrix.
# Accel-Sim is CPU-only; the GPU is requested only because kempner_undergrads
# needs gres on kempner partitions.
#SBATCH --job-name=stack3d
#SBATCH --partition=kempner_rtx
#SBATCH --account=kempner_undergrads
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=15
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/n/netscratch/kdbrantley_lab/Lab/erassou/scrap/3D-STARR-build/slurm-%j.out

set -uo pipefail
REPO=/n/netscratch/kdbrantley_lab/Lab/erassou/scrap/3D-STARR
BUILD=/n/netscratch/kdbrantley_lab/Lab/erassou/scrap/3D-STARR-build
TESTS=${TESTS:-1}       # 0 skips the tier-1 tests
MATRIX=${MATRIX:-1}     # 0 skips the HBM-stack matrix
module load gcc/12.2.0-fasrc01 >/dev/null 2>&1
cd "$REPO"
echo "node $(hostname)  start $(date)"

if [ "$TESTS" = 1 ]; then
  stack3d/scripts/run_tests.sh 1 -n 4 > "$BUILD/test-runs/tier1_batch.log" 2>&1 &
  T_PID=$!
fi
if [ "$MATRIX" = 1 ]; then
  W=$BUILD/hbm-stacks
  if [ ! -s "$W/layer0_ranges.csv" ]; then
    STACK3D_TMP=$W/tmp python3 -I stack3d/tools/make_variant_traces.py ranges \
      "$W/traces/layer0" --out "$W/layer0_ranges.csv" > "$W/ranges.log" 2>&1
  fi
  python3 stack3d/experiments/hbm_stacks.py -j 9 > "$W/matrix.log" 2>&1 &
  M_PID=$!
fi
[ "$TESTS" = 1 ] && { wait $T_PID; echo "tier-1 tests exit $?"; }
[ "$MATRIX" = 1 ] && { wait $M_PID; echo "matrix exit $?"; }
echo "end $(date)"
