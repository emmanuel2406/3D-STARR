#!/bin/bash
#SBATCH -J thermal_sweep
#SBATCH -c 8
#SBATCH -t 0-03:00
#SBATCH --mem=100G
#SBATCH -o thermal_sweep_%j.log
# Workflow step 2: MFIT sweep of DRAM-on-logic stack designs (392 designs, 1 mm grid; 16-high designs need ~12 GB each).
# Submit from the repo root:   sbatch -p <partition> [-A <account>] stack3d/scripts/thermal_sweep.sbatch
# Needs a Python with numpy, scipy, pyyaml, matplotlib (STACK3D_PYTHON) and SuperLU 7 (SUPERLU_LIB, see MFIT/INSTALL_SuperLU.md).
# Finished design points are skipped, so resubmitting after a timeout continues where it stopped.
set -euo pipefail
REPO=$(pwd)
PY=${STACK3D_PYTHON:-python3}
export LD_LIBRARY_PATH=${SUPERLU_LIB:?set SUPERLU_LIB to the directory with libsuperlu.so.7}:${LD_LIBRARY_PATH:-}
export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=${OUT:-$REPO/../3D-STARR-build/thermal/sweep}
"$PY" "$REPO/stack3d/thermal/sweep.py" --out "$OUT" --jobs ${SLURM_CPUS_PER_TASK:-8} | grep -v "Power index"
