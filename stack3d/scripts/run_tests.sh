#!/bin/bash
# Run the stack3d test tiers.
#   stack3d/scripts/run_tests.sh [0|1|all] [extra pytest args]
# Tier 0: C++ core unit tests + Python tool tests (seconds, no simulator).
# Tier 1: simulator tests (needs stock+patched builds and the llama trace; ~1 h on 8 cores).
set -euo pipefail
TIER=${1:-0}; shift || true
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
BUILD=${STACK3D_BUILD:-$REPO/../3D-STARR-build}
PY=${STACK3D_PYTHON:-$BUILD/venv/bin/python}
if [ ! -x "$PY" ]; then
  python3 -m venv "$BUILD/venv" && "$BUILD/venv/bin/pip" install -q pytest pytest-xdist
fi
# steps 2, 3 and 6 (thermal sweep, thermal model, controller) need numpy, scipy and pyyaml; without them their tests are skipped
"$PY" -c 'import numpy, scipy, yaml' 2>/dev/null || "$PY" -m pip install -q numpy scipy pyyaml || echo "warning: numpy/scipy/pyyaml missing: thermal and controller tests will be skipped"
# the MFIT re-run test needs SuperLU 7 (FASRC: export SUPERLU_LIB=<dir with libsuperlu.so.7>); skipped otherwise
if [ -n "${SUPERLU_LIB:-}" ]; then export LD_LIBRARY_PATH="$SUPERLU_LIB:${LD_LIBRARY_PATH:-}"; fi
module load gcc/12.2.0-fasrc01 >/dev/null 2>&1 || true

if [ "$TIER" = 0 ] || [ "$TIER" = all ]; then
  mkdir -p "$BUILD/tests"
  g++ -std=c++17 -O2 -Wall -Wextra -I"$REPO/stack3d/gpgpu-sim/src" \
      "$REPO/stack3d/tests/cpp/test_core.cc" -o "$BUILD/tests/test_core"
  "$BUILD/tests/test_core"
  "$PY" -m pytest -q -p no:cacheprovider "$REPO/stack3d/tests/py" "$@"
fi
if [ "$TIER" = 1 ] || [ "$TIER" = all ]; then
  cd "$REPO/stack3d/tests/sim"
  "$PY" -m pytest -v -s -p no:cacheprovider . "$@"
fi
