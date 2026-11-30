#!/bin/bash
# Build a stock or patched Accel-Sim + GPGPU-Sim pair outside the repo.
#   stack3d/scripts/build.sh stock|patched [build_root]
# stock   = accel-sim-framework from git ref $STOCK_REF (default: main) + pristine GPGPU-Sim
# patched = accel-sim-framework from the working tree + GPGPU-Sim with stack3d files + hooks.patch
set -euo pipefail
VARIANT=${1:?usage: build.sh stock|patched [build_root]}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
ROOT=${2:-${STACK3D_BUILD:-$REPO/../3D-STARR-build}}
GPGPUSIM_URL=https://github.com/accel-sim/gpgpu-sim_distribution.git
GPGPUSIM_COMMIT=${GPGPUSIM_COMMIT:-4195dd4}
STOCK_REF=${STOCK_REF:-main}
DEST=$ROOT/$VARIANT
JOBS=${JOBS:-8}

module load gcc/12.2.0-fasrc01 cmake/3.31.6-fasrc01 cuda/12.4.1-fasrc01 >/dev/null 2>&1 || true
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-$(dirname "$(dirname "$(which nvcc)")")}

mkdir -p "$ROOT"
if [ "${INCREMENTAL:-0}" = 1 ] && [ -d "$DEST/accel-sim-framework/gpu-simulator/gpgpu-sim" ]; then
  # Re-sync sources into an existing build and rebuild only what changed.
  GS=$DEST/accel-sim-framework/gpu-simulator/gpgpu-sim
  if [ "$VARIANT" = patched ]; then
    rsync -a --exclude gpu-simulator/gpgpu-sim --exclude gpu-simulator/build \
      --exclude gpu-simulator/bin --exclude gpu-simulator/extern \
      "$REPO/accel-sim-framework/" "$DEST/accel-sim-framework/"
    for f in "$REPO"/stack3d/gpgpu-sim/src/*.{h,cc}; do
      cmp -s "$f" "$GS/src/gpgpu-sim/$(basename "$f")" || cp "$f" "$GS/src/gpgpu-sim/"
    done
  fi
  cd "$DEST/accel-sim-framework"
  set +u; source ./gpu-simulator/setup_environment.sh release >/dev/null; set -u
  cmake --build ./gpu-simulator/build/release -j"$JOBS"
  cmake --install ./gpu-simulator/build/release >/dev/null
  echo "BUILT $VARIANT (incremental): $DEST/accel-sim-framework/gpu-simulator/bin/release/accel-sim.out"
  exit 0
fi
rm -rf "$DEST/accel-sim-framework"
mkdir -p "$DEST"
if [ "$VARIANT" = stock ]; then
  git -C "$REPO" archive "$STOCK_REF" accel-sim-framework | tar -x -C "$DEST"
else
  cp -r "$REPO/accel-sim-framework" "$DEST/"
fi
GS=$DEST/accel-sim-framework/gpu-simulator/gpgpu-sim
CACHE=$ROOT/.gpgpu-sim-$GPGPUSIM_COMMIT
if [ ! -d "$CACHE/.git" ]; then
  git clone -q "$GPGPUSIM_URL" "$CACHE"
fi
git -C "$CACHE" checkout -q "$GPGPUSIM_COMMIT"
cp -r "$CACHE" "$GS"
if [ "$VARIANT" = patched ]; then
  cp "$REPO"/stack3d/gpgpu-sim/src/*.{h,cc} "$GS/src/gpgpu-sim/"
  git -C "$GS" apply "$REPO/stack3d/gpgpu-sim/hooks.patch"
fi

cd "$DEST/accel-sim-framework"
set +u
source ./gpu-simulator/setup_environment.sh release
set -u
cmake -S ./gpu-simulator -B ./gpu-simulator/build/release -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build ./gpu-simulator/build/release -j"$JOBS"
cmake --install ./gpu-simulator/build/release >/dev/null
BIN=$DEST/accel-sim-framework/gpu-simulator/bin/release/accel-sim.out
ls -la "$BIN"
echo "BUILT $VARIANT: $BIN"
