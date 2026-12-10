#!/usr/bin/env bash
#
# build.sh - configure & build kinect-app.
#
# Usage:
#   ./build.sh          # configure (if needed) and build
#   ./build.sh --clean  # wipe build/ first, then configure and build
#
# The binary ends up at build/kinect-app.

set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")"

CLEAN=0
while [ $# -gt 0 ]; do
  case "$1" in
    --clean) CLEAN=1; shift ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \?//'; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

# ---------------------------------------------------------------- build
JOBS="$(nproc 2>/dev/null || echo 4)"

if [ "$CLEAN" -eq 1 ]; then
  echo "==> Removing build/"
  rm -rf build
fi

echo "==> Configuring (cmake)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

echo "==> Building with $JOBS jobs"
cmake --build build -j"$JOBS"

echo "==> Done. Binary: build/kinect-app"
