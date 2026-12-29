#!/bin/bash
# build.sh [BUILD_DIR]: configure and build the engine (CUDA 12.x, a host compiler CUDA accepts).
#   CUDA_HOME    CUDA 12.x toolkit (default: first existing of /usr/local/cuda-12.9, /usr/local/cuda-12.6,
#                /usr/local/cuda; CUDA 13 dropped sm_60/sm_70)
#   CUDAHOSTCXX  host C++ compiler for nvcc and the C++ sources (default g++-13; CUDA 12.x accepts gcc up to 13)
#   CMAKE        cmake 3.24 or newer (default cmake)
#   NEO_V100_PROFILE=1|0  force the V100 (sm_70) profile on or off. Unset: detected from nvidia-smi; a V100
#                present -> ON with CMAKE_CUDA_ARCHITECTURES=70 (a separate sm_70-only V100 engine), otherwise
#                OFF with the upstream P100 baseline (sm_60 only). On P100 hosts the default behavior is unchanged.
#   JOBS         compile jobs (default nproc; use JOBS=2 on a 16 GB host)
#   LLAMA_DIR    optional llama.cpp source+build tree, for the reference tools (test_quant, ref_llama)
# The default target builds libneo.so, neo_cli and every test/bench executable, including the binaries
# tests/full_test.py needs (duo_dump, len_dump, test_slots, test_restore, test_store_sizes, test_logprobs,
# test_multi_ctx, test_shared_store).
set -e
cd "$(dirname "$0")"
B=${1:-build}
if [ -z "${CUDA_HOME:-}" ]; then
  for d in /usr/local/cuda-12.9 /usr/local/cuda-12.6 /usr/local/cuda; do
    if [ -x "$d/bin/nvcc" ]; then CUDA_HOME=$d; break; fi
  done
fi
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6}
CXX_HOST=${CUDAHOSTCXX:-g++-13}
CMAKE=${CMAKE:-cmake}
if [ -z "${JOBS:-}" ]; then
  JOBS=$(nproc)
  # CUDA compilation of the larger translation units uses several GB each; keep a 16 GB host safe.
  MEMGB=$(awk '/MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo 0)
  if [ "${MEMGB:-0}" -gt 0 ] && [ "$MEMGB" -lt 24 ] && [ "$JOBS" -gt 3 ]; then JOBS=3; fi
fi
if [ ! -f "$B/CMakeCache.txt" ]; then
  V100=${NEO_V100_PROFILE:-}
  case "$V100" in
    1|ON|on|true|TRUE) V100=ON; ARCH=70 ;;
    0|OFF|off|false|FALSE) V100=OFF; ARCH=60 ;;
    "")
      # Plain `bash engine/build.sh`: enable the separate sm_70 V100 profile only on a host with a V100;
      # P100-only machines keep the upstream sm_60-only build. Force with NEO_V100_PROFILE=0|1.
      if command -v nvidia-smi >/dev/null 2>&1 && \
         nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi 'V100'; then
        V100=ON; ARCH=70
      else
        V100=OFF; ARCH=60
      fi
      ;;
    *) echo "NEO_V100_PROFILE=$V100: use 0/OFF or 1/ON" >&2; exit 2 ;;
  esac
  "$CMAKE" -S . -B "$B" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_HOST_COMPILER="$CXX_HOST" \
    -DCMAKE_CXX_COMPILER="$CXX_HOST" -DCMAKE_C_COMPILER="${CC:-${CXX_HOST/g++/gcc}}" \
    -DNEO_V100_PROFILE="$V100" -DCMAKE_CUDA_ARCHITECTURES="$ARCH" ${LLAMA_DIR:+-DLLAMA_DIR="$LLAMA_DIR"}
fi
"$CMAKE" --build "$B" -j "$JOBS"
