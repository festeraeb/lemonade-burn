#!/bin/bash
# Build the llama.cpp reference tools for Inkling on the T440 (CPU only, out-of-tree; the source tree is never touched).
#   bash build_ref.sh [OUTDIR=/data/builds/inkling2-ref]
# Produces OUTDIR/eval-callback (from evalcb.cpp) and OUTDIR/ref_logits (from ref_logits.c), plus OUTDIR/build (CMake tree).
# Env: LLAMA_SRC (default /data/builds/llama-nautiburn-mainline), JOBS (default 16).
set -euo pipefail
OUT=${1:-/data/builds/inkling2-ref}
SRC=${LLAMA_SRC:-/data/builds/llama-nautiburn-mainline}
JOBS=${JOBS:-16}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
BUILD="$OUT/build"

CPUFLAGS="-DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON"
grep -q -m1 avx2 /proc/cpuinfo || CPUFLAGS="-DGGML_AVX=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF"
# REF_TARGET_AVX=1: build for an AVX+F16C host without AVX2/FMA (e.g. c1's Ivy Bridge Xeons) on an AVX2 build host.
[ "${REF_TARGET_AVX:-0}" = 1 ] && CPUFLAGS="-DGGML_AVX=ON -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=ON -DGGML_BMI2=OFF"
echo "build_ref: $CPUFLAGS"

nice -n 10 cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_HIP=OFF -DGGML_METAL=OFF -DGGML_OPENMP=ON -DGGML_NATIVE=OFF $CPUFLAGS \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
# libllama + libllama-common (+ggml backends) only; our two tools are compiled below.
nice -n 10 cmake --build "$BUILD" -j "$JOBS" --target llama llama-common

LIBDIRS=$(find "$BUILD" -name '*.so' -printf '%h\n' | sort -u)
LFLAGS=""; RP=""
for d in $LIBDIRS; do LFLAGS="$LFLAGS -L$d"; RP="$RP -Wl,-rpath,$d"; done
INC="-I$SRC/include -I$SRC/ggml/include -I$SRC/common -I$SRC/vendor -I$SRC"

nice -n 10 g++ -O2 -std=c++17 -Wno-deprecated-declarations $INC "$HERE/evalcb.cpp" -o "$OUT/eval-callback" \
  $LFLAGS $RP -lllama-common -lllama -lggml -lggml-base -lpthread
nice -n 10 gcc -O2 -std=gnu11 -Wno-deprecated-declarations $INC "$HERE/ref_logits.c" -o "$OUT/ref_logits" \
  $LFLAGS $RP -lllama -lggml -lggml-base -lm
ls -l "$OUT/eval-callback" "$OUT/ref_logits"
