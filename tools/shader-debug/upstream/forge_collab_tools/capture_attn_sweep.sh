#!/usr/bin/env bash
# Native vs llama-debug MOE_SLICE compare. **One knob: MOE_SLICE_LAYER**
#
#   MOE_SLICE_LAYER=0 bash var/forge_collab/tools/capture_attn_sweep.sh
#   MOE_SLICE_LAYER=5 bash var/forge_collab/tools/capture_attn_sweep.sh
#
# Optional: MOE_SLICE_DUMP_DIR=/tmp/moe_dump MOE_SLICE_DUMP_PHASE=post_attn_core,post_o_raw
# dumps full f32 tensors for CPU matvec checks (see test_o_proj_cpu_check.rs).
# Sweep all positions: MOE_SLICE_POS_LIST=0,1,2,3,4 (unset MOE_SLICE_POS)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MODEL="${GEMMA4_MODEL:-/mnt/t440/models/Gemma-4-26B-MoE-IQ4_XS.gguf}"
PROMPT="${PROMPT:-3x3=}"
LAYER="${MOE_SLICE_LAYER:-0}"
DIMS="${MOE_SLICE_DIMS:-16}"
ATTN_LEN="${MOE_SLICE_ATTN_LEN:-16}"
TOL="${MOE_COMPARE_TOL:-0.10}"
# Last token of default 3x3= prefill (BOS + 3,x,3,= → pos 4)
POS="${MOE_SLICE_POS:-4}"
POS_LIST="${MOE_SLICE_POS_LIST:-0,1,2,3,4}"
NATIVE_OUT="${NATIVE_SLICE_LOG:-/tmp/native_attn_sweep_L${LAYER}.log}"
LLAMA_OUT="${LLAMA_SLICE_LOG:-/tmp/llama_attn_sweep_L${LAYER}.log}"

export MOE_SLICE=1 MOE_SLICE_LAYER="${LAYER}"
export MOE_SLICE_DIMS="${DIMS}" MOE_SLICE_ATTN_LEN="${ATTN_LEN}" PROMPT
export GEMMA4_GPU="${GEMMA4_GPU:-0}"
export GEMMA4_MODEL="${GEMMA4_MODEL:-/mnt/t440/models/Gemma-4-26B-MoE-IQ4_XS.gguf}"
if [[ "${MOE_SLICE_SWEEP:-0}" == "1" ]]; then
  export MOE_SLICE_POS_LIST="${MOE_SLICE_POS_LIST:-${POS_LIST}}"
else
  export MOE_SLICE_POS="${MOE_SLICE_POS:-${POS}}"
fi

echo "=== layer=${LAYER} pos=${POS} prompt='${PROMPT}' tol=${TOL} ===" >&2
cd "${ROOT}"
cargo test --release -p cesarops-inference --test test_gemma4_attn_bisect attn_bisect_multi_pos_prefill -- --ignored --nocapture 2>&1 \
  | tee "${NATIVE_OUT}" | grep MOE_SLICE || true

echo "" >&2
echo "=== llama-debug full prefill (logs all positions in MOE_SLICE_POS_LIST) ===" >&2
DEBUG_BIN="${LLAMA_DEBUG_BIN:-${HOME}/src/llama.cpp/build/bin/llama-debug}"
if [[ ! -x "${DEBUG_BIN}" ]]; then
  echo "warn: ${DEBUG_BIN} missing — native-only sweep; rebuild llama-debug for compare" >&2
  : > "${LLAMA_OUT}"
else
  LLAMA_MOE_ENV=(
    MOE_SLICE=1
    MOE_SLICE_LAYER="${LAYER}"
    MOE_SLICE_DIMS="${DIMS}"
  )
  if [[ -n "${MOE_SLICE_POS:-}" ]]; then
    LLAMA_MOE_ENV+=(MOE_SLICE_POS="${MOE_SLICE_POS}")
  else
    LLAMA_MOE_ENV+=(MOE_SLICE_POS_LIST="${POS_LIST}")
  fi
  # MOE_SLICE prints to stderr; stdout has cb_eval noise — grep before tee.
  # --tensor-filter '^$' disables cb_eval LOG (empty filters log *every* tensor and
  # race with MOE_SLICE fprintf on stderr). MOE_SLICE hooks still run in cb_eval.
  env "${LLAMA_MOE_ENV[@]}" \
    "${DEBUG_BIN}" -m "${MODEL}" -p "${PROMPT}" -n 0 --temp 0 \
    --tensor-filter '^$' --flash-attn off \
    -dev "${LLAMA_DEV:-none}" -ngl "${LLAMA_NGL:-0}" -fit off --no-warmup 2>&1 \
    | grep -E '^MOE_SLICE layer=[0-9]+ pos=[0-9]+ [a-z_0-9]+ dims=[0-9]+ \[' \
    | tee "${LLAMA_OUT}" || true
fi

echo "" >&2
echo "=== attention sweep compare ===" >&2
COMPARE_POS="${MOE_SLICE_POS:-${POS_LIST}}"
python3 "${ROOT}/var/forge_collab/tools/compare_attn_sweep.py" \
  --native "${NATIVE_OUT}" --llama "${LLAMA_OUT}" \
  --layer "${LAYER}" --positions "${COMPARE_POS}" --tol "${TOL}"
