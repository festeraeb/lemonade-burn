#!/usr/bin/env bash
# Automated layer bisect — only sweep variable is MOE_SLICE_LAYER (via loop).
#
#   bash var/forge_collab/tools/bisect_layers.sh
#   MAX_LAYER=29 bash var/forge_collab/tools/bisect_layers.sh
#
# Stops at first layer where compare exits non-zero.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
MAX_LAYER="${MAX_LAYER:-5}"
FIRST_FAIL=""

echo "=== bisect layers 0..${MAX_LAYER} (set MOE_SLICE_LAYER per step) ===" >&2

for layer in $(seq 0 "${MAX_LAYER}"); do
  echo "" >&2
  echo "######## MOE_SLICE_LAYER=${layer} ########" >&2
  if MOE_SLICE_LAYER="${layer}" bash "${ROOT}/var/forge_collab/tools/capture_attn_sweep.sh"; then
    echo "layer ${layer}: PASS" >&2
  else
    FIRST_FAIL="${layer}"
    echo "layer ${layer}: FAIL (first divergence)" >&2
    break
  fi
done

if [[ -n "${FIRST_FAIL}" ]]; then
  echo "" >&2
  echo "VERDICT: first divergence at MOE_SLICE_LAYER=${FIRST_FAIL}" >&2
  echo "  MOE_SLICE_LAYER=${FIRST_FAIL} bash var/forge_collab/tools/capture_attn_sweep.sh" >&2
  LOG_JSONL="${BISECT_LOG:-/tmp/bisect_layers.jsonl}"
  printf '{"ts":"%s","first_fail_layer":%s,"max_layer":%s,"prompt":"%s"}\n' \
    "$(date -Iseconds)" "${FIRST_FAIL}" "${MAX_LAYER}" "${PROMPT:-3x3=}" >> "${LOG_JSONL}"
  exit 1
fi

echo "" >&2
echo "VERDICT: layers 0..${MAX_LAYER} within tolerance" >&2
LOG_JSONL="${BISECT_LOG:-/tmp/bisect_layers.jsonl}"
printf '{"ts":"%s","first_fail_layer":null,"max_layer":%s,"prompt":"%s","status":"pass"}\n' \
  "$(date -Iseconds)" "${MAX_LAYER}" "${PROMPT:-3x3=}" >> "${LOG_JSONL}"
