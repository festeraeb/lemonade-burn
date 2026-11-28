#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "${ROOT}"
export GEMMA4_MODEL="${GEMMA4_MODEL:-/mnt/t440/models/Gemma-4-26B-MoE-IQ4_XS.gguf}"
export GEMMA4_GPU="${GEMMA4_GPU:-0}"
LOG="${LOGIT_AUDIT_LOG:-/tmp/gemma4_logit_audit.log}"
cargo test --release -p cesarops-inference --test test_gemma4_logit_audit \
  logit_audit_3x3_top5 -- --ignored --nocapture 2>&1 | tee "${LOG}"
grep -E "Greedy|VERDICT|top-" "${LOG}" | tail -25
