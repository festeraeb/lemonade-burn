#!/usr/bin/env bash
# Umbrella: native vs llama inference bisect + logit audit + CPU matvec checks.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
CMD="${1:-help}"

export GEMMA4_MODEL="${GEMMA4_MODEL:-/mnt/t440/models/Gemma-4-26B-MoE-IQ4_XS.gguf}"
export GEMMA4_GPU="${GEMMA4_GPU:-0}"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/data/cargo-target}"

cd "${ROOT}"

case "${CMD}" in
  logit)
    bash "${ROOT}/var/forge_collab/tools/logit_audit.sh"
    ;;
  sweep)
    bash "${ROOT}/var/forge_collab/tools/capture_attn_sweep.sh"
    ;;
  bisect)
    bash "${ROOT}/var/forge_collab/tools/bisect_layers.sh"
    ;;
  matvec)
    PROJ="${2:-q}"
    case "${PROJ}" in
      q) TEST_FN=q_proj_cpu_orientation_check ;;
      o) TEST_FN=o_proj_cpu_orientation_check ;;
      *) echo "usage: $0 matvec {q|o}" >&2; exit 2 ;;
    esac
    cargo test --release -p cesarops-inference --test "test_${PROJ}_proj_cpu_check" \
      "${TEST_FN}" -- --ignored --nocapture
    ;;
  ingest-memory)
    bash "${ROOT}/scripts/ingest_gemma4_inference_context.sh"
    ;;
  help|*)
    echo "usage: $0 {logit|sweep|bisect|matvec q|matvec o|ingest-memory}" >&2
    exit 2
    ;;
esac
