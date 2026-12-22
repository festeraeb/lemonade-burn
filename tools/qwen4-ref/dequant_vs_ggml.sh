#!/bin/bash
# lb-gguf dequantisation vs ggml to_float, one tensor per quant type of the Qwen4 files.
# Knobs: DQ_TARGETS (list, default dequant_targets.txt beside this script; dequant_targets_gsq.txt = the GSQ-RCO IQ3_XXS file),
#        DQ_OUT (where the ggml dumps go), QWEN4_CHECK (the qwen4-check binary), GGML_DEQUANT (built from ggml_dequant.cpp like qwen4_ref).
B=/mnt/raid0/engines/llama.cpp/20261204-b12973-qwen4-cuda12.8-sm60_61_75-avx512
export LD_LIBRARY_PATH=$B/bin
HERE=$(cd "$(dirname "$0")" && pwd)
T=${DQ_TARGETS:-$HERE/dequant_targets.txt}
OUT=${DQ_OUT:-/data/builds/lb-qwen4-ref}
QC=${QWEN4_CHECK:-/data/cargo-target/release/qwen4-check}
GD=${GGML_DEQUANT:-/data/builds/lb-qwen4-ref/ggml_dequant}
mkdir -p "$OUT"
while read ty file name ne0 nr; do
  [ -z "$ty" ] && continue
  last=$((nr-1)); mid=$((nr/2)); rows="0,1,$mid,$((mid+7)),$last"
  ref="$OUT/dq_${ty}_${name//\//_}.f32"
  NE0=$ne0 "$GD" "$file" "$name" "$ref" ${rows//,/ } > /dev/null || { echo "$ty: ggml dump failed"; continue; }
  echo "== $ty $name"
  "$QC" --model "$file" dequant-cmp --tensor "$name" --ref "$ref" --rows $rows
done < "$T"
