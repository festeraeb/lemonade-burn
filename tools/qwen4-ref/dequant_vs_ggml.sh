#!/bin/bash
# lb-gguf dequantisation vs ggml to_float, one tensor per quant type of the Qwen4 files
B=/mnt/raid0/engines/llama.cpp/20261204-b12973-qwen4-cuda12.8-sm60_61_75-avx512
export LD_LIBRARY_PATH=$B/bin
cd /data/builds/lb-qwen4-ref   # ggml_dequant is built from tools/qwen4-ref/ggml_dequant.cpp like qwen4_ref; dequant_targets.txt is copied here
while read ty file name ne0 nr; do
  last=$((nr-1)); mid=$((nr/2)); rows="0,1,$mid,$((mid+7)),$last"
  NE0=$ne0 ./ggml_dequant $file $name dq_$ty.f32 ${rows//,/ } > /dev/null || { echo "$ty: ggml dump failed"; continue; }
  /data/cargo-target/release/qwen4-check --model $file dequant-cmp --tensor $name --ref dq_$ty.f32 --rows $rows
done < dequant_targets.txt
