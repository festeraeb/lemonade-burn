#!/bin/bash
V=/mnt/models/vk; R=$V/results/capture; cd $R; NEW=/mnt/models/engines/lemonade-burn/20261205-capture-d8ce345
M=/mnt/models/lfm25/LFM2.5-24B-A2B-QAD-Q4_0.gguf; TOK=/mnt/models/lfm25/tokenizer.json
echo "== E tapcheck, two-card layout (RX 6700 XT trunk, WX 5100 holds MoE layers 28-39)"
env LB_WGPU_DEVICE=bus:0000:0c:00.0 LB_THREADS=20 CUBECL_WGPU_RING_MB=64 CUBECL_WGPU_RING_THREADS=4 CUBECL_WGPU_POLL_CALLER=1 numactl --cpunodebind=0 --membind=0 $NEW/bin/lfm2-tapcheck --model $M --tokenizer $TOK --layers 0,2,9,20,28,30,31,39 --gpu-budget-mb 9000 --w2w-placement $R/placement-2card-now.json --out $R/twocard --report $R/twocard.json > twocard.log 2>&1; echo "rc=$?" >> twocard.log
grep -E "w2w in-box|worst residual|\[ok\]|\[FAIL\]|RESULT|rc=|ffn_moe_topk|panicked|error" twocard.log | cut -c1-200
CMB=6500 bash $R/c1_bc.sh
