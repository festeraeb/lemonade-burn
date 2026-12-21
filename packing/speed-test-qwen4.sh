#!/bin/bash
# Before/after speed test of a planned load: Qwen4 35B UD-IQ2_M on ONE card with 8000 MB for experts.
#   before = the engine's own rule (12 whole layers + ring), after = lb-pack's split for a P100 (20 whole layers + 1557 ring slots)
# Run order before, after, after, before, so that a drift of the machine shows. About four model loads.
# Run `fleet_rules.py preflight use-gpu NODE CARD` first; the card needs about 11 GB free.
#   usage: LB_CUDA_DEVICE=0 packing/speed-test-qwen4.sh
set -u
export LD_LIBRARY_PATH=/usr/local/cuda/lib64 CUDA_DEVICE_ORDER=PCI_BUS_ID LB_CUDA_DEVICE=${LB_CUDA_DEVICE:?card index by PCI bus order}
B=${BIN:-/data/builds/lb-pack-target/release/qwen4-gpu-check}
M=/mnt/raid0/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf
R=/data/builds/lb-qwen4-ref; O=${OUT:-/mnt/fast/expert-packing-20261221/speed}; mkdir -p "$O"
seq=$R/p1.seq.u32,$R/p2.seq.u32,$R/p3.seq.u32,$R/p4.seq.u32
one() { # name, settings...
  n=$1; shift; echo "== $n $* $(date -u +%T) load $(cut -d' ' -f1 /proc/loadavg)"
  env "$@" "$B" --model "$M" --tokens "$seq" --out "$O/$n.f32" --limit 128 --gen 128 --budget-mb 8000 --cap 2048 2>&1 | tee "$O/$n.log" | grep -E 'resident|slots|tok/s|miss|rror'
}
one before-1 LB_Q4_PIPE=2
one after-1 LB_Q4_PIPE=2 LB_Q4_RES=20 LB_Q4_SLOTS=1557
one after-2 LB_Q4_PIPE=2 LB_Q4_RES=20 LB_Q4_SLOTS=1557
one before-2 LB_Q4_PIPE=2
echo "logs in $O"
