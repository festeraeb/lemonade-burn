#!/bin/bash
# llama.cpp reference with the indexer's top_k set low, so that short prompts go through the indexer's choice of cells
# (the file's own top_k is 2048: a reference of that length is an hour of processors).
#   bash scripts/nanochonk/make_ref_topk.sh OUT K [MODEL-00001-of-0000N.gguf]
# Needs OUT/ref from make_ref.sh (its rendered prompts and ids). Writes OUT/topk$K/<prompt>/dump: the values of
# tap_names.txt and the indexer's scores and choices for every layer, each prompt in one batch.
# Check: nanochonk-check --ref-dir OUT/topk$K --idx-top-k K --skip-chain
set -euo pipefail
OUT=${1:?usage: make_ref_topk.sh OUT K [model.gguf]}
K=${2:?the top_k to run with}
MODEL=${3:-/mnt/ssd8/models/nemochonk-nano-95b-a7b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${REF_BIN:-/data/builds/nanochonk-ref}
NT=${NT:-12}
KEEP=$(grep -v '^\s*$' "$HERE/tap_names.txt" | paste -sd,),indexer_score,indexer_top_k
T="$OUT/topk$K"
mkdir -p "$T"
cp "$OUT/ref/ids.txt" "$T/"
for f in "$OUT"/ref/prompts_rendered/*.txt; do
  i=$(basename "$f" .txt); D="$T/$i/dump"; mkdir -p "$D"; rm -f "$D"/*.bin "$D"/*.i32 "$D"/*.meta
  REF_PROMPT_FILE="$f" REF_DUMP_DIR="$D" REF_DUMP_KEEP="$KEEP" nice -n 10 "$BIN/eval-callback" -m "$MODEL" \
    -ngl 0 -c 2048 -b 2048 -ub 512 -fa off -t "$NT" -nr --override-kv "nemochonk.attention.indexer.top_k=int:$K" > "$T/$i/evalcb.log" 2>&1
  echo "prompt $i: $(ls "$D" | grep -c -v '\.meta$') dumps, of the indexer $(ls "$D" | grep -c '^indexer_top_k.*[^a]$' || true)"
done
echo done
