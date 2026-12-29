#!/bin/bash
# llama.cpp reference files for NemoChonk on the processor, for crates/lb-nanochonk (nanochonk-check, nanochonk-tok).
#   bash scripts/nanochonk/make_ref.sh OUT [MODEL-00001-of-0000N.gguf]
# Needs the reference tools built against a llama.cpp tree that knows `nemochonk`:
#   LLAMA_SRC=/data/builds/llama-glimmer-20261219 bash scripts/inkling2/build_ref.sh /data/builds/nanochonk-ref
# Env: REF_BIN (default /data/builds/nanochonk-ref), NT (threads, default 12), N_GREEDY (default 16).
# Writes:
#   OUT/ref   the three prompts of scripts/nanochonk/prompts, each in ONE batch: the values of tap_names.txt for every
#             layer, logits.f32 (one batch), logits1.f32 (token by token), greedy.jsonl
#   OUT/ref1  the same prompts token by token (-ub 1): the streams after every layer and the chosen experts.
#             ref against ref1 is how far llama.cpp is from itself.
#   OUT/tok   llama.cpp's ids of scripts/nanochonk/tok_lines.txt
# The weights are loaded without the processor repack (-nr / REF_NO_REPACK=1): with it every start spends about 20
# minutes repacking the experts. One run at a time: the file is 53 GB and is mapped, not copied.
set -euo pipefail
OUT=${1:?usage: make_ref.sh OUT [model.gguf]}
MODEL=${2:-/mnt/ssd8/models/nemochonk-nano-95b-a7b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}
HERE=$(cd "$(dirname "$0")" && pwd)
export REF_BIN=${REF_BIN:-/data/builds/nanochonk-ref} NT=${NT:-12} CTX=2048 N_GREEDY=${N_GREEDY:-16}
export TAP_NAMES=$HERE/tap_names.txt REF_NO_REPACK=1 REF_EVAL_ARGS=-nr
mkdir -p "$OUT/ref/prompts_rendered" "$OUT/ref1" "$OUT/tok"
cp "$HERE"/prompts/*.txt "$OUT/ref/prompts_rendered/"
bash "$HERE/../inkling2/run_ref.sh" "$OUT/ref" "$MODEL"
cp "$OUT/ref/ids.txt" "$OUT/ref1/"
for f in "$OUT"/ref/prompts_rendered/*.txt; do
  i=$(basename "$f" .txt); D="$OUT/ref1/$i/dump"; mkdir -p "$D"; rm -f "$D"/*.bin "$D"/*.i32 "$D"/*.meta
  REF_PROMPT_FILE="$f" REF_DUMP_DIR="$D" REF_DUMP_KEEP="attn_norm,l_out,ffn_moe_topk,result_norm,result_output" nice -n 10 "$REF_BIN/eval-callback" -m "$MODEL" \
    -ngl 0 -c "$CTX" -b 2048 -ub 1 -fa off -t "$NT" -nr > "$OUT/ref1/$i/evalcb.log" 2>&1
  echo "token by token, prompt $i: $(ls "$D" | grep -c -v '\.meta$') dumps"
done
"$REF_BIN/ref_logits" "$MODEL" tok "$HERE/tok_lines.txt" "$OUT/tok/llama.txt" 2>/dev/null
echo "ids of $(wc -l < "$OUT/tok/llama.txt") lines"
echo done
