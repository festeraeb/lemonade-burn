#!/bin/bash
# Reference run for Inkling on the T440 CPU.
#   bash run_ref.sh <outdir> [model.gguf]
# Needs <PROMPT_DIR>/1.txt .. N.txt: the chat-template-rendered prompts as raw text (chat_fixtures.py render-prompts).
# Env: REF_BIN (default /data/builds/inkling2-ref), NT (threads, default 16), TAP_NAMES (default tap_names.txt next to this script),
#      REF_EVAL_ARGS (more arguments for eval-callback, e.g. "-nr" = no repack at load; with it also set REF_NO_REPACK=1 for ref_logits),
#      PROMPT_DIR (default <outdir>/prompts_rendered), N_GREEDY (default 64), CTX (default 4096).
# Writes:
#   <outdir>/ids.txt                      one prompt per line, space-separated ids, no BOS (ref_logits tokf, specials parsed)
#   <outdir>/<i>/dump/<name>-<slot>.bin  (f32) or .i32 (index tensors) plus .meta sidecars, i = 1..N; fails if a tap has no dump
#   <outdir>/logits.f32, logits1.f32      [n_tokens_total][n_vocab] LE f32 (batch / token-by-token), prompts concatenated
#   <outdir>/greedy.jsonl                 {"prompt": i, "ids": [...], "gen": [...]} per prompt
set -euo pipefail
OUT=${1:?usage: run_ref.sh <outdir> [model.gguf]}
MODEL=${2:-/mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf}
BIN=${REF_BIN:-/data/builds/inkling2-ref}
NT=${NT:-16}
NG=${N_GREEDY:-64}
HERE=$(cd "$(dirname "$0")" && pwd)
TAPS=${TAP_NAMES:-$HERE/tap_names.txt}
PDIR=${PROMPT_DIR:-$OUT/prompts_rendered}
mkdir -p "$OUT"
[ -s "$TAPS" ] || { echo "missing tap list $TAPS" >&2; exit 1; }
NP=$(ls "$PDIR"/*.txt 2>/dev/null | wc -l)
[ "$NP" -gt 0 ] || { echo "no rendered prompts in $PDIR" >&2; exit 1; }
export NT
KEEP=$(grep -v '^\s*$' "$TAPS" | paste -sd,)

echo "== tokenise"
: > "$OUT/ids.txt"
for i in $(seq 1 "$NP"); do
  "$BIN/ref_logits" "$MODEL" tokf "$PDIR/$i.txt" "$OUT/ids.$i.tmp"
  cat "$OUT/ids.$i.tmp" >> "$OUT/ids.txt"; rm -f "$OUT/ids.$i.tmp"
done

for i in $(seq 1 "$NP"); do
  D="$OUT/$i/dump"; mkdir -p "$D"; rm -f "$D"/*.bin "$D"/*.i32 "$D"/*.meta
  N=$(sed -n "${i}p" "$OUT/ids.txt" | wc -w)
  echo "== prompt $i: $N tokens"
  # REF_PROMPT_FILE makes evalcb read the file verbatim and tokenise exactly like ref_logits tokf (no BOS, specials parsed)
  REF_PROMPT_FILE="$PDIR/$i.txt" REF_DUMP_DIR="$D" REF_DUMP_KEEP="$KEEP" nice -n 10 "$BIN/eval-callback" -m "$MODEL" \
    -ngl 0 -c "${CTX:-4096}" -b 2048 -ub 512 -fa off -t "$NT" ${REF_EVAL_ARGS:-} > "$OUT/$i/evalcb.log" 2>&1
  M=$(grep -m1 -o 'number of input tokens = [0-9]*' "$OUT/$i/evalcb.log" | grep -o '[0-9]*$' || true)
  [ "$M" = "$N" ] || { echo "FATAL: prompt $i: eval-callback tokenised ${M:-?} tokens, ref_logits $N" >&2; exit 1; }
  if grep -q 'evalcb: SKIPPED' "$OUT/$i/evalcb.log"; then
    echo "FATAL: prompt $i: evalcb skipped wanted tensors:" >&2; grep 'evalcb: SKIPPED' "$OUT/$i/evalcb.log" | head -20 >&2; exit 1
  fi
  MISSING=""
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    if ! { compgen -G "$D/$name.bin" || compgen -G "$D/$name.i32" || compgen -G "$D/$name-*.bin" || compgen -G "$D/$name-*.i32"; } >/dev/null; then MISSING="$MISSING $name"; fi
  done < <(grep -v '^\s*$' "$TAPS")
  [ -z "$MISSING" ] || { echo "FATAL: prompt $i: no dump for tap names:$MISSING" >&2; exit 1; }
  echo "   dumps: $(ls "$D" | grep -c -v '\.meta$')"
done

echo "== logits (batch)";           nice -n 10 "$BIN/ref_logits" "$MODEL" logits  "$OUT/ids.txt" "$OUT/logits.f32"
echo "== logits (token by token)";  nice -n 10 "$BIN/ref_logits" "$MODEL" logits1 "$OUT/ids.txt" "$OUT/logits1.f32"
echo "== greedy $NG"
nice -n 10 "$BIN/ref_logits" "$MODEL" greedy "$OUT/ids.txt" "$OUT/greedy.txt" "$NG"
python3 - "$OUT" <<'PY'
import json, sys
out = sys.argv[1]
with open(out + "/greedy.jsonl", "w") as f:
    for n, line in enumerate(open(out + "/greedy.txt"), 1):
        a, b = line.split("|")
        f.write(json.dumps({"prompt": n, "ids": list(map(int, a.split())), "gen": list(map(int, b.split()))}) + "\n")
PY
echo "done"
