#!/bin/bash
# Reference run for Inkling on the T440 CPU.
#   bash run_ref.sh <outdir> [model.gguf]
# Needs <PROMPT_DIR>/1.txt .. N.txt: the chat-template-rendered prompts as raw text (chat_fixtures.py render-prompts).
# Env: REF_BIN (default /data/builds/inkling2-ref), NT (threads, default 16), TAP_NAMES (default tap_names.txt next to this script),
#      PROMPT_DIR (default <outdir>/prompts_rendered), N_GREEDY (default 64), CTX (default 4096).
# Writes:
#   <outdir>/ids.txt                      one prompt per line, space-separated ids, no BOS (ref_logits tokf, specials parsed)
#   <outdir>/<i>/dump/<name>-<slot>.bin   eval-callback dumps for the tap list (raw f32; i32 for index tensors), i = 1..N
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
  D="$OUT/$i/dump"; mkdir -p "$D"; rm -f "$D"/*.bin
  N=$(sed -n "${i}p" "$OUT/ids.txt" | wc -w)
  echo "== prompt $i: $N tokens"
  REF_DUMP_DIR="$D" REF_DUMP_KEEP="$KEEP" nice -n 10 "$BIN/eval-callback" -m "$MODEL" -f "$PDIR/$i.txt" \
    -ngl 0 -c "${CTX:-4096}" -b 2048 -ub 512 -fa off -t "$NT" > "$OUT/$i/evalcb.log" 2>&1
  M=$(grep -m1 -o 'number of input tokens = [0-9]*' "$OUT/$i/evalcb.log" | grep -o '[0-9]*$' || true)
  [ "$M" = "$N" ] || echo "WARNING: prompt $i: eval-callback tokenised ${M:-?} tokens, ref_logits $N (BOS difference?)" >&2
  echo "   dumps: $(ls "$D" | wc -l)"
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
