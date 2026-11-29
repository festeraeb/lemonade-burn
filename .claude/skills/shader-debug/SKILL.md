---
name: shader-debug
description: Run the shader-debug correctness tools (quant golden decode check, engine-vs-llama.cpp logit diff) on a lemonade-burn engine and model, and report the results. Use when asked to check a quant decoder or GPU shader against ggml, to check an engine's next-token log-probs against llama.cpp, or to run "shader debug" / "golden" / "logit-diff" for Inkling or another GGUF model.
---

# shader-debug

Tool source and design: `tools/shader-debug/README.md`. Upstream doc (how to read results):
`tools/shader-debug/upstream/SHADER_DEBUGGING.md`. Binary: `shader-debug` (crate `lb-shader-debug`).

## Rules (fleet)

- Post on Buzz `#ops` before you use a node (what node, what job, how long) and check for objections:
  `POST http://127.0.0.1:5560/board/message` on the T440 with `{"sender","channel":"ops","kind":"claim","body"}`.
  Post `done` with the results summary when finished. Never touch GPUs another seat is serving on.
- Run everything at `nice -n 10` (builds `nice -n 19`). Do not edit `tools/shader-debug/upstream/`.
- Report numbers only from commands you ran. If a step fails, report the exact error and stop.

## Where things are (Inkling-2-Mini, 2026-11-28)

| What | Where |
|---|---|
| Repo + branch | T440 `/codebase/repos/lemonade-burn`, branch `fable/engine-inkling2-2026-11-28`; build worktree `/data/builds/lb-inkling2-wt`, `CARGO_TARGET_DIR=/data/cargo-target/lb-inkling2` |
| Model | T440 `/mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf` (sha256 `e6427665...3cd3`) |
| llama.cpp reference (CPU, AVX build on c1, -fa off) | T440 `/data/shared/inkling2-ref/` (shared, read-only use): `ids.txt` (5 prompts, 37/70/75/80/1282 tokens, no BOS), `logits.f32` (batch), `logits1.f32` (token by token), `greedy.jsonl`, `tok.jsonl`, `<i>/dump/` |
| Where to run | The T440, CPU only, `nice -n 10`. The fleet runs in low-power standby (c1, c2, c4 asleep): do not wake them. The T440 P100s serve Kolibri (:8150): do not touch GPUs. |

## Build (on the T440)

```bash
cd /data/builds/lb-inkling2-wt && git fetch origin && git checkout --detach origin/fable/engine-inkling2-2026-11-28
export CARGO_TARGET_DIR=/data/cargo-target/lb-inkling2
nice -n 19 cargo test -p lb-shader-debug
nice -n 19 cargo build --release -p lb-shader-debug -j 6
```

## Runs (on the T440, in a scratch dir such as `/data/ori-work/shader-debug-<date>`)

```bash
SD=$CARGO_TARGET_DIR/release/shader-debug; R=/data/shared/inkling2-ref
M=/mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf
mkdir -p out bin && ln -sfn $R/ids.txt out/ids.txt && ln -sfn $R/logits.f32 out/logits.f32 && ln -sfn $SD bin/shader-debug
# 1. Quant decode: every quant type in the model, largest tensor of each, CPU decoder vs ggml port.
nice -n 10 bin/shader-debug golden --gguf $M --blocks 2048 | tee sd-golden.txt
```

Logits: logit-diff is not ported yet. For Inkling use the parity tool, which compares every position against the reference:
```bash
nice -n 10 $CARGO_TARGET_DIR/release/inkling2-check --model $M --ids $R/ids.txt --line 1 --ref-logits $R/logits.f32 --skip-chain | tee sd-logits-1.txt
```

SKIP lines: a type with no reference decoder yet. Add one with the `shader-debug-add-decoder` skill.

Optional live check (c2 is asleep in low-power standby: only with operator OK),
one request at a time: `--ref http://10.44.0.12:8140 --prompt "<rendered chat prompt>"`.

## Reading results

- golden: `PASS` everywhere expected. A `FAIL` line names tensor, type, first bad (block, sub-block, index); the
  per-sub-block bad counts point at the bug (see upstream doc section 1).
- logit-diff: same argmax and |d logprob| under ~0.1 nat is normal noise (llama.cpp rounds activations to Q8 for
  quant dots). A different argmax or whole-nat gaps is a bug. Errors that start only past position 1024 point at
  the sliding window; errors that grow with position at RoPE / the relative-position bias.

## Report (post to Buzz, and paste into the task result)

```
shader-debug Inkling <commit>: golden <n PASS>/<n FAIL>/<n SKIP> (list FAIL/SKIP types);
logit-diff short: argmax <a>/<b>, max |d| <x>, worst position <p>; long: argmax <a>/<b>, max |d| <x> at <p>.
Files: t440:<scratch dir>/sd-*.txt
```
