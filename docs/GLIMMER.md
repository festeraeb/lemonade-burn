# Muse Glimmer (`muse-glimmer`) in lemonade-burn

Crate `crates/lb-glimmer`. State of 2026-12-29: the **CPU reference decoder** is written and proven against llama.cpp.
The **card path is not written yet**; until it is, this crate is the yardstick, not a way to serve the model.

Model used for everything below: Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf (15.7 GB; 52 layers, width 6656, FFN 19968, 32 heads
over 2 key/value heads of 128, 202,048 tokens, all matrices Q4_K).

## The model, as llama.cpp runs it (`src/models/muse-glimmer.cpp`)

```
x  = rms(embedding)                                   no weight, the file's eps (1e-5)
per layer:
  a  = rms(x) * attn_norm
  q, k, v = Wq a, Wk a, Wv a                          4096, 256, 256 values
  q, k = rms_per_head(q) * q_norm, rms_per_head(k) * k_norm
         on a sliding-window layer both are then turned by their position (rotary, base 500000, neighbour pairs)
  h  = each of the 32 heads reads key/value head (head / 16); causal;
       a sliding-window layer sees only the last 2048 positions
  o  = Wo (h * sigmoid(Wgate a))                      the gate comes from the layer's normed input
  y  = x + rms(o, 1e-8) * attn_post_norm
  f  = rms(y) * ffn_norm
  d  = Wdown (silu(Wffn_gate f) * (Wup f))
  x  = y + rms(d, 1e-8) * ffn_post_norm
logits = 20 * tanh(0.196 * Wout (rms(x) * output_norm) / 20)
```

Three layers of four are sliding-window layers (`attention.sliding_window_pattern`); every fourth is global.

Two things that are easy to get wrong:

- **Only the sliding-window layers turn queries and keys by position.** llama.cpp sets `rope_pattern = is_swa` for this model, so
  a global layer compares by content alone. Rotating on the global layers too differs from llama.cpp by up to 0.47 (measured).
- **The two norms after attention and after the FFN use eps 1e-8**, a literal in llama.cpp, not the file's 1e-5.

## Files

| file | what |
|---|---|
| `src/config.rs` | settings from the GGUF |
| `src/weights.rs` | tensor names and shapes, checked at load; matrices stay quantised views of the mapped file |
| `src/math.rs` | rotation, per-head norm, softmax, attention with window and shared key/value heads |
| `src/model.rs` | the forward pass, a function a step; `Cache` (keys and values a layer) |
| `src/tap.rs` | step names: llama.cpp's own `cb()` names |
| `src/text.rs` | tokenizer (`gpt2` with the `inkling2` pre-tokenizer, shared with lb-inkling2) |
| `src/bin/glimmer-check.rs` | the proof against llama.cpp |
| `src/bin/glimmer-run.rs` | greedy text from a prompt on the processor |
| `scripts/glimmer/tap_names.txt` | the steps llama.cpp dumps for the proof |

Shared with lb-inkling2 (one copy): `mm` (matmul with ggml's activation rounding), the row norms, `qmat`/`vecf`, the tokenizer.

## The proof

Reference files (llama.cpp on the processor, flash attention off, tools from `scripts/inkling2/build_ref.sh`):

```
mkdir -p REF/prompts_rendered          # 1.txt, 2.txt, 3.txt: the prompt texts
NT=8 N_GREEDY=24 CTX=2048 TAP_NAMES=scripts/glimmer/tap_names.txt REF_BIN=/data/builds/inkling2-ref \
    bash scripts/inkling2/run_ref.sh REF MODEL.gguf
```

Check (release build; about an hour for the three prompts of 5, 45 and 102 tokens on 12 threads):

```
glimmer-check --model MODEL.gguf --ref-dir REF --isolate --logits --greedy 24 --tok-dir REF/prompts_rendered
```

For the window rule: make a second reference of one prompt with `--override-kv muse-glimmer.attention.sliding_window=int:16`
on eval-callback (see /data/builds/glimmer-ref-20261229/swa16/run.sh) and check it with `--swa 16`.

What each part proves:

- **`--isolate`**: every step of every layer gets llama.cpp's own input and must give llama.cpp's output within 1e-3
  (relative L2). 24 steps a prompt, 52 layers each.
- **chain**: our whole pass against llama.cpp. llama.cpp's processor matmul rounds its input to 8 bits (Q8_K blocks of 256 for
  Q4_K weights). That makes the whole pass touchy: two of OUR OWN runs whose embeddings differ by one part in ten million are
  3e-3 apart after the first layer and 5e-2 after the last. With the rounding off (`LB_INK_ACT_EMU=0`) the same two runs stay
  within 5e-5, so the math is stable and the rounding is the cause. The chain gate is therefore measured in the same run
  (`--wobble`, default 1e-6): after the last layer we may differ from llama.cpp by at most twice what two of our own runs
  differ by, and the top token must be llama.cpp's.
- **`--logits`**: every position's logits against llama.cpp's, fed as one batch and token by token.
- **`--greedy`**: tokens written from each prompt against llama.cpp's.
- **`--tok-dir`**: our tokenizer's ids against llama.cpp's.

### Results of 2026-12-29

Reference: llama.cpp f2a6aa2b6 (the tools in /data/builds/inkling2-ref) on t440's processors. Three prompts of 5, 45 and
102 tokens. Files and logs: /data/builds/glimmer-ref-20261229 (`proof-1-steps-and-chain.log`, `proof-2-tokens-logits-greedy.log`,
`proof-3-window-of-16.log`).

| check | result | limit |
|---|---|---|
| every step alone on llama.cpp's input: 24 steps x 52 layers x 3 prompts | worst 3.9e-6 | 1e-3 |
| tokenizer | the same ids on 3 of 3 prompts, and back to the same text | all |
| whole pass, last layer, last token: ours from llama.cpp / two of our own runs 1e-6 apart at the start | 3.6e-2 / 3.7e-2, 5.5e-2 / 4.9e-2, 4.1e-2 / 4.1e-2 | at most twice our own |
| whole pass, top token of the last position | llama.cpp's on 3 of 3 | all |
| logits of every position, one batch | same top token at 151 of 152; the other one is a position where llama.cpp's two files disagree | all where llama.cpp is sure |
| logits of every position, token by token | same top token at 151 of 152; the same position | all where llama.cpp is sure |
| greedy writing, 24 tokens a prompt | 72 of 72 tokens equal | all, or a near tie |
| the same 102-token prompt with the window set to 16 in both (`--override-kv ...sliding_window=int:16`, `--swa 16`) | 24 steps alone worst 3.5e-6 (attention 1.4e-6); whole pass 4.8e-2 against 5.2e-2 of our own; top token equal | as above |

Size of the logit differences, as the yardstick: row by row, ours from llama.cpp is 1.0e-1 to 2.3e-1 at the worst position (the
first token of a prompt) and 2e-2 to 4e-2 elsewhere. llama.cpp's own two files (one batch against token by token) differ by
1.2e-1 to 1.9e-1 at their worst position and 1.8e-2 to 3.2e-2 at the middle one, and name another top token at 2 of 102
positions of the longest prompt.

`glimmer-run` on t440's processors (12 threads, other jobs running): "The three largest of the Great Lakes by surface area are"
went on with " Lake Superior, Lake Huron, and Lake Michigan. Lake Superior is the largest freshwater lake in the": 20 tokens in
95 s (0.21 a second). It is the yardstick, not the fast path.

## Not done

- **The card path** (`dev.rs`). Needed from `lb-q4-gpu`: the Q4_K matvec and batched products exist (`iq.rs`, `iqgemm.rs`), so do
  the norms, add and SiLU-multiply (`qwen_ops.rs`). Missing and to be written with a test against `math.rs` each: per-head norm
  with rotation, the sigmoid gate, attention over a stored key/value list with 16 heads a key/value head and a window.
  15.7 GB of weights do not fit one 16 GB card beside the cache: plan for two cards from the start (`lb-qwen4`'s layer ranges).
- **The server** (`lb-server` feature) with the file's own chat template (`chat_template.rs` renders it; the template uses a
  `generation` tag and `strftime_now`, not tried yet).
- **Pictures** (the mmproj file) and the DFlash draft model.
- A prompt longer than 2048 tokens against llama.cpp. The window rule itself is proven with a window of 16 (above).
