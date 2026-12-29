# Muse Glimmer (`muse-glimmer`) in lemonade-burn

Crate `crates/lb-glimmer`. State of 2026-12-29: the model runs on two CUDA cards behind the server, with tools, streaming and its own
draft network. It is proven in two steps: the **CPU reference decoder** against llama.cpp, the **cards** against the CPU decoder.
How to start it, every setting, and what a Lemonade seat needs: [GLIMMER-HANDOVER.md](GLIMMER-HANDOVER.md).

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
| `src/dev.rs` | the pass on cards: `Stage` (a range of layers on one card), `Pipe` (one card or several) |
| `src/flash.rs` | the draft model on the processor, the yardstick for the next one |
| `src/flash_dev.rs` | the draft model on the last card |
| `src/bin/glimmer-gpu.rs` | the proofs on cards, and speed (feature `cuda`) |
| `src/bin/glimmer-check.rs` | the proof against llama.cpp |
| `src/bin/glimmer-run.rs` | greedy text from a prompt on the processor |
| `scripts/glimmer/tap_names.txt` | the steps llama.cpp dumps for the proof |

Shared with lb-inkling2 (one copy): `mm` (matmul with ggml's activation rounding), the row norms, `qmat`/`vecf`, the tokenizer.

In `lb-q4-gpu`: `glimmer_ops.rs` (norm and rotation of the heads, the gate, attention, the norms after a block, the draft model's
convolution), `nibbles.rs` (Q4_K times 1 to 4 tokens in half precision), `halves.rs` (float matrices for 1 to 4 tokens),
`iqgemm_half.rs` (batches). In `lb-server`: `glimmer.rs` (the decoder), `glimmer_chat.rs` (prompt, tool calls, what may be written next).

## On the cards

- **Layers in ranges.** 272 MB a layer, 756 MB for the output matrix: two cards from the start. The first card's rows go through main
  memory to the second.
- **Keys and values of every position stay on the card** (f16, 32 MiB a layer at 32,768 tokens), also in the sliding-window layers. The
  window is a mask, not a ring, so a conversation can be cut back to any earlier token and the next request goes on from there.
- **1 to 4 tokens a pass** use `nibbles.rs`; 5 to 16 cost what 16 do (the batch kernels' smallest tile). With 27 layers on a
  P100 and 25 on an RTX 2060 a pass of 1 / 4 / 16 tokens takes 45 / 72 / 262 ms in a short conversation.
- **Attention for up to 16 tokens** goes over the keys in tiles of 128, a workgroup a tile, key/value head and token, and adds the tiles up
  afterwards. Before that a pass of 4 tokens cost 117 to 139 ms in a long conversation; now 82 to 87.
- **Prompts** go in pieces, and both cards work at the same time: while one reads a piece, the other has the one before. Pieces of 64
  for up to 512 new tokens, 128 for up to 3,000, 512 above.

## The draft network

`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` ("DFlash 2", 1.88 GB), 5 layers of the big model's width. It looks at the input of the big model's
layers 2, 14, 26, 38 and 50 for every token read so far, and proposes several next words in one pass. The big model checks them in one pass of
4 tokens, which costs less than two passes of one. The server asks it for 3 words where nothing in the conversation repeats; where something
does, the words are copied from there. Whether a draft pays is worked out from the measured times and from how often it was right.

It shares the big model's word list and output matrix. Two things differ from the big model, and both are easy to miss:

- **Its heads are turned the other way.** Value `i` is paired with `i + 64` (`GGML_ROPE_TYPE_NEOX`, `llama_model_rope_type` in llama.cpp), the
  big model pairs neighbours. With neighbour pairs the drafts still look sensible, and card and processor agree with each other; they are only
  right less often (2.58 tokens a pass instead of 3.47 on the same texts). `flash::paired` puts the rows in an order that makes the pairs
  neighbours, so no kernel had to change.
- **The words' rows go in as they are**, without the norm the big model puts on them.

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

## The proof on the cards

`glimmer-gpu` (feature `cuda`), run on a Tesla P100 (28 layers) and an RTX 2060 (24 layers and the output) unless it says otherwise. The CPU side
runs without ggml's activation rounding and with f16 keys and values, as the cards have them (the program sets both).

| check | command | result | limit |
|---|---|---|---|
| every step of all 52 layers, fed the CPU decoder's input (P100) | `steps` | worst 5.7e-5 | 1e-4 |
| tokens written after llama.cpp's three prompts | `greedy` | 72 of 72 equal; the card's own pick differs at 0 places | all, or a near tie |
| 2,304 tokens, so past the window, against the CPU decoder | `cpu-ref`, `vs-ref` | same best token at 32 of 32 last places; scores 1.7e-3 apart, worst layer 5.3e-3; 6 of 6 tokens written after it | same tokens |
| the same prompt read in batches; the conversation cut back and gone on | `vs-ref` | 7.5e-4; 0 | |
| the draft model against `flash.rs`: the rows it makes of the big model's layers | `flash` | 9.1e-4 | 2e-2 |
| the draft model's words against `flash.rs`, three prompts, 7 words each, read in one piece and in three | `flash` | 21 of 21 the same | all |
| how often its words are right, against llama.cpp with the same file on the same three texts | `flash` | 40 of 57, 40 of 51, 42 of 48; llama.cpp 40 of 57, 41 of 52, 42 of 48 | about the same |
| single tokens against passes of 2, 3, 4 and mixed ones (RTX 2060, 26 layers at a time) | `passes` | scores at most 7e-4 apart, the same best token at 276 of 276 places | 1e-2 |
| the kernels one by one | `cargo test -p lb-q4-gpu --features cuda --test nibbles` (and `halves`), `-p lb-glimmer --features cuda --test dev_ops` | all pass on both cards | |

Not every check was repeated on the last build. The step-by-step check of all 52 layers is from before the attention over tiles, which was
checked by the kernel tests, the 2,304 tokens and the 72 tokens. The 2,304-token check is from before the last change to the draft model's
kernels, one of which it shares with the big model (`gl_post`, by a switch at compile time); the 72 tokens were written again after it.

The limit of the `halves` test is 3e-3 of the terms' size, the one of the `nibbles` test for the same number format. It was 2e-3 at first, a guess,
and one product was 2.3e-3 off on both cards.

### Two texts for one question

A pass over several tokens rounds a little otherwise than a pass over one, and the server picks its passes by the clock. So the same request can
give two texts, where two words are practically equal. Seen with one story: 268 tokens the first time, 275 the second.

The story of 275 tokens was read again with its tokens given (`glimmer-gpu passes`, all layers on the RTX 2060 in two turns): one at a time, in passes
of 4, and in four mixed ways. One token at a time twice gives the same numbers to the bit. Between the ways the scores after a token differ by at most
0.0007 of their size and the distance of the two best tokens by at most 0.024, and the best token is the same at all 276 places. The places where the
two best are closer than 0.06 (natural logarithm; + means the first word is ahead):

| place | words | one at a time | passes of 4 | four mixed ways | CPU decoder | llama.cpp (8-bit rounding) | the server wrote |
|---|---|---|---|---|---|---|---|
| 32 | `One` / `On` | +0.0080 | +0.0017 | +0.0022 to +0.0084 | +0.0064 | +0.006 | `One` |
| 90 | `,` / ` to` | +0.0169 | +0.0105 | +0.0119 to +0.0186 | +0.0185 | +0.103 | `,` |
| 92 | ` boots` / ` lantern` | +0.0015 | +0.0152 | +0.0019 to +0.0084 | +0.0065 | -0.047 | ` lantern` |
| 104 | ` worked` / ` pulled` | +0.0127 | +0.0124 | +0.0109 to +0.0218 | +0.0099 | -0.155 | ` worked` |
| 215 | ` town` / ` sea` | +0.0015 | +0.0073 | +0.0040 to +0.0074 | +0.0097 | -0.474 | ` town` |

By the CPU decoder, which rounds least, the server wrote the best token at 274 of the 275 places. The one exception is place 92, where its word is 0.0065
behind; between two ways of computing such a distance moves by up to 0.024. So the order changed only where it lies within the rounding: a near tie, no
fault. (llama.cpp's run ended at a time limit after place 228. Its processor path rounds the input of every product to 8 bits, which moves scores far
more.)

Not shown: the first of the two texts was not kept, so the very word where they part is not known, and all this holds for the second one. In the server
the first 27 layers ran on the P100, which rounds in its own way.

## Speed

P100 and RTX 2060, five requests at temperature 0, thinking off, prompts of 170 to 190 tokens. The first word came after 0.8 s for the first
request and 0.3 s for the others, which share most of the prompt with the one before:

| tokens a second while writing | prose | code | list | JSON | story | all five |
|---|---|---|---|---|---|---|
| without the draft network (copied drafts only) | 22.9 | 23.4 | 23.5 | 28.3 | 23.1 | **23.7** |
| with it | 30.5 | 39.5 | 34.3 | 39.6 | 27.4 | **33.1** |

A tool call was written at 44 tokens a second after a prompt of 790 tokens.

| new tokens read (the rest reused) | seconds |
|---|---|
| 76 | 0.51 |
| 260 | 1.1 |
| 510 | 1.9 |
| 6,011 (nothing reused) | 17.5 to 20 |
| 19,895 (nothing reused, an older build) | 55 to 60 |

Writing speed after a prompt of 6,000 tokens was not measured with the corrected draft network. For comparison, llama.cpp on other cards of the
same machine, from this fleet's recipe book and not measured again here: 26.4 tokens a second on the T10 and the P100, 33.9 (short) and 37.2
(code) on the T10 and the RTX 2060.

## Not done

- **Pictures** (the mmproj file).
- More than one conversation on the cards: two agents that take turns read their prompts from where the two part.
- Passes of 5 to 15 tokens cost as much as 16 (262 ms against 72 for 4), so more than 3 drafted words hardly pay. A kernel for 5 to 8 tokens would
  change that.
- A prompt longer than 2048 tokens against llama.cpp itself; it was compared with the CPU decoder. The window rule alone is proven against
  llama.cpp with a window of 16 (above).
- One card: 15.7 GB do not fit 16 GB beside the lists. `Pipe` takes any number of cards, but only two have been tried.
- Cards other than the P100 and the RTX 2060; Vulkan.
