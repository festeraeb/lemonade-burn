# NemoChonk-Nano-95B-A7B (`nemochonk`) on lemonade-burn

## Start the server

Processor only, the slow reference decoder. On cesarops4 (binary on the share of t440, model on the Optane), port 18432:

    cd /mnt/t440/fast/burn-nanochonk-1229
    setsid nohup ./bin/lemonade-burn-server-v2 --model /mnt/optane/weights/nemochonk-nano-95b-a7b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --host 0.0.0.0 --port 18432 --ctx 16384 --threads 40 --model-id nanochonk > server-v2.log 2>&1 < /dev/null &

Build: `cargo build --release -p lb-server --features nanochonk` (from the folder named in `NANOCHONK-HANDOVER.md`). It is not running now.
Measured there on 2026-12-29 (40 threads): reads 2.3 to 2.4 tok/s, writes 2.2 tok/s; what it answered is in `NANOCHONK-HANDOVER.md`. Whether the
llama.cpp server on the same machine was answering somebody at the time was not checked.

Thinking is off unless asked for (`enable_thinking`, `reasoning_effort` low/high/max). Set by the server for this model unless given:
`LB_PROMPT_CACHE_TAIL=4` (a state is kept that many tokens before the prompt's end), `LB_WARMUP=2`.

Branch `cesarops/nanochonk-2026-12-29` (from master 1fdca14), work copy `/data/builds/lb-nanochonk-20261229`.
Reference: llama.cpp tree `/data/builds/llama-glimmer-20261219` (b76274a5e, 2026-12-22), `src/models/nemochonk.cpp`, run on the processor.
Model: `/mnt/ssd8/models/nemochonk-nano-95b-a7b/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (two parts, 53 GB:
experts MXFP4, every other matrix Q8_0, norms and hyper-connection weights F32).

## State (2026-12-29)

| Step | State |
|---|---|
| 1. reference files | done: `scripts/nanochonk/make_ref.sh` (three prompts, 52 tokens; one batch and token by token) |
| 2. crate `lb-nanochonk` | done: processor reference decoder, 14 unit tests |
| 3. `nanochonk-check` | done; every limit holds (numbers below) |
| 4. tokenizer `tekken-num3` | done: 24 of 24 test lines give llama.cpp's ids (`nanochonk-tok`) |
| chat format, server | done on the reference decoder, so slow: `lb-server` feature `nanochonk` (prompts from the file's own template, tool calls, streaming, state kept between turns) |
| faster processor path | UNFINISHED: `src/fast/kern.rs` has the vector products, nothing uses them |
| card path | NOT done. Nothing in `lb-q4-gpu` was touched |
| the indexer beyond 2048 cells | written (`Model::indexer`), NOT compared with llama.cpp: that needs a reference run of more than 2048 tokens |
| draft (MTP) block | not in this file; a file that holds one is refused |

## What the pass is (all of it from nemochonk.cpp and the ggml ops it calls)

* 40 layers, hidden 3072, 3 hyper-connection streams that all start as the token embedding. A sub-layer READS
  `sum_s read[s] * stream_s`, RMS norm, the norm's weight; it WRITES `streams = mix @ streams + write (x) output` (3x3 and 3
  weights a sub-layer). There is no plain residual add. The head is one more read with `output_norm`.
* Mixer of 32 layers: gated delta-net, 24 heads, key 128, value 64. `q` (24x128), 3 keys and 3 values a head come from three
  projections, pass one causal depthwise convolution (kernel 4) and SiLU; q and the keys are L2-normed. A token makes 3 delta
  updates on the state (`decay = exp(softplus(alpha x + dt_b) * a)` on the first only, `beta = sigmoid(..)` for each), and reads
  with q after the third, times `1/sqrt(128)`. Then `* silu(gate x)`, RMS norm of each head, `ssm_norm`, output matrix.
  llama.cpp pads the value to 128 and keeps a 128x128 state; the padded rows stay zero, so 64x128 is kept here.
* Mixer of 8 layers (3, 7, 12, 17, 22, 27, 32, 36): attention, 16 query heads x 256 over ONE key/value head, scale 1/16, no
  position encoding (the delta-net layers carry the order). An indexer (4 heads x 128) limits a token to the 2048 best cells
  once the sequence holds more.
* Feed-forward: none in 8 layers; plain in layers 0, 1, 38, 39 (width 12288); routed experts in 28: sigmoid router on a read
  taken BEFORE the mixer wrote (`hc_moe_read`, `ffn_pre_exp_norm`), bias added to the scores for the choice only, 10 of 512,
  weights divided by their sum and times 3.16. The experts work in a 768-wide latent (`latent_down`, `up` 768 -> 4096, the
  activation, `down`), their weighted sum gets an RMS norm and `latent_up`; one shared full-width expert is added.
* The activation everywhere: `relu(16 * tanh(x / 16))^2`.

## How it is checked

    LLAMA_SRC=/data/builds/llama-glimmer-20261219 bash scripts/inkling2/build_ref.sh /data/builds/nanochonk-ref
    bash scripts/nanochonk/make_ref.sh /data/builds/nanochonk-ref-20261229          # about 40 minutes, one run at a time
    cargo build --release -p lb-nanochonk
    nanochonk-check --model MODEL --ref-dir OUT/ref --ref-dir2 OUT/ref1 --gen 16 --out final.jsonl
    nanochonk-tok MODEL scripts/nanochonk/tok_lines.txt OUT/tok/llama.txt

(The reference of this day lies in `/data/builds/nanochonk-ref-20261229`: `ref`, `ref1`, `tok`, `final.log`, `final.jsonl`.
Its second dump, the values inside the layers, was made by `more_taps.sh` there; `make_ref.sh` makes both in one go.)

`nanochonk-check` runs with llama.cpp's rounding switched on (`Model::round`): the input of every product with a quantised
matrix is rounded to 8 bits a block of 32 as ggml does, and attention's keys and values are rounded to half precision as
its cache holds them. `--no-round` shows what exact f32 products give.

### Result, three prompts, 52 tokens (`final.log`)

| What | Result | Limit |
|---|---|---|
| each layer ALONE on the reference's input (120 layer runs) | 119 within 1e-3, worst 1.09e-3 | 5e-3 |
| ... by kind: delta-net only (24) / with plain feed-forward (12) / with experts (60) / attention with experts (24) | worst 5.3e-5 / 2.1e-4 / 1.09e-3 / 8.8e-4 | |
| the same layers with the reference's activations put in front of their last products (96) | worst 1.75e-4, half under 9.4e-7 | 1e-3 |
| inside a layer, at most one rounded product behind the input: the read / projections / delta-net read / attention output / router scores / expert weights | 0 (bit-equal) / 1.9e-7 / 5.2e-7 / 2.5e-5 / 1.75e-6 / 1.1e-6 | 1e-3 |
| inside a layer, behind two or more: expert `up` / activation / `down` / sum, shared `up` / activation | 2.4e-4 / 5.8e-4 / 7.2e-4 / 7.5e-4, 1.34e-3 / 1.11e-3 | 5e-3 |
| the ten experts chosen, layers alone | the same for 1456 of 1456 (token x layer) | all |
| head on the reference's last streams: norm / logits | 0 (bit-equal) / 4.2e-7 | 1e-3 |
| verdict of the tool | PASS | |

The whole pass on our own numbers has no limit of its own, because llama.cpp does not agree with itself here:

| Whole pass | ours against llama.cpp (one batch) | llama.cpp one batch against llama.cpp token by token |
|---|---|---|
| streams after a layer, worst | 9.5e-2 | 5.5e-2 |
| the same ten experts (token x layer) | 1143 of 1456 | 1290 of 1456 |
| logits, worst relative difference | 4.7e-2 | 6.4e-2 |
| the same best token | 49 of 52 positions | 50 of 52 positions |
| 16 tokens written after each prompt | 16, 16 and 11 equal (43 of 48) | not run |

llama.cpp's two runs are bit-equal up to layer 6 and apart by 1e-3 at layer 8, 1.6e-2 at layer 15, 5e-2 at layer 20 (prompt
1). Ours leaves the reference earlier (6e-6 after layer 0, 5.6e-3 after layer 4) and then grows the same way. The third
prompt's writing leaves the reference at its 12th token, where our lead of the best token over the second is 0.012.

## What was found on the way

1. **NaN from a rounding helper** (`lb-gguf/src/act.rs`, fixed for every model): a block of 32 inputs whose largest value is
   below about 3.7e-37 made `127 / amax` infinite and `0 * inf` a NaN. The squared ReLU produces such blocks. ggml multiplies
   the integer sum by a scale that is zero there; now ours does the same. Unit test added.
2. **The read adds with fused multiply-adds.** Rebuilding the first layer's input for two tokens in numpy with four orders
   of the float operations: only "first product, then one fused multiply-add a term" gave the reference's exact bits
   (3072 of 3072; a sum in f64 gave 83 to 85 %). It matters in the first layer only: its input comes straight from 8-bit
   embeddings and a dozen of its 3072 values lie exactly on a rounding step of the next product. The delta-net's projections
   there went from 2.4e-4 to 1.8e-7 from the reference.
3. **Attention rounds only what the cache holds.** What attention hands on, relative difference to the reference on four
   layers: keys and values rounded to half precision 1.5e-6 to 1.0e-5; queries rounded too 3.2e-5 to 9.6e-5; softmax weights
   rounded too 8.3e-5 to 1.6e-4; nothing rounded 1.9e-4 to 2.2e-4.
4. **The rest is rounding steps.** With the reference's own activations in front of a layer's last products the layer agrees
   to 1.75e-4 at worst; without, to 1.09e-3. After the squared ReLU the largest value of a block is up to 256, so one step of
   the 8-bit rounding is up to 2, and a difference of 1e-7 before it decides which way a value on the edge goes.
5. **The reference tools** (`scripts/inkling2`): `ref_logits` now loads the vocabulary only for `tok`, `tokf`, `detok`, and
   `REF_NO_REPACK=1` / `REF_EVAL_ARGS=-nr` skip the processor repack: with it every start of this model spent about 20
   minutes repacking 52 expert tensors.

## Speed and memory

Not measured as a benchmark. The second whole-pass run of the day (96 tokens with the head each time, 16 threads of t440) took
2 min 27 s with the model's files already in the page cache. The file is mapped; a token touches the ten chosen experts of
28 layers.

## Not done, in the order it would be done

1. A reference run of more than 2048 tokens for the indexer's choice of cells.
2. A usable speed (the server runs the reference decoder), and answers compared with llama.cpp's server.
3. A card path. The device ops for Q8_0 and MXFP4 products exist in `lb-q4-gpu`; the delta-net with three updates a token and
   the hyper-connection write are not there in this form (the Qwen 4 ones differ).
