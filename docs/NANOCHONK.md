# NemoChonk-Nano-95B-A7B (`nemochonk`) on lemonade-burn

## Start the server

On cards, routed experts in tiers (cards, RAM, the weight file). On cesarops4, binary on the share of t440, model on the Optane, port 18432:

    cd /home/cesarops/nanochonk-tiers-1229 && ./serve.sh        # stop: kill $(cat server.pid)

which is

    LB_NC_CARDS=discrete:2,discrete:1 LB_NC_CARD_MB=14500,10500 LB_NC_RAM_MB=8000 LB_NC_COUNTS=long600.use.txt RAYON_NUM_THREADS=24 \
    lemonade-burn-server --model .../NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --host 0.0.0.0 --port 18432 --ctx 16384 --threads 24 --model-id nanochonk

Build: `cargo build --release -p lb-server --features nanochonk-vulkan` (`nanochonk-cuda` for NVIDIA cards; `nanochonk` alone = processors only).
Without `LB_NC_CARDS` the server runs the processor reference decoder (2.2 to 2.4 tok/s on 40 threads of cesarops4). It is a test server: not
a seat, not in the fleet manifest (the seat: section "Second build of 29 December"). The knobs, the measurements and what is open: section "On cards" below.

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
| chat format, server | done: `lb-server` feature `nanochonk` (prompts from the file's own template, tool calls, streaming, state kept between turns); on cards with `nanochonk-vulkan` / `nanochonk-cuda` |
| faster processor path | partly: `src/fast/kern.rs` (vector products; its AVX-512 code first ran on cesarops4, tests pass) and `src/fast/host.rs` (stream reads and writes, delta-net between its products, router choice, one expert) are what the card path runs on the processor. A processor-only pass on them is not written |
| card path | done on AMD cards (Vulkan), equal to the processor decoder: section "On cards". On an NVIDIA card only the kernels ran (Quadro P1000), not the model |
| the indexer's choice of cells | compared with llama.cpp with the limit set to 8 cells on both sides (`scripts/nanochonk/make_ref_topk.sh`, `nanochonk-check --idx-top-k 8`): the 8 attention layers alone on llama.cpp's input, three prompts of 12 to 22 tokens, 7e-6 to 6.3e-4, the same as without the indexer; all 120 layer runs within 1e-3 (`proof-indexer-topk8.log`). With 7 cells on our side the same check fails (attention output off by 1.7e-2 to 2.2e-2). At the file's own size (2,048 of more cells) there is no step-by-step reference; a text of 2,628 tokens gives the same first 34 characters as llama.cpp's server and then other words with the same content (`long_check.py`), and a mission conversation of about 10,000 tokens ran to its end on our server |
| draft (MTP) block | runs from a file of its own (`LB_NC_DRAFT`, `--draft`): section "Drafts" |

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

## On cards (2026-12-29, branch `cesarops/nanochonk-tiers-2026-12-29`)

Operator's order: "use the recipe that gives hot experts in vram then ram optane ssd", and "use the optimised kernels we built; if we dont
have one continue to optimise for amd and nvidia". Code: `crates/lb-nanochonk/src/dev.rs` (the engine), `tiers.rs` (who lives where),
`fast/host.rs` (the processor's part), `crates/lb-q4-gpu/src/mxmv.rs` and `nanochonk_ops.rs` (new kernels), tool `nanochonk-gpu`.

### How a token runs

A layer is ONE trip to its card (`DevEngine::run`; 41 trips a token on one card, 42 on two):

1. the card makes the mixer's output product, then the read of the streams after that write. A read is a weighted sum of the three streams and
   a write adds a multiple of an update to each, so every read is `base + c1*u + c2*f + c3*wide`: the host works out `base` and the
   coefficients from the streams it has, the card adds the updates it has just made (`nanochonk_ops::affine_norm`, with the RMS norm);
2. the feed-forward: shared expert (or the plain one) with its activation on the card (`relu_sqr`); the picked experts that sit on the card
   as one routed launch each way (`mxmv`), their weighted sum with what the processor already summed of the others (`wsum_norm`), the
   product that widens it;
3. the NEXT layer: its mixer's products on its input (six matrices stored as one = one launch), its router's scores with the narrow input,
   and, for a delta-net layer, the delta-net itself (`nanochonk_ops::DeltaNet`: convolution, unit keys, the state's three updates and its
   read, the heads' norm). The delta-net's state lives on the card;
4. the host reads the two updates and the router's scores, moves its copy of the streams on and picks the experts (`host::route`). Attention
   layers run their mixer on the processor (cache, indexer, softmax); picked experts that no card holds are done on the processor
   (`host::expert_one`, one a thread).

A prompt is read in blocks (`--block`, `LB_NC_BLOCK`, default 64): all tokens of a block go through a layer in the same trip, each launch
does its work for all of them (`DevEngine::queue_block`), so a dense matrix is read and unpacked once for the block. The picked experts lie
behind each other whatever their number a token. A card has one block of a set in work, and the next block enters when the first card is free, so two
cards work on two blocks. Two such sets take turns (`DevEngine::run`; `LB_NC_OVERLAP=0`: one set): while the cards make the trip of one, the
processor prepares the other's (the experts no card holds, attention, the reads). A trip is sent only after the one before it has landed, so
the sets share all buffers but the delta-net's output, which waits on the card for the block's next trip. The delta-net's steps stay in order inside their launch; attention adds all keys first and lets every token see the
cells up to its own. A single token, or a delta-net on the processor: as below.

With `--block 0` the tokens are in flight one by one: each is one stage (a layer, or a card's entry) behind the one before it, and a step is
one trip to each card with every token's work, oldest token first (`--pipe`, `LB_NC_PIPE`, default 64; 1 = one token after the other). A
layer has working buffers of its own, the host-facing buffers are cut in parts a token.

A card builds a kernel when it is first used: 2 s for those of a written token on two MI25s. `Model::warm_up` does that at the start (6 s,
the server always, `nanochonk-gpu` unless `--cold-start`); its picks do not enter the counts.

A kept state (the server's checkpoints) must hold the delta-net's state too: `Model::sync_state` fetches it from the cards (31 MB), and the
engine keeps aside the state of a sequence that has to make room before anyone fetched it. `nanochonk-gpu --check-state` goes back to a
kept state and must write the same tokens again.

Other forms, the same numbers: `--delta-host` (`LB_NC_DELTA_HOST=1`) keeps the delta-net on the processor; `--trips` (`LB_NC_TRIPS=1`) runs
product by product (145 trips a token).

### Tiers

`tiers::plan_at`: every routed expert is 3.34 MB; the most picked go first. A layer's experts go on the card that runs the layer until that
card's budget is full, then into RAM (a copy of their own) until its budget is full; the rest stays in the weight file and is used straight
from the mapping (what the page cache holds costs no copy). `--direct` reads the file tier past the page cache, `--disk-dir D` from the same
file names in another folder. "Most picked" comes from a counts file (`layer expert count`, the form of `lb-pack`): any run writes one with
`--count-out`; the server adds its own picks to the counts it started with and writes them every 512 tokens when `LB_NC_COUNT_OUT` names a
file (written, not yet run in the server). Layers are shared out among the cards in runs, by the budgets or by `--split`.

**Another machine's RAM** (`far.rs`; `LB_NC_FAR=rdma://10.0.10.61:7412`, `--far`): experts that are neither on a card nor in RAM are computed by
a second machine out of its own memory, each expert's rows on the socket whose memory they lie in. 768 numbers go out, 768 come back.

    # which experts: any run with the wanted --card-mb, --expert-mb, --ram-mb and counts writes the list
    nanochonk-gpu ... --ram-mb 8000 --file-list hold.txt
    # on the second machine, with the same weight file (needs memory for the list, 3.34 MB an expert)
    lb-expert-host --model M-00001-of-00002.gguf --hold @hold.txt --name t440 --backend near --threads 16 \
        --listen tcp://10.0.10.61:7411 --listen rdma://10.0.10.61:7412 --wait spin:500
    # then the model again, with --far rdma://10.0.10.61:7412 (server: LB_NC_FAR=...)

`rdma://` needs the feature `rdma` (`nanochonk-rdma` in the server), `tcp://` does not. The requests leave first, this machine's own experts are
computed meanwhile. An answer later than `LB_NC_FAR_MS` (50) is dropped with its connection and the weight file is used; the connection is
made again in the background after 5 s, doubling up to 5 minutes. The sums follow the router's order, so the source of an expert changes no
answer. Product by product (`--trips`) uses the file only.

### Kernels (per card through `lb-card-profile`: environment > profile > default)

| Knob | What | Measured |
|---|---|---|
| `LB_MXMV_LANES_SHORT` / `_LONG` | units a row in the new MXFP4 kernel `mxmv` (rows of up to 1024 values / longer). Split layout: exponent bytes and nibbles in separate aligned buffers, as large as the file | 10 picked experts, generic `fp4::qmv_multi` -> `mxmv`: MI25 `up` 196 -> 77 us (4 lanes), `down` 289 -> 197 us (8); RX 6700 XT 174 -> 55 (4), 204 -> 85 (4); Quadro P1000 (CUDA) 5488 -> 1155 (2), 5093 -> 1233 (2). All within 6.7e-8 of `lb_gguf` (`tests/mxmv.rs`) |
| `LB_MXMV_SUB` | `mxmv` reads a code as the bits of a small float (needs f32 subnormals: CUDA) | P1000: 5 to 12 % at 2 lanes; on in the sm_61 profile |
| `LB_Q8MV_LANES` | Q8_0 matrices through `q8mv` with that many lanes; 0 = the generic `iq` kernel | P1000 (CUDA): `q8mv` 4 lanes 14 to 16 GB/s, `iq` 7 to 9. MI25 and RX 6700 XT: no clear winner alone, and in the model 63.6 against 67.5 ms a token waiting, within the run-to-run spread. Default: 4 on CUDA, 0 elsewhere |
| `LB_NC_DELTA_LANES` | units a row of a head's state in the delta-net's update | a step of the model's size (24 heads x 64 x 128), 1 unit a row -> the best: MI25 456 -> 63 us (64; 32: 65), RX 6700 XT 508 -> 62 us (32), P1000 (CUDA) 1472 -> 295 us (16). Default 32; 16 in the sm_61 profile. The delta-net on the processor took 0.4 ms a layer |

`nanochonk-gpu --self-check` compares the card kernels with the processor's row kernels on real rows of the file: worst 3.9e-7 on both AMD cards.

### Measured on cesarops4 (MI25 da:00 = `discrete:2`, RX 6700 XT = `discrete:1`; 24 processor threads; quiet machine unless said)

Every row but the last three is equal to the processor decoder with exact products (`--expect`): the same written tokens, logits after the
prompt 7e-7 to 2e-6 apart.

| Run | Read | Wrote |
|---|---|---|
| processor alone, exact products (`--cpu`): the yardstick | 1.5 tok/s | 1.3 tok/s |
| MI25 alone, product by product (another job on the machine) | | 4.0 tok/s |
| MI25 alone, a layer a trip, delta-net on the processor, prompt of 22 tokens with its own counts (96 % of look-ups on the card) | | 14.1 to 15.4 tok/s |
| the same with the delta-net on the card | | 16.7 to 17.0 tok/s |
| RX 6700 XT alone, delta-net on the processor | | 13.2 tok/s |
| both cards, unseen text of 200 tokens + 32 written, counts of 600 other tokens, one token after the other | 9.6 tok/s | 10.2 tok/s |
| the same, prompt in flight | 22.4 to 23.8 tok/s | 10.1 tok/s |
| both cards, 600 tokens (those the counts come from) + 16 written, prompt in flight / one after the other | 33.4 / 11.7 tok/s | 10.6 / 9.3 tok/s |
| the file tier read past the page cache (`--direct`, older build, one token after the other) | 8.5 tok/s | 8.5 tok/s; Optane 1.2 GB/s (the readers' time added up) |
| server: tool conversation of `tool_check.py` (100 + 28 prompt tokens): right answers, turn 2 read 32 of 128 tokens | 28.8 and 23.1 tok/s | 9.2 to 9.6 tok/s |
| server: one text of 2,628 tokens + 64 written; the same text as the older build wrote | 32.0 tok/s (the older build: 10.8) | 8.6 tok/s |
| server, older build (one token after the other): a mission of session 8340eb59, a drift case through 13 tools, 10 of 10 steps, report accepted, conversation up to about 10,000 tokens | 7.8 to 10 tok/s | 5.9 to 8.1 tok/s |
| llama.cpp seat on the third card (MI25 3d:00 at 110 W, experts on the processors), same questions | 146 to 167 tok/s (2,628 tokens, in batches) | 19.2 to 21.1 tok/s |

Look-ups in the unseen-text runs: cards 82.1 % (they hold 6,476 of 14,336 experts), RAM 9.9 % (2,509), file 8.0 % (5,351).

Where the time goes (`LB_NC_TIMES=1`):
- a written token, MI25 alone: 40 ms waiting for the 41 trips, 7 ms queueing their launches, 5 ms experts of the RAM tier, 3 ms the reads'
  bases, 2 ms attention, 1 ms routers. On unseen text the experts no card holds cost 28 to 33 ms a token: a layer's two or three wait for
  memory one layer at a time;
- a token read in flight, both cards, 600 tokens: 16 ms queueing the 574 launches of a step on the processor (27 us each), 9 ms more
  waiting for the cards, 3 ms the experts no card holds (all tokens' at once), 1.4 ms the reads' bases, attention beside them. The cards
  are done soon after the last launch is queued: the processor's time to queue launches is what limits reading. Queueing the two cards from
  two threads made it worse (37.9 against 16.1 ms a step).

### Second build of 29 December (f177e91): the seat on both MI25s of cesarops4

Seat `nanochonk-burn-mi25x2-3d`, through Lemonade (`cesaropsserver/config/run-recipes.json`, recipe `nanochonk-burn-mi25x2`): 11,000 MB of the
most picked experts on each card, all the others in RAM (`LB_NC_RAM_MB=26000`), nothing computed from the file. `LB_THINKING=on`: without
thinking it answered 30 of the pool's 44 questions right, where the llama.cpp seat (which thinks) had 44.

- **The quick way** (`dev.rs`, `struct Quick`; Vulkan, cards whose whole memory the processor can reach): the inputs are written straight into
  the card's memory, launches go out eight at a time, the card writes its results into host memory (`nanochonk_ops::tell`) and then a seal word
  (`seal`), which the host watches. The driver queue's fence cost about 0.7 ms a trip. `LB_NC_QUICK=0` turns it off; HIP and CUDA use the queue.
- **The RAM bank** (`lb-expert-host/src/bank.rs`): an expert is cut by hidden units, 128 at a time (their rows of `up`, their columns of
  `down`), each piece in the memory of the processor whose threads compute it. Cut by rows, all threads read the freshly written hidden vector
  at once and waited for it. One expert on cesarops4 with 24 threads: 500 to 970 us before, 97 after. Same bits for any number of threads.
- **HIP** (`nanochonk-hip`, `LB_NC_RUNTIME=hip`) runs the same kernels; slower than the quick way, faster than Vulkan through the queue was at first.

Both cards, 200 tokens of unseen text + 32 written, counts of 600 other tokens, RAM 26,000 MB, all equal to the processor yardstick
(logits 1.69e-6, 32 of 32 tokens):

| Run | Read | Wrote |
|---|---|---|
| HIP, the build before (9a3caa7 with the new bank) | 25.7 tok/s | 16.4 tok/s |
| Vulkan through the queue | 23.6 to 24.9 | 16.9 to 17.9 |
| Vulkan, the quick way | 22.9 to 26.0 | 20.1 to 20.6 |
| HIP, this build | 23.7 | 18.6 |
| the seat through Lemonade, short question, ten speech programs on 30 other cores | 29.4 | 18.1 to 18.3 |
| the seat, a text of 2,640 tokens, the same company | 19.9 | 11.3, asked again 13.9 |

A written token (quick way): 34 ms waiting for 42 trips, 3.4 queueing, 7.3 experts from RAM, 4 attention on the processor, 1.5 streams. After
a long text the attention on the processor grows. Giving Lemonade precedence over the background jobs (CPUWeight) changed nothing.

### The second machine's RAM against the Optane (29 December, f7b9f5e, seat stopped)

cesarops4 with both MI25s (11,000 MB of experts each), t440 (2 sockets, 16 threads, nice -10, at load 20 to 40 from other work) over 25 Gbit/s.
200 tokens read, 32 written; 6.9 % of the look-ups fall to the tier in question. All answers equal the processor yardstick (1.69e-6, 32 of 32).

| the experts behind the cards | read, tok/s | written, tok/s |
|---|---|---|
| all in cesarops4's RAM | 23.1, 23.8 | 20.1, 19.3 |
| 8,000 MB in RAM, the rest in t440's RAM, RDMA | 23.9, 24.9 | 19.1, 19.2 |
| the same over TCP | 24.8 | 20.5 |
| 8,000 MB in RAM, the rest on the Optane (`--direct`) | 17.0, 17.1 | 12.2, 11.6 |
| the same from the mapped file while the page cache holds it: that is RAM again | 24.1 | 19.0 |

One layer's visit (`lb-far-bench`, microseconds, median; RAM here: 200 visits, the others 60):

| experts | 1 | 2 | 3 | 5 | 10 |
|---|---|---|---|---|---|
| RAM here | 139 | 231 | 316 | 507 | 1026 |
| t440's RAM, computed there, RDMA | 134 | 265 | 363 | 520 | 963 |
| the same over TCP | 174 | 291 | 405 | 607 | 5702 |
| Optane, computed here | 1082 | 2031 | 2924 | 5084 | 9548 |
| t440's weights fetched over RDMA, computed here | 2751 | 5430 | 8262 | 13715 | 27086 |

* The far machine is as good as RAM here at the median. One visit in ten took 5 to 12 ms (RDMA) because t440 was busy with other work.
* Fetching weights is worse than the Optane: the work has to go to the memory, not the memory to the work.
* The far host stopped in the middle of a run: 16 experts came too late, the rest came from the file, the text stayed the same.
* With 60 visits a value `lb-far-bench` gives 2.6 to 8 ms for 1 to 5 experts in RAM here, with 200 visits the values above. The first second
  or so after its bank is filled is slow; why is not known. The engine does not show it (0.32 ms a visit of two experts).
* cesarops4 has room for all of Nano Chonk's experts, so its seat does not need this. It is for a model larger than one machine's RAM.

### Reading in blocks (29 December, night)

Both MI25s of cesarops4, seat stopped, everything as in the tables above (200 tokens of unseen text + 32 written), after the warm-up:

| Tokens a block | Read, tok/s | Wrote, tok/s | Logits against the processor yardstick |
|---|---|---|---|
| 0 (one by one, in flight) | 36.2, 35.1 | 19.5, 18.3 | 1.69e-6 |
| 16 | 69.6 | 19.8 | 1.16e-6 |
| 32 | 77.1 | 18.9 | 1.18e-6 |
| 64 | 85.5, 84.4, 85.3 | 20.4, 20.0, 18.9 | 1.18e-6 |
| 128 | 81.7 | 19.1 | 1.36e-6 |

All wrote the yardstick's 32 tokens. (Without the warm-up the same prompt read at 22.6 to 23.9 and 51.4 to 54.0: the older tables hold the
building of the kernels.) A text of 2,628 tokens: 86.9 against 33.3.

Long texts: at 600 and 1,200 tokens blocks are as near to the old way (1e-6) as the old way with the delta-net on the processor is. From 2,000 tokens
on the logits differ by 2e-3 to 5e-3 because a few expert picks fall the other way (11 of 617,120 at 2,200 tokens); there blocks and the
delta-net on the processor made the same picks and gave the same difference, so it is a tie decided by rounding. The written tokens were equal.

Two sets of blocks taking turns (the build after; blocks of 64, the same tokens and the same expert picks as with one set):

| | One set | Two sets |
|---|---|---|
| 200 tokens, unseen text | 86.3 tok/s | 111.6, 111.9, 113.6 (blocks of 32: 110.8) |
| 2,628 tokens | 92.0 tok/s | 141.6 |

Writing is not touched by it (19.6 to 20.8; one run gave 15.1, not explained, not seen again).

A token in a block of 64, one set (11.7 ms): 5.9 waiting for the cards, 4.3 experts from RAM, 0.5 each for attention, queueing and the streams.

### Drafts (30 December)

`mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3.5 GB, ggml-org) holds the model's own draft block: one more layer (attention and 512 routed
experts, no hyper-connections) that takes a token and what the trunk's head read of the token before, and guesses the token after. It is kept
as layer 40 of the model with ports that read and write one stream (`weights.rs`, `Draft`), on the last card; its experts go into the same
tiers by the same counts. `Model::draft` guesses, `Model::check` runs a token and its guesses in one pass with the logits after each,
`Model::take_back` forgets those that were wrong: before a checking pass every delta-net layer keeps its window, its state and its products on
the card and goes over the tokens that stay once more; attention cuts its cells.

The server (`LB_NC_DRAFT=FILE`; `LB_NC_DRAFT=0`: no drafts of any kind) checks what a reply repeats from the context, and asks the block where
nothing repeats, up to `LB_NC_DRAFTS` (4) words. How many are guessed and checked follows from measured times (`lb_qwen4::draft`). A reply is
drawn from the same logits as without drafts, up to rounding.

Both MI25s, 200 tokens of unseen text read, then written with and without drafts from the same state (`nanochonk-gpu --draft F --drafts 3`):

| | Without | With | The same tokens |
|---|---|---|---|
| 32 tokens, always three guesses | 18.67 tok/s | 16.63 | 32 of 32 (and the processor yardstick's) |
| 128 tokens, guesses while all are right with 0.3 | 18.94 | 20.93 | 128 of 128 |
| 160 tokens, 0.5, own hot experts on the card, guesses from a quarter of the vocabulary | 18.71 | 24.40 | 160 of 160 |

The first guess was right 50 of 63 times, the second 30 of 38, the third 17 of 22. A round of guesses took 15.9 ms before the last step and
8.4 after it: the head over all 262,144 words is most of a guess, and a guess need not be exact (`LB_NC_DRAFT_VOCAB`). (One text, and
the written part repeats itself: other texts give other numbers.)

A text of 2,628 tokens, 96 written, by hand with the hot list of 600 tokens: 10.79 tok/s with drafts, 10.74 without, 96 of 96 the same: no gain
there. The first guess was right 29 of 50 times, and a checking pass of 2 tokens took 126 ms (72 after the short text). The seat (engine 63b7c71, hot
list of 129,689 tokens, through Lemonade) wrote 20.5 and 21.4 after a text of 2,640 tokens, 14.0 and 14.4 with the build before, and 27.1 and 22.7
on two short questions (19.6 and 19.9). Why the hand run is so much slower was not looked into; the hot list is one difference. The seat's
exam: 44 of 44. The kernel tests `mxmv`, `nanochonk_ops` and `several_tokens` pass on a Quadro P1000 (CUDA).

A pass of a few tokens took as long as one of sixteen, because the tiled product works in tiles of at least 16. `few.rs` picks a kernel for
2 to 8 tokens by the matrix (`--few-check` measures all of them against the processor, all within 2e-5; `LB_NC_FEW=0`: tiles):

| Tokens in a pass | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|
| tiles, ms | 52.2 | 175.3 | 191.1 | 206.2 | 228.4 | 250.0 |
| `few`, ms | 51.2 | 68.3 | 84.9 | 102.1 | 144.2 | 162.1 |

The indexer's choice of 2,048 cells sorted all cells of the text in 8 layers a token; it now only separates the best ones.

### Two engines on one copy of the experts, and faster reading (30 December)

One engine for each MI25, each with its own hot experts, context and answers; the other experts lie in RAM once.

* `LB_NC_SHARE=FILE` (`--share`): the first engine puts ALL experts into memory it shares (47.9 GB, in the memory of the processor that computes
  them) and says so in FILE; the next ones map it, read-only. It goes with the last engine. Another model, draft file or set of processors
  under the same name is refused. Same user for all; `LB_NC_RAM_MB` does not count then.
* `LB_NC_BLOCK=256`: with more tokens in a block more of them want the same expert. A task now takes one expert's rows out of memory and unpacks
  them once for up to 32 tokens (`Bank::run`, `kern::rows_mul_at`); before, every token unpacked them again.
* The two sets of blocks have buffers of their own for what is sent and read, so a block's trip is queued behind the other's and the card has no
  pause between them.
* `LB_THINK_MAX=N` (every model with a thought the server can end: Qwen 3.x, Qwen 4, Inkling 2, Mistral): a thought of N tokens is ended with a
  short sentence and the answer begins; a quarter of `max_tokens` is always kept for the answer. A request sets its own with `reasoning_budget`
  (-1: no limit). `LB_NC_TRACE=1`: a line for every trip of a block.

One MI25 (da:00), 20 threads, a text of 2,628 tokens, no drafts, by hand; tokens a second read / written after it:

| experts on the card | block | before (201c36d) | now |
|---|---|---|---|
| 3,400 MB (8.9 GB of the card in use) | 128 | | 118.5 / 17.8 |
| 3,400 MB | 256 | 77.4 / 16.9 | 135.4 / 16.9 |
| 3,400 MB | 512 | | 141.4 / 16.7 |
| 6,000 MB (11.3 GB in use) | 256 | | 143.6 / 18.1 |

The written tokens were the same in every one of these runs. Experts in RAM: 10.6 -> 4.9 ms a token read (one build, old and new code in turns).

Two servers at once, with drafts, 20 threads each, four questions of 200 tokens, both busy:

| experts on each card | together, before | together, now | one alone, now | a text of 3,161 tokens read |
|---|---|---|---|---|
| 3,400 MB | 27.5 | 35.4 | 21.1 to 23.4 | 120.7 (before 56.6) |

Both servers give the same answer to a question, alone and with both busy. The "before" run had other programs on the processors for part of the
time; such programs (30 threads, nice 19) halve the speed, because the experts in RAM need all of the memory's bandwidth.

A trap: `--features gpu` alone builds the generic path (no launches straight into the card's memory, "trips through the queue" at the start):
half the speed. The build for these cards is `--features vulkan` (server: `nanochonk-vulkan`).

### Attention and the context on the card, and a card that does not wait (30 December, second build)

* The trunk's eight attention layers run on their card with their cache (`lb-q4-gpu/src/mqa_ops.rs`): keys, values and the indexer's keys of every
  token (20 kB a token), the indexer's scores and its choice of 2,048 cells, softmax and sum. The processor keeps a copy of the cells (it gets the
  640 numbers a token and layer back with the trip): checkpoints, other conversations and a larger place on the card are filled from it. There is
  room for `LB_NC_CELLS` tokens at the start (8192); more is made when a text needs it (28,672 tokens: 645 MB with the working room).
  `LB_NC_ATTN_HOST=1`: as before. The draft block's own cache stays with the processor.
* A written token's layer goes to the card in two parts: the mixer's output, the shared feed-forward and the hot experts at once, the rest when the
  processor has its experts (the second part's commands are written meanwhile and kept back: `Gpu::hold`, `ready`, `go`).
  `LB_NC_SPLIT_TRIP=0`: as before. Prompts in several blocks do not need it: there two sets take turns.

Checked: `tests/mqa_ops.rs` against plain numbers on the host (Quadro P1000 and MI25: 1.1e-6 at most; the choice of cells exactly, equal scores
too, across the 2,048th cell and with 9,100 cells); in the model the same words as with attention on the processor (2,628 and 10,509 tokens read,
64 and 32 written), after going back to a checkpoint, and with drafts taken back.

The steps of one attention layer alone on an MI25 (us; one token / 256 tokens): 1,000 cells 117 / 5,249; 4,000 cells 220 / 11,113; 32,000 cells
441 / 27,380; 120,000 cells 956 / 68,404.

One MI25 (da:00), 3,400 MB of experts, block 256, 20 threads, no drafts, tokens a second read / written:

| text | attention on the processor | on the card | and the trip in two parts |
|---|---|---|---|
| 2,628 tokens | 132.3 / 16.8 | 130.8 to 135.5 / 17.8 to 18.5 | 133.9 / 22.2 |
| 10,509 tokens | 128.2 / 15.1 | 137.2 / 16.9 | |
| 26,271 tokens (9.8 GB of the card in use) | | | 138.5 / 19.7 |

(One run of the last kind gave 14.3 while another program had c4's processors.)

### Pictures, and save points that cost nothing (30 December, third build)

**Pictures.** `--mmproj mmproj-F16.gguf` (GGUF `clip` / `pixtral`: 30 blocks of 2,048, patches of 14, two by two make a token, longest side 1,540
pixels, at most 2,116 tokens). Requests as in docs/QWEN4-PICTURES.md, which also has the knobs; on AMD cards the card is
`LB_VISION_WGPU_DEVICE=bus:0000:da:00.0` (default: the model's first card). `LB_VISION_KEEP=0`: the 3.1 GB of weights come from the file for every
picture and leave the card afterwards. A picture's rows are parted by the file's `[IMG_BREAK]` vector, `[IMG_END]` follows as text. The cells have
ids of their own (`crates/lb-pics`, shared with qwen4exp), so prefix reuse tells pictures apart. Drafts stop before a picture. Without `--mmproj`
a request with a picture is refused (before: the picture was left out without a word).

Checked on the processors against llama.cpp b13810 (`mm-dump`): resized pixels equal bit for bit on three pictures, tokens equal in number (27, 271,
227). llama.cpp rounds the keys and values of its attention to 16 bits; with that cast taken out of the reference, the small picture's vectors differ
by 5.5e-6 (relative, root mean square; smallest cosine 0.999999998), the first block's attention by 5.6e-7. With the cast: 4.8e-4 to 1.4e-3.

Seconds for the tower on an MI25 (da:00, 260 W), a photo of 3,017 x 2,011 pixels (1,540 x 1,036 for the tower: 8,140 patches, 2,072 cells), each
step waited for:

| step | Burn, its fixed choice | Burn, tuned | our kernel (`lb-vision/src/card.rs`) |
|---|---|---|---|
| scores of every patch with every other | 47.4 | 6.8 | 5.0 |
| softmax | 4.2 | 3.1 | 3.9 |
| sums of the values | 8.6 | 7.0 | 4.4 |
| queries, keys, values | 3.3 | 7.4 | 2.9 |
| feed-forward | 8.0 | 18.5 | 7.3 |
| whole picture, steps not waited for | 72.3 | 52.1 | 24.4 |
| small picture (96 patches) | 8.7 | 13.6 | 1.5 |

The vectors are those of Burn's kernels to the printed digit (1.475e-4 from the reference on the MI25). With `LB_VISION_KEEP=0` the weights add about
6 s a picture (78.1 against 72.3 with Burn's kernels). Our kernel does about 2.3 of the card's 12 TFLOPS: there is more to get.
Through the server with streamed weights (`LB_VISION_KEEP=0`), picture part alone: 30.4 s for the photo, 6.3 s for 480 x 320 pixels, most of that the
weights; the very first picture 14.3 s (kernels are compiled, the file is read). The card held at most 10,354 MB (8,934 without a picture).

**Save points.** The delta-net state cannot be taken back, so a conversation goes on from a saved copy of the whole state, and of a text of 110,000
tokens that copy was 2.2 GB. Measured on a seat of the second build (cesarops4 busy with other work): 109,940 tokens read at 79.8 a second, the three
notes hidden in them all found, but 52 tokens written at 2.2 a second, because the state was copied before the answer; and a second question about the
same text read all of it again (109,935 tokens, 17 minutes). Now `cells.rs` holds the attention's numbers in one piece of memory that copies share:
who adds behind the end of all others writes in place, who parts from them takes its own copy first. So a long text gets a save point every 8,192
tokens (every twelfth part of a text above 98,000), and all of them are kept.
Build dbe1e68 on one MI25 (da:00), live seat: 109,940 tokens read at 136.1 a second, 52 written at 3.5 a second, 823 s in all, the three notes right; the
second question about the same text read 9,164 of 109,935 tokens, 79 s, right. Exam of the pool: 44 of 44. Why writing is slow at that length was not examined.

### Open, in the order it would be done

1. Reading: 134 to 144 tok/s with ONE card. The processor needs about 6 ms a token (5 of them experts in RAM), the card about 7, the delta-net
   layers' first products 1.9 of them.
2. Writing: the streams on the card, so that layers without a decision for the host share a trip; the draft block's attention on the card.
3. The third card of cesarops4 (it runs the llama.cpp seat): with it 84 % of the experts would fit on cards.
4. NVIDIA: only the kernels ran (Quadro P1000, 4 GB, CUDA and Vulkan). The whole model on an NVIDIA card: no free card with room today.
5. `--disk-dir` (the SSD copy as a tier of its own) never ran: cesarops4 has no second copy of the file. `LB_NC_COUNT_OUT` never ran.
6. Counts come from 600 tokens of one text.
7. The indexer at the file's own size step by step against llama.cpp (an hour of processors for a reference of more than 2,048 tokens).

## Not done on the reference decoder

1. A reference run of more than 2048 tokens for the indexer's choice of cells (see "On cards", open item 7).
