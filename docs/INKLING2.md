# Inkling 2 (`inkling2_loop`) on a card

Card path since 2026-12-14; prompts are read in shared batches since 2026-12-29. Model: Inkling-2-Mini UD-Q4_K_XL (17.6 GB).

## Run it

    cargo build --release -p lb-server --features inkling2-cuda --bin lemonade-burn-server
    CUDA_VISIBLE_DEVICES=GPU-main,GPU-second LB_CUDA_DEVICE=0 LB_INK_FAR=1 \
        lemonade-burn-server --model Inkling-2-Mini-UD-Q4_K_XL.gguf --ctx 4096 --gpu --port PORT

Name the cards by serial number (`nvidia-smi -L`): CUDA counts the fastest card first, not the one nvidia-smi lists first.
`LB_INK_FAR` names a second card for the expert layers that do not fit (`--gpu-budget-mb`, default 15000). Without it those layers run on
the CPU. Thinking is off unless the request asks for it.

| Knob | Default | What it does |
|---|---|---|
| `LB_INK_BATCH` | 512 | prompt tokens read in one pass, at most the sliding window; working memory is about 1 MB a token |
| `LB_INK_READ` | half | what a batch computes in half precision: `half`, `full`, `attention`, `experts`. Single tokens are always f32 |
| `LB_INK_SHARE` | 16,48,2 | tokens a tile: plain matrices, experts, attention |
| `LB_WARMUP` | 1 | compile the kernels at load (10 to 12 s); with 0 the first long prompt pays for it |

## Tools (2026-12-29)

`tools`, `tool_choice` and tool results work as in OpenAI's API, blocking and streamed. The prompt is the model file's template in its Rust port
(`lb_inkling2::chat::render`); `lb_model::text` hands a call in the reply on as `<tool_call>{"name":..,"args":{..}}</tool_call>`, which the
server's reader knows. `reasoning_effort` (none, minimal, low, medium, high, max) reaches the prompt when thinking is on. A named function is
opened by the prompt (thinking off); `"required"` works with one tool in the list and is refused with several: that needs constrained sampling,
which the Muse Glimmer branch has (`glimmer_chat::Guide`).

## How it is laid out

- Kernels for one token: `lb-q4-gpu/src/inkling_ops.rs`, `q8mv.rs` (Q8_0), `fp4.rs` `nv_multi` (routed NVFP4). Driver: `lb-inkling2/src/dev.rs`.
- Kernels for a batch: `iqgemm.rs` and `iqgemm_half.rs` read a tile of weights once and use it for all tokens of the tile, for Q8_0, NVFP4
  and MXFP4 (`iq.rs` kinds 22 to 24, from `Q8Mat::shared()` and `Fp4Mat::shared()`; the bytes on the card stay as they are). Tokens that
  chose the same expert are put next to each other first (`Groups`). `inkling_rows.rs` does the same for the keys of the attention and runs
  the loop control over all tokens of a batch.
- The CPU crate is the yardstick and is unchanged.
- Experts are kept once per physical layer, because the three loop passes share them. Layers outside the loop leave the main card first:
  they cost one crossing a token, loop layers cost three.
- Sliding-window layers hold a ring of twice the window, so a conversation can be taken back up to 1,024 tokens (prefix reuse in lb-server).

## Measured on two P100s (t440, other programs running)

| What | Result |
|---|---|
| Against the CPU crate, every slot, 22 tokens in batches of 9 | largest relative difference 1.7e-6 |
| Against the CPU crate, 1,100 tokens (past the window), one at a time | last logits 2.0e-6 |
| Fed the llama.cpp reference's tokens, prompts 1 to 4 | same top token on 249 of 256 |
| New tokens, short context | 28 to 31 tok/s (16.5 with the generic kernels) |
| New tokens after a 1,282-token prompt | 23 tok/s |
| Prompt of 1,282 tokens | 64 tok/s |
| Follow-up question, 1,341 of 1,353 tokens reused | 0.24 s |

The 7 disagreements are on prompt 1 (6) and prompt 3 (1). Two llama.cpp builds also part from each other at token 11 of prompt 1.

## Reading a prompt (2026-12-29, Tesla P100 with an RTX 2060 for the experts of three layers, nothing else on either card)

| Prompt | Batch | tok/s |
|---|---|---|
| 1,282 tokens, before (weights read once a token) | 256 | 56 |
| 1,282 tokens, `LB_INK_READ=full` | 256 | 209 |
| 1,282 tokens | 256 | 425 |
| 2,564 tokens | 512 | 508 |

These are second passes (`inkling2-gpu read`); the first one compiles the kernels.

How exact it is:

| Compared with | What | Result |
|---|---|---|
| the CPU crate | full precision, 420 tokens in batches of 140, every slot | largest relative difference 1.6e-6 |
| the CPU crate | half precision, 420 tokens in batches of 60 | same top token in 7 of 7, logits 1.8e-2 to 4.4e-2, worst slot 0.125 |
| the CPU crate | ggml's rounding of activations and keys (`LB_INK_ACT_EMU=1`), the same tokens | 7 of 7, 1.8e-2 to 9.7e-2, 0.140 |
| our full precision | half precision, 63 places in 4,000 tokens each of technical text, Rust code and the GPL | same top token at 61, 60 and 63 |
| the old reading path | 64 greedy tokens after the 1,282-token prompt | identical, in full and in half precision |

So half precision is about as far from the exact result as llama.cpp's own arithmetic. `inkling2-gpu agree --text FILE` repeats the comparison.

## Not done

- Not run on an AMD card or through Vulkan. `fp4::raw_level` needs f32 subnormals, so off CUDA the other decode is chosen.
- New tokens: 24 to 26 tok/s on the P100 with the RTX 2060. A token is about 1,400 kernel launches, which is where its time goes.
- The Q3_K_XL file is refused by the loader (mixed expert types). No pictures.
- Keys and values are stored as f32.

Checks: `inkling2-gpu check | long | force | run | read | agree` (see the top of `lb-inkling2/src/bin/inkling2-gpu.rs`), and
`cargo test --features cuda -p lb-q4-gpu --test q8mv --test fp4_routed --test shared_read --test inkling_rows`.
