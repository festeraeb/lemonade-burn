# Inkling 2 (`inkling2_loop`) on a card

State on 2026-12-14, branch `fable/engine-inkling2-gpu-2026-12-14`. Model: Inkling-2-Mini UD-Q4_K_XL (17.6 GB).

## Run it

    cargo build --release -p lb-server --features inkling2-cuda --bin lemonade-burn-server
    LB_CUDA_DEVICE=1 LB_INK_FAR=0 lemonade-burn-server --model Inkling-2-Mini-UD-Q4_K_XL.gguf --ctx 4096 --gpu --port PORT

`LB_INK_FAR` names a second card for the expert layers that do not fit (`--gpu-budget-mb`, default 15000). Without it those layers run on
the CPU (that path is written but has not been run). Thinking is off unless the request asks for it.

## Tools (2026-12-29)

`tools`, `tool_choice` and tool results work as in OpenAI's API, blocking and streamed. The prompt is the model file's template in its Rust port
(`lb_inkling2::chat::render`); `lb_model::text` hands a call in the reply on as `<tool_call>{"name":..,"args":{..}}</tool_call>`, which the
server's reader knows. `reasoning_effort` (none, minimal, low, medium, high, max) reaches the prompt when thinking is on. A named function is
opened by the prompt (thinking off); `"required"` works with one tool in the list and is refused with several: that needs constrained sampling,
which the Muse Glimmer branch has (`glimmer_chat::Guide`).

## How it is laid out

- Kernels: `lb-q4-gpu/src/inkling_ops.rs`, `q8mv.rs` (Q8_0), `fp4.rs` `nv_multi` (routed NVFP4). Driver: `lb-inkling2/src/dev.rs`.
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

## Not done

- Not run on an AMD card or through Vulkan. `fp4::raw_level` needs f32 subnormals, so off CUDA the other decode is chosen.
- A batch still reads the weights once per token. Sharing them between tokens is the next step for prompt speed.
- The Q3_K_XL file is refused by the loader (mixed expert types). No pictures.
- Keys and values are stored as f32.

Checks: `inkling2-gpu check | long | force | run` (see the top of `lb-inkling2/src/bin/inkling2-gpu.rs`), and
`cargo test --features cuda -p lb-q4-gpu --test q8mv --test fp4_routed`.
