# Kimi-Linear-48B-A3B on lemonade-burn (branch fable/engine-kimi-linear-2026-12-08)

Status 2026-12-08: CPU reference path done and checked against llama.cpp b12973 (CPU backend). The device path (MI25, two-card split) and the
seat are NOT built. c1 had a new socket-1 machine check during this job, so no GPU work was done (see the report in agentnotes).

## What the model is (read from the GGUF and `src/models/kimi-linear.cpp`, general.architecture = `kimi-linear`)
27 layers, hidden 2304, 32 heads, vocab 163840. 20 KDA layers (head_count_kv = 0) and 7 MLA layers (3, 7, 11, 15, 19, 23, 26; kv = 1).
* KDA: q/k/v 2304->4096 (32 x 128), per-channel causal conv (4 taps) + SiLU, L2 norm of q and k, delta rule with a per-key-channel decay
  `exp(g)`, `g = softplus(f_b(f_a(x)) + dt_bias) * ssm_a` (`ssm_a` = -exp(A_log), stored), beta = sigmoid(ssm_beta x), state `[head][v][k]` f32 (128x128 x 32 = 2 MB per layer),
  output RMS-normed per head (ssm_norm) times sigmoid(g_b(g_a(x))), then attn_output.
* MLA: no rope at all (q_pe/k_pe used as stored), no q-lora (attn_q 2304 -> 32 x 192), kv_a_mqa 2304 -> 512 + 64, the 512 part RMS-normed.
  The files hold `attn_k_b` / `attn_v_b` (absorbed form). Score = (q_nope.wk_b . kv_c + q_pe . k_pe) / sqrt(192). KV cache = 576 values a position and layer.
* FFN: layer 0 dense (9216). Layers 1-26: 256 experts of 1024, 8 used, sigmoid router, pick on sigmoid + exp_probs_b, weights = unbiased sigmoid, renormalised, x 2.446; one shared expert (1024).

## Reproduce
```
cargo build --release -p lb-kimi-linear
tools/kimi-linear-ref/kimi_ref  (g++ against libllama of a b12973 build; modes tokenize / gen / logits [taps])
LB_QWEN_ACTQ=1 kimi-check --model <gguf> logits --tokens SEQ.u32 --out lb.f32 ; kimi-check compare --a lb.f32 --b ref.f32 --n N
```
`LB_QWEN_ACTQ=1` emulates ggml's activation quantisation in the matmuls (as in the qwen4 round). `LB_KIMI_KV16` (default on) rounds the MLA cache to f16 like llama.cpp's default cache.

## Parity (t440 CPU, Q8_0 file, prompts p1 = 91 tokens of prose, p2 = 45 tokens of chat-formatted code request; sequences = prompt + 48 llama.cpp greedy tokens)
All numbers: `LB_QWEN_ACTQ=1`, f16 MLA cache, our CPU path vs llama.cpp b12973 on its CPU backend (ubatch 32), teacher-forced over prompt + 48 llama.cpp greedy tokens.

| file | prompt | teacher-forced top-1 | max / mean abs logit diff | greedy: 48 generated ids identical to llama.cpp's |
|---|---|---|---|---|
| Q8_0 (bartowski, 52 GB) | p1 (139 positions) | 136/139 (97.8%), misses at 74, 86, 94 (ref margins 0.07, 0.06, 0.02) | 2.08 / 0.116 | 47/48 (differs at the last token, a near tie) |
| Q8_0 | p2 (93 positions) | 88/93 (94.6%), misses 1, 2, 34, 39, 44 (ref margins <= 0.5) | 2.89 / 0.101 | 0/48 (first generated token differs: ref 54793 at logit 17.37, ours 3251 at 16.87 in the ref; the rest follows from that) |
| Q4_K_M (bartowski, 30.06 GB) | p1 | 136/139 (97.8%) | 2.87 / 0.159 | 48/48 |
| Q4_K_M | p2 | 91/93 (97.8%) | 1.81 / 0.102 | 48/48 |

Without `LB_QWEN_ACTQ` (Q8_0, p1): 138/139, mean 0.122. **Noise floor of the yardstick itself** (Q8_0, p2): llama.cpp ubatch 1 against llama.cpp ubatch 32 gives
89/93 top-1, max 1.92, mean 0.094; our path against the ubatch-1 run gives 88/93, mean 0.109. So the disagreements are as large as llama.cpp's own batch-size noise.
Every miss has a small margin. Per-layer taps (relative L2 against llama.cpp tap files) grow from 1.6e-3 (layer 0) to ~3e-2 at the head, with jumps at single
MoE layers (e.g. `ffn_moe_out-4` at position 0: 0.35) that are a different expert picked on a near tie of the router. This is "agrees to the reference's noise", not
bitwise; p2 greedy on Q8_0 shows how a near tie at the first generated token changes the whole continuation.
Not measured: any device path, any speed on a card. CPU speed on t440 (48 threads, Q8_0, no tuning): decode 0.55-1.37 tok/s (reference use only).

Also added: `GgmlType::Q5_0` to lb-gguf (the Q4_K_M file has 40 Q5_0 tensors: ssm_f_b / ssm_g_b), with its dequantiser.

