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


## Device path (2026-12-08, t440 Tesla P100 #0 only: CUDA, `cuda:0` = 01:00.0, PCIe link reported x4 8 GT/s; P100 #1 untouched)
Code: `crates/lb-q4-gpu/src/kimi_ops.rs` (KDA gates + per-channel-decay delta rule, gated head norm, NoPE absorbed MLA: cache append, scores, softmax, latent context, f32 and q8_0 cache variants; sigmoid router with selection bias),
`crates/lb-kimi-linear/src/dev.rs` (`DevModel`: dense weights at file density through the generic `iq` matvec for Q4_K/Q5_K/Q6_K/Q8_0/F32; `Q5_0` tensors re-encoded as Q8_0 at upload (exact); layer 0's `ffn_down` (9216 columns) split in two column halves because the matvec holds at most 8192 columns of x;
whole expert layers resident as one buffer a layer, an LRU ring of 4.59 MB slots for the rest, misses copied from the host mmap after the router's ids are read back, never computed on the CPU; shards = consecutive layer ranges per device),
`kimi-gpu-check` (`--devices cuda:0[,wgpu:bus:01:00.0] --split N --expert-mb A,B --ring-mb A,B --res A,B --gen N --only-layers N`, `LB_KIMI_KV=q8`, `LB_KIMI_TRACE=file`).

### Parity of the device against the CPU path (same Q4_K_M file, f32 activations on both, MLA cache f32 on both: `LB_KIMI_KV16=0` for the CPU)
Five sequences, 932 positions: p1 (139) and p2 (93) as before (prompt + llama.cpp's greedy tokens), plus p3, p4, p5 (131, 126, 143-token prompts + 100 tokens greedy from the device itself, teacher-forced on the CPU path).
| device config | top-1 vs CPU path | max / mean abs logit diff |
|---|---|---|
| CUDA P100 #0, 11000 MB experts (8 whole layers + 326-slot ring) | 932/932 | 2e-4 / <5e-6 |
| two devices on P100 #0: CUDA layers 0-13 + wgpu(Vulkan) layers 14-26, ring only, 5000 MB each | 932/932 | 3e-4 / 1e-5 |
| CUDA, q8_0 MLA cache vs the CPU path with the same q8 rounding (`LB_KIMI_KV=q8`) | 928/932 | 8.6 / 0.011 |
The q8 row: all four misses are in one sequence after position 85, where the two paths diverge by 1.3 logits and then stay apart by 0.05-0.5 (they were within 0.005 of each other at positions 80-84). That is a discrete event (a router near-tie or one int8 rounding flip), not checked further; I did not prove it is a tie.
q8 vs f32 cache, CPU path against CPU path: top-1 924/932 (99.1%), mean 0.059 (the q8 device vs the f32 CPU path: 229/231 on sequence p3 only).
Cache per position and MLA layer: f32 2304 B, f16 1152 B, q8_0 648 B (576 values + 18 scales); 7 layers.

### Speed on P100 #0 (greedy decode of 48 tokens after teacher-forcing p3 (131) and p4 (126) in one load, cache warm for the second; one token at a time, no batching; every number measured)
| expert budget on the card | config | decode tok/s (p3 / p4) | misses per decoded token (p3) |
|---|---|---|---|
| 11000 MB | 8 whole layers + 1500 MB ring (A) | 3.54 / 4.37 | 95 of 144 picks |
| 11000 MB | A with q8_0 MLA cache | 3.99 / 4.45 | 88 |
| 11000 MB | 6 whole layers + 4500 MB ring (B) | 4.69 / 5.53 | 69 |
| 11000 MB | **ring only, 11000 MB** (C) | **5.35 / 5.38** | 43 |
| 12500 MB, 3 sequences in one load | ring only | 8.30 / 6.54 / 7.18 (p3 / p4 / p5, warm) | 23 / 36 / 31 (64 decoded) |
| 6000 MB | 3 whole layers + 1500 MB ring (D) | 3.06 / 3.41 | 125 |
| 3000 MB | 1 whole layer + 1500 MB ring (E) | 2.74 / 3.12 | 140 |
| 13000 MB | 10 whole layers + 1500 MB ring (F) | 4.33 / 5.13 | 84 |
Teacher-forced prefill (token at a time) 3.7-6.6 tok/s. **Whole layers did not win here; the ring did** (ring-only 11 GB beat 8 whole layers + 1.5 GB ring by 1.5x): the 256-expert layers reuse a small set of experts
(the LRU ring held 79% of the picks at 12.5 GB), so bytes spent on rarely used experts of resident layers are wasted. This is the opposite of the qwen4 round-7 result; it was measured on CUDA/P100 (a per-layer read-back is cheap there), not on an MI25, where round 7 measured 2-3 ms per host round trip.
Resident-layer cost (all MoE layers of the first N resident, no ring, N layers run only: `--only-layers`): 10 layers 11.1 ms a token (89.9 tok/s, 64 tokens in 0.7 s) and 4 layers 4.6 ms, i.e. about 1.1 ms a layer. **Arithmetic, not a measurement:** 27 layers + head about 31 ms, about 30 tok/s, is what a card pair holding the whole 28 GB would approach if it never missed.
The 28 GB two-card total could not be run (one free P100). Measured instead: the routing trace of the three-sequence ring-only run (15392 layer-steps) replayed through an LRU simulator reproduces the engine's own counts (hits 101592 / misses 21544 simulated against 101594 / 21542 measured at 2723 slots), and then gives
miss rate 17.5% at 2723 slots (12.5 GB), 10.2% at 4000, 5.8% at 5400 (about 25 GB of slots), 5.0% at 6656 (everything; this is the cold-start floor of these three prompts).

### Against llama.cpp b12973 on the same card (Q4_K_M, `llama-bench -ngl 99 --n-cpu-moe 16 -p 128 -n 64 -r 2`, CUDA_VISIBLE_DEVICES=0, t440 CPUs: 48 threads, AVX512)
pp128 33.1 tok/s, tg64 22.7 +- 2.5 tok/s (a run with `--n-cpu-moe 10` printed no result; not investigated). **On t440 llama.cpp's CPU expert offload is 3-4x faster than this engine's best decode here (5.4-8.3 tok/s)**: t440's CPU computes cold experts fast. The round-7 premise (a CPU that is 3-30x slower than a copy) is a statement about c1's E5-2680 CPUs and was not testable here;
P100 #0 also has a x4 link (about 3.9 GB/s), which throttles this engine's miss copies (the ring moves 5-30 MB a token).

## Tests (2026-12-08)

Three layers; only the first runs by default.

1. **Fast unit tests, no model file**: `cargo test -p lb-kimi-linear` (about 1 s after the build). `src/tests.rs` checks the KDA step (two steps, carried conv history and delta state), the MLA step (three steps, growing cache), the sigmoid router (pick on `sigmoid + bias`, weights from the unbiased sigmoids, ties, a biased weak expert), the MoE layer (routed experts plus the shared expert) and Q5_0 dequant, each against a plain f64 reference written in the test on seeded random tiny shapes with F32 weights. `src/host.rs` holds the device path's host-side parts that need no device, so they are tested without a GPU: `pack_slot`, `SlotRing` (the expert LRU: eviction order, hits and misses, protected slots), `shard_bounds` / `shards_tile` (device layer ranges) and the exact Q5_0 to Q8_0 re-encode. `LB_KIMI_KV=q8` skips the MLA test (it models the f16/f32 cache only).
2. **CPU against llama.cpp on the real file** (`#[ignore]`): `KIMI_LINEAR_GGUF=<Q4_K_M .gguf> RAYON_NUM_THREADS=16 nice -n 10 cargo test --release -p lb-kimi-linear --test parity -- --ignored --nocapture`. It runs the 12-token prompt of `tests/fixtures/kimi_q4km_ref.txt` and compares the log-probabilities at 4 positions (top-32 each) with llama.cpp's (first run: max |d| 0.41, mean 0.08-0.14; bounds 1.0 / 0.3), plus top-1 (a miss is accepted only inside a 0.5 near tie of llama.cpp's own top two). The fixture is token ids and numbers, never weights; its header says how it was made (llama-server b11846 CPU backend, `/completion` with `n_probs`). Without `KIMI_LINEAR_GGUF` the test prints `SKIP ...` and passes.
3. **Device against the CPU path** (`#[ignore]`, needs a free GPU): `KIMI_LINEAR_GGUF=<file> KIMI_LINEAR_DEVICE=cuda:0 cargo test --release -p lb-kimi-linear --features cuda --test device_parity -- --ignored --nocapture` (`wgpu:SPEC` with `--features vulkan`; `KIMI_LINEAR_EXPERT_MB` / `KIMI_LINEAR_RING_MB` size the experts). It sets `LB_KIMI_KV16=0` (f32 cache on both) and expects top-1 on every position, max |dlogit| < 0.1, mean < 1e-3 (the measured figures above are 2e-4 / < 5e-6). Check `nvidia-smi` and Buzz #ops before starting it; the cards on t440 are normally held.

`kimi-check` and `kimi-gpu-check` stay the tools for the long sequences in the tables above; the tests are the quick regression guard.
