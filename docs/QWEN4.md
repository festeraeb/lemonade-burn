# Qwen4-35B-A3B (`qwen4exp`) on lemonade-burn

Branch `fable/engine-qwen4-2026-12-06` (from `fable/engine-capture-2026-12-05`), worktree `/data/builds/lb-qwen4-wt`.
Reference: llama.cpp tag b12973 (`/data/builds/llama-b12973`, `src/models/qwen4exp.cpp`), the bundle
`/mnt/raid0/engines/llama.cpp/20261204-b12973-qwen4-cuda12.8-sm60_61_75-avx512` run on the CPU.
Model: `/mnt/raid0/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf` (+ shard 2 = the n-gram table).

## State (2026-12-06)

| Step | State |
|---|---|
| 1. crate `lb-qwen4` | done: `crates/lb-qwen4` (lib + `qwen4-check`), shares `lb_qwen35::{delta_net_core, rope_neox_raw, tokenizer}`; lb-qwen35 now exports the DeltaNet core with the output-gate activation as a parameter (SiLU for qwen35moe, sigmoid for qwen4exp) |
| 2. CPU forward + check | done; agreement with llama.cpp measured (below) |
| 3. capture taps | done on the CPU path; file checked against llama.cpp's callback dump; arming changes no logit (bitwise) |
| 4. server | done: `lemonade-burn-server --model <qwen4 gguf>` with `--features qwen4` (CPU decoder, chat template of the GGUF rendered by `ChatStyle::Qwen4`, unit-tested against jinja2 on the GGUF's own template; thinking off by default, i.e. effort `off` and `<think></think>` after the assistant header; served and answered a 28-token chat on 2026-12-06) |
| 5. GPU path | done and checked on a Tesla P100 (t440 #1) under both wgpu/Vulkan and CUDA; not yet run on an MI25 (c1 asleep) or any AMD card. Section "GPU path" below. |

## What the pass is (all of it taken from qwen4exp.cpp, none guessed)

* 40 trunk layers + 1 MTP block (not run). Hidden 2048, 4 hyper-connection (HC) streams, low rank 256.
* HC mixer before every mixer and every MoE and as the output norm: per-stream RMS * gamma (gamma already `1+w` in the file),
  `lo = silu(down(xn)/hc)`, `gate = up(lo)`, sub-layer input = mean over streams of `xn * sigmoid(gate)`, injection logits
  `inject(xn)/hc`; output goes back as `stream_s += block * 2 sigmoid(inject_s)`.
* Layer 1 only: PLE. 16 table rows from the n-gram hash of the last 3 tokens (EOS resets the window, a missing predecessor
  reads as EOS; multipliers / head offsets / head vocab sizes from the GGUF), `key = ple_key(emb)` per stream, grouped RMS norms,
  gate `sigmoid(sgn(s) sqrt(max(|s|,1e-6)))` with `s = key.query/sqrt(n_embd)`, a dilated (3) depthwise causal conv of width 4
  over tokens, `stream += gated + silu(conv)`. The 11.5 GB table stays a mmap; 16 rows of 128 values are dequantised per token.
* Mixer: 30 gated delta-net layers (`attn_qkv_gate` rows = qkv then z, `ssm_beta_alpha` rows = beta then alpha, the same core as
  qwen35moe, sigmoid gate in the gated norm) and 10 gated GQA layers (16 heads / 2 kv x 256, q and gate interleaved per head,
  q/k RMS norm, IMRoPE which for text positions is NEOX over 64 dims at base 1e7, scale 1/16, sigmoid output gate).
* QSA: the 10 attention layers carry a 4-head indexer. Blocks of 4 keys, one pooled key per block (mean of raw indexer keys,
  RMS norm, rope at the first member), score `sum_h relu(q_h.k)/sqrt(128)`, top 512 blocks + the incomplete tail. Up to 2048
  tokens that is every cell, so attention is dense there; `qsa.rs` implements the real selection beyond. **The selection branch
  (more than 2048 tokens) has not been run against llama.cpp.**
* MoE: softmax router (F32), top-8 of 256, renormalised weights, SwiGLU, plus the sigmoid-gated shared expert.
* All quant types of the IQ2_M and Q4_K_XL files (IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F16, F32) were already
  in lb-gguf. `tools/qwen4-ref/dequant_vs_ggml.sh` dumps rows with ggml's own `to_float` and compares bits:
  0 differing bits in 128,020 sampled values (one tensor per type, 5 rows each: F32, Q8_0, F16, BF16, IQ2_S, IQ3_XXS, IQ3_S, Q5_K, Q4_K, Q6_K, IQ4_NL).

## Reproduce (everything runs on the CPU; no GPU is touched)

```sh
cd /data/builds/lb-qwen4-wt && cargo build --release -p lb-qwen4        # binary: /data/cargo-target/release/qwen4-check
# reference harness (C++, links libllama of the b12973 bundle; only produces reference tokens / logits / taps)
B=/mnt/raid0/engines/llama.cpp/20261204-b12973-qwen4-cuda12.8-sm60_61_75-avx512
g++ -O1 -std=c++17 -w -I/data/builds/llama-b12973/include -I/data/builds/llama-b12973/ggml/include \
    tools/qwen4-ref/qwen4_ref.cpp -o /data/builds/lb-qwen4-ref/qwen4_ref -L$B/bin -lllama -lggml -lggml-base -Wl,-rpath,$B/bin:$B/cuda12-libs
export LD_LIBRARY_PATH=$B/bin:$B/cuda12-libs CUDA_VISIBLE_DEVICES=-1
M=/mnt/raid0/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf
R=/data/builds/lb-qwen4-ref          # prompts p1..p4.txt live here
# tokenizer: ids from llama.cpp and from lb, must be identical
$R/qwen4_ref tokenize $M p1.txt p1.u32 p2.txt p2.u32 p3.txt p3.u32 p4.txt p4.u32
qwen4-check --model $M tokenize --text p1.txt --out p1.rs.u32 ; cmp p1.u32 p1.rs.u32
# greedy decode 96 tokens after each prompt, logits of every position written (f32 [pos][248320])
qwen4-check --model $M gen --tokens p3.u32 --n 96 --out p3.seq.u32 --logits-out p3.rs.f32
# llama.cpp teacher-forced on the SAME sequence (ubatch 32), then compare
$R/qwen4_ref logits $M p3.seq.u32 p3.ref.f32 32
qwen4-check compare --a p3.rs.f32 --b p3.ref.f32 --n 144
# the same with llama.cpp's activation rounding emulated (Q8_K / Q8_0 / bf16 / f16 K,V,Q)
LB_QWEN_ACTQ=1 qwen4-check --model $M logits --tokens p3.seq.u32 --out p3.rsq.f32
# layer by layer (taps of llama.cpp for chosen positions into a dir, then ours against them)
$R/qwen4_ref logits $M p3.t24.u32 out.f32 32 taps24 0 3 4 6 7 12 23
LB_QWEN_ACTQ=1 qwen4-check --model $M taps --tokens p3.t24.u32 --ref taps24 --pos 4
# capture: armed vs unarmed logits (bitwise) and the capture file against llama.cpp taps
LB_QWEN_ACTQ=1 qwen4-check --model $M capture --tokens p3.t24.u32 --limit 24 --ref taps24 --ref2 taps24_ub1 --pos 0,3,4,6,7,12,23 --dir capdir
# dequantisers
tools/qwen4-ref/dequant_vs_ggml.sh
# server
cargo build --release -p lb-server --features qwen4
lemonade-burn-server --model $M --port 8198 --ctx 4096 --model-id qwen4-35b-a3b-iq2m     # LB_CAPTURE_DIR=<dir> turns captures on
```

## Measured results (UD-IQ2_M, t440 CPU, 2026-12-06)

Prompts: `p1` prose (105 tokens), `p2` Python (162), `p3` chat-formatted request with `<|im_start|>` and thinking off (48), `p4` table plus
French / Chinese / German / Spanish (172). Our tokenizer gives ids identical to llama.cpp's on all four (487 tokens).
Each prompt was continued greedily by lb for 96 tokens; the whole sequence (prompt + generated) was then run teacher-forced through
both engines on the same file, llama.cpp CPU with ubatch 32. 871 positions in total.

| | top-1 agree | mean abs logit diff | max abs logit diff |
|---|---|---|---|
| lb f32 activations vs llama.cpp (p3 / p1 / p2 / p4) | 127/144, 186/201, 253/258, 251/268 = **817/871 (93.8%)** | 0.259 / 0.222 / 0.179 / 0.240 (weighted 0.221) | 5.17 / 3.84 / 24.09 / 4.46 |
| lb with `LB_QWEN_ACTQ=1` (ggml activation rounding emulated) | 133, 186, 254, 252 = **825/871 (94.7%)** | 0.230 / 0.214 / 0.155 / 0.228 (weighted 0.203) | 3.67 / 3.47 / 5.47 / 6.15 |

How to read the 5-6% disagreement: it is the model, not the engine.

* Every disagreement is a near tie of the reference: of the positions where llama.cpp's top-1 beats its top-2 by more than 1 logit,
  605 of 607 agree (f32) / 606 of 607 (ACTQ); by more than 2 logits, 491 of 491 agree in both modes.
* llama.cpp against itself, same file, same CPU, ubatch 1 vs ubatch 32 (p3, 144 positions): top-1 agree 132/144 (91.7%), mean abs
  logit diff 0.222, max 4.33. lb against those two: 127/144 (88.2%) and 133/144 (92.4%). So the engine sits at the reference's own
  batch-size noise on this 2-bit file.
* Layer by layer (position 4 of p3, `taps`): layer 0 matches to rounding (HC mixer 7e-6, delta-net output 5e-7 relative L2, llama.cpp
  against itself 3e-7); the PLE tensors match (`ple_embd` bitwise, `ple_conv_out` 9e-6, `ple_gate` 7e-4); from the first MoE on the
  difference is ~1e-3 per layer (the activation is re-rounded to Q8_K, a rounding-boundary flip in 2 of 2048 values is enough), and
  expert choices flip at near ties (201/280 expert sets identical over the captured layers and positions vs 226/280 for llama.cpp
  ubatch 1 against ubatch 32). That chaos grows to ~20% at the final hidden state at some positions in BOTH comparisons
  (llama.cpp ubatch 1 vs 32 at position 4: 0.229, lb vs llama.cpp: 0.205).
* A tighter check would need a bit-exact reproduction of ggml's summation order. Not attempted.
* Chunked prefill: the CPU path runs one token at a time (prefill and decode alike), so chunking cannot change the result; the
  llama.cpp side ran in chunks of 32 and the engine agrees with its single-token run as well (above). A batched prefill belongs with the GPU path.

Capture (step 3), p3 first 24 tokens, 7 positions, every layer, taps `l_out ffn_inp attn_out ffn_out ffn_moe_topk ffn_moe_weights`
(rows are `hc * n_embd` = 8192 wide: the whole stream state, or what a block ADDED to each stream, so `ffn_inp = layer input + attn_out`
and `l_out = ffn_inp + ffn_out` hold per stream):
* arming a capture changes no logit: 24/24 positions bit-identical to the unarmed run.
* file against llama.cpp's callback dump (`l_last`, `hc_combine`, `ffn_moe_topk`, `ffn_moe_weights_norm`; layer 1's `attn_out` has no
  independent value because the PLE term is added inside llama.cpp's graph, so it is not compared): median / p90 / max relative L2
  over all layers and positions, state 5.1e-2 / 1.2e-1 / 1.8e-1, ffn delta 7.5e-2 / 2.9e-1 / 5.2e-1; llama.cpp ubatch 1 against ubatch 32
  in the same metric: 2.2e-2 / 1.5e-1 / 4.3e-1 and 5.3e-2 / 2.8e-1 / 6.4e-1. Layers 0-1 only: state median 4.6e-3, attn delta median 4.6e-5.
  Output of the run: `/data/builds/lb-qwen4-ref/capture_result.txt`. Through the server: `POST /v1/capture` returned the file with the requested tensors.

Speed (CPU, t440, 48 threads, machine load average 25-70 from other jobs, so a floor): first 4-prompt run 0.4-0.6 tok/s decode and 0.4-0.6 tok/s
prefill; after spreading the MoE rows over all cores 1.1-1.2 tok/s on a 268-token teacher-forced run (`LB_QWEN_ACTQ=1`, which adds work).
Server chat (28-token prompt, 24 new tokens, f32): 0.58 tok/s prompt, 0.50 tok/s decode on the loaded machine. This is the reference
path, not the product.

## GPU path (step 5), measured on t440 P100 #1 (2026-12-06)

What was built:
* `lb-q4-gpu/src/iq.rs`: one generic matvec kernel at file density (raw GGUF bytes as u32 words, 32 lanes per row, shared-memory tree) for
  F32, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, BF16, F16; the lattice tables are one uploaded buffer. `tests/iq_matvec.rs` checks each
  against `lb_gguf` dequantisation on real tensors of the file: max difference / sum|w x| between 9.7e-9 and 1.1e-7 (f32 rounding).
  Run: `LB_CUDA_DEVICE=1 QWEN4_MODEL=<shard 1> cargo test --release --features cuda -p lb-q4-gpu --test iq_matvec -- --nocapture`.
* `lb-q4-gpu/src/qwen4_ops.rs`: HC norm / low-rank gate / sigmoid-mean / scatter, PLE (two kernels, 9-column ring for the conv history),
  silu helpers. The delta-net core is the qwen35 fused kernel with a comptime flag for the sigmoid output gate (`qw_delta_net_gate`);
  attention, router and expert combine are the qwen35 kernels.
* `lb-qwen4/src/dev.rs` (`gpu` / `cuda` / `vulkan` features): the device forward, op for op the CPU pass. Dense weights (1.97 GB incl.
  K/V and recurrent state) stay on the card; the experts are copied from the host mmap on demand into an LRU pool of fixed-size slots
  (`budget_mb`, slot = 1.25 MB: gate + up + down); the router's 8 ids are read back once per layer. The n-gram table and the token
  embedding stay on the host. Attention is dense, so **context is limited to 2048 tokens on the device path** (QSA only selects below
  that; the selection branch exists only on the CPU).
* Server: `lemonade-burn-server --features qwen4-vulkan` (or `qwen4-cuda`) with `--gpu --gpu-budget-mb N`.

Check (same four sequences as above, teacher-forced, f32 activations on the device):
| | top-1 vs CPU path | max / mean abs logit diff vs CPU path | top-1 vs llama.cpp |
|---|---|---|---|
| CUDA P100 #1 | 871/871 | 3e-4 / <1e-5 | 817/871 (same as CPU f32: 127/186/253/251) |
| wgpu Vulkan P100 #1 | 871/871 | 2.2e-3 / <1e-5 | 817/871 |
The Vulkan run of p3 alone was also repeated with `--gen 32`; every Vulkan position agrees with the CPU top-1.

Commands: `cargo build --release --features cuda -p lb-qwen4` (binary `/data/cargo-target/release/qwen4-gpu-check`) or, for Vulkan,
`CARGO_TARGET_DIR=/data/cargo-target-vk cargo build --release --features vulkan -p lb-qwen4`;
`LB_WGPU_DEVICE=discrete:1 qwen4-gpu-check --model $M --tokens p3.seq.u32 --out p3.vk.f32 --budget-mb 9000 --gen 32`
(`LB_CUDA_DEVICE=1` for the CUDA build), then `qwen4-check compare --a p3.vk.f32 --b p3.rs.f32 --n 144`.

Speed (P100 #1, 9000 MB expert cache = 7180 of 10240 experts, Vulkan unless stated):
* greedy decode, 32 tokens after the 144-token p3 sequence: **2.60 tok/s Vulkan**, 3.64 tok/s CUDA (these include cache misses, 5175 on p3).
* teacher-forced (one token at a time, cold cache fills): 3.0-3.8 tok/s Vulkan on p1/p2/p4, 6.4 tok/s CUDA on p3 with a warm cache.
* server, `--gpu --gpu-budget-mb 9000 --ctx 2048`, Vulkan, 28-token chat prompt, 48 new tokens: 2.73 tok/s decode, 2.0 tok/s prompt (token at a time).
* CPU path for comparison: 0.4-1.2 tok/s.
Nothing is tuned: single-token launches, ~45 kernels per layer, one read-back per layer, byte-addressed dequant. Untested: AMD cards
(MI25, 6700 XT, WX 5100), contexts over 2048, a card with less than ~12 GB, `LB_QWEN_ACTQ` on the device (no activation rounding there).

Memory for a 16 GB card: the run above used 10.7 GB of the P100 at `--gpu-budget-mb 9000`. The pool is `budget_mb / 1.25 MB` slots, so
`--gpu-budget-mb 11000` (about 12.9 GB total) is the untested upper guess for an MI25; every 1000 MB is 800 more cached experts.

Next: batched prefill (the device path is one token at a time), device-side top-k so the per-layer read-back goes, QSA selection on the
device for contexts over 2048, then the AMD-card run when c1 is awake.

### Additions from the same day (cold-cache measurements, portable kernels, serve command)

* Cold-cache speeds on P100 #1 (my runs; the figures above were measured with a partly warm cache): Vulkan `qwen4-gpu-check` on the 48-token p3 prompt then 96 greedy
  tokens: prompt 1.26 tok/s, decode 1.96 tok/s (3866 expert fills in the prompt); server over Vulkan, first chat on a cold cache, 28-token prompt 0.61 tok/s, 48 new tokens 1.47 tok/s.
* The default fused delta-net kernel (the qwen35 one) assumes 32-wide subgroups, which is not what Vega (MI25, 64) has. `Gpu::q4_delta_net_simple` (two kernels, no subgroup ops)
  is selected automatically when the card does not report width 32, or with `LB_Q4_DN_SIMPLE=1`. With it and with `LB_QW_ATTN_OLD=1` (the generic attention kernel, also subgroup-free)
  p3 (144 positions) agrees 144/144 with the CPU path, max abs logit diff 1e-4, on CUDA and on Vulkan, on the 32-wide P100. **Not run on a 64-wide card.**
* Serve line for a 16 GB card (binary built with `CARGO_TARGET_DIR=/data/cargo-target-vk cargo build --release -p lb-server --features qwen4-vulkan`):
  `LB_WGPU_DEVICE='name:MI25' lemonade-burn-server --model <shard 1 of UD-IQ2_M> --gpu --gpu-budget-mb 9000 --ctx 2048 --host 0.0.0.0 --port <p> --model-id qwen4-35b-a3b-iq2m`
  (`bus:<pci id>` if two cards match the name; 9000 is the measured setting, 10.7 GB used).
* Device path limits: no capture taps, no checkpoints (a request reuses the kept conversation only if it extends it), context <= 2048.

## Speed work, step 1 (2026-12-06, P100 #1 Vulkan; MI25 pass blocked, see below)

Decode profile before this step (P100 Vulkan, `LB_Q4_PROF=1`, ms/token): host PLE n-gram gather ~106 (cold page faults on the 11.5 GB table),
expert slot_fill 112-140, expert kernels 43-59, delta-net mixer 31-41, ffn HC 19-29, router+shared 20-26, attn HC 16-23, router read-back 9-19,
MoE combine 11-18, attention 9-12, head 11-14, PLE kernels 3-8.

Changes (commit "resident experts"): the first layers whose experts fit the budget keep ALL 256 experts on the card (`ResLayer`); for those the
router's ids stay on the device and `iq::qmv_multi` computes the 8 experts in one launch each for gate / up / down (no read-back, no slot copy);
the n-gram table is read through once at load (`LB_Q4_NOWARM=1` skips). Merged with the 2-D dispatch grid of kern-merge (`gr` from
`CUBE_POS_Y * CUBE_COUNT_X + CUBE_POS_X`); `iq_matvec` incl. the tall-grid test passes on P100 Vulkan (run with `--test-threads=1`: two `Gpu`
in one process segfaults).

| | check | decode | note |
|---|---|---|---|
| before (P100 Vulkan, budget 9000) | 871/871 | 2.60 tok/s | |
| after (same, p3 only) | p3 144/144 top-1 vs CPU path, max dlogit 1e-4 | 4.53 tok/s (32 tokens); teacher-forced 1.47 tok/s incl. cold fills | 18 of 40 layers resident (5.4 GB), 2867 slots for the rest; warm-up 336 s cold from disk |

Not yet re-run: the full 871 check after the change, CUDA numbers, anything on the MI25.

MI25 hang story (c1, both MI25s, Vulkan/RADV). A forward with the first 18 layers resident hung a gfx job
(`ring gfx timeout, signaled seq=29, emitted seq=30`) on BOTH MI25s (23:00.0 and 2a:00.0), at budgets 13000 and 9500 alike; the first time the
reset failed (PSP resume timeout) and c1 needed a cold cycle. Findings, all with 2-position / 1-position `--limit` runs on 23:00.0:
* forcing the portable (wave64) delta-net on the P100 (`LB_Q4_DN_SIMPLE=1`): 8/8 identical to the CPU path, so that kernel is not it;
* `LB_Q4_PROF=1` (sync after every phase): the whole token runs on the MI25, position 0 logits identical to the CPU path (max dlogit 0.0000);
* no resident layers (budget 1500, slot path syncs every layer): runs; sync after every resident layer (`LB_Q4_SYNC_EVERY=1`), every 4th, every 9th: run;
* 18 resident layers chained with no wait: hang. So it is not a wrong kernel but the length of an unsynchronised chain of resident-layer dispatches
  (cause not pinned down: command buffer length or in-flight temporaries, on RADV Vega only; the P100 runs the same chain).
Follow-up (after c1 was recovered; its previous-boot journal shows the full run with sync every 4 hung the new MI25 at seq 1808 and the box reset
54 s later, so a longer chain than 1 layer is not safe on this stack): hypothesis "amdgpu 10 s job timeout" tested by timing every wait-to-wait
span (`LB_Q4_SPANS=1`, per token; `job_max`). Result: at steady state the longest span is 15-22 ms, the first token 2.3-3.6 s (shader pipeline compile),
never near 10 s. So GPU time is not the cause; the cause of the chain hang is still unknown. `sync_every` now defaults to 1 (a wait after every
resident layer; `LB_Q4_SYNC_EVERY=N` changes it, 0 = never). With it: no ring timeout over 871 + 32 + several shorter runs.

MI25 results (c1, new MI25 23:00.0, RADV, `--budget-mb 10000` = 24 of 40 layers resident + 2128 slots, model on c1-local disk, max junction
reading 39 C by `temp2_input` at 44 W package power (the card is not heat-limited in these runs; power stays low because the work is latency bound)):

| sequence | top-1 vs CPU path | max / mean abs logit diff | teacher-forced tok/s |
|---|---|---|---|
| p3 (144) | 144/144 | 1e-4 / <1e-5 | 4.0 (+ greedy decode 32 tokens: **6.48 tok/s**) |
| p1 (201) | 201/201 | 1e-4 | 5.3 |
| p2 (258) | 258/258 | 1e-4 | 5.1 |
| p4 (268) | 268/268 | 0 / <1e-5 | 5.2 |
| total | **871/871** | | |

(CPU path vs llama.cpp is 817/871, unchanged: the device path equals the CPU path.) Later runs: decode 6.85 tok/s (p3, 64 tokens). Target 20 tok/s, llama.cpp
HIP baseline on the same card 38.7 tok/s: not reached.

MI25 decode profile (`LB_Q4_PROF=1`, a wait after every phase, so each phase carries its own sync cost; ms/token over 49 tokens, 258 total vs ~150 unsynchronised):
mixer_delta 52 (30 layers, 1.75 ms each), moe_resident 38, hc_ffn 36, hc_attn 31, experts (slot path) 26, mixer_attn 18, head 14, route+shared 14,
moe_combine 8, ple 7, readback 7, slot_fill 4, embed 2, host PLE gather 0.02 (table read through in 0.1 s on c1: local disk, page cache warm).
Rewriting the delta-net state to a coalesced layout (`[head][j][i]`) changed nothing (55 vs 52 ms): the phases are launch/latency bound, not
bandwidth bound. The process uses ~35% of one core while decoding and the card draws 44 W, i.e. neither side is saturated; roughly 1600 dispatches per token,
each a few tens of microseconds of dependent small kernels (HC mixer = 6 dispatches x 2 per layer, delta-net 8, router 4, shared 3, experts 5).
Next: fewer dispatches (fuse rms+down, silu+up, mix+inject; fuse the delta-net conv+head+norm; router top-k + weights; one batched launch for shared+routed
experts), find why a chain of more than one layer in one submission hangs on RADV Vega (then wait once per token instead of per layer), batched prefill.

## MI25 speed round 2 (c1 new MI25, Vulkan/RADV, budget 10000; every row below is a measurement)

Code: matvec kernel stages the activation vector in shared memory (padded to 33 floats per 32, bank-conflict free); `LB_Q4_WIDE=1` selects an
experimental one-row-per-cube kernel for few-row matrices (slower for the HC down matrix, off by default); bench / timing switches in `qwen4-gpu-check`:
`LB_Q4_BENCH=1` (launch and per-matrix costs), `LB_Q4_SPANS=1`, `LB_Q4_FLUSH=1` (hand the queue to the device thread at phase ends: no change), decode summary line with
time inside the resident-layer waits and per-class layer time. Checks after the change: p3 144/144 and the full **871/871** (max |dlogit| 1e-4), no ring timeout; p3 decode 7.0-7.4 tok/s
(was 6.5-6.9), teacher-forced 5.6-6.1 tok/s.

Findings (what the 135-146 ms/token is):
* resident layers 70 ms/token (24 layers, 2.9 ms each; 62 ms of it is waiting for the card), slot-path layers 53 ms/token (16 layers, 3.3 ms each), head/embedding ~12 ms.
  So the card, not host encoding, is the limit; flushing earlier changes nothing.
* a wait costs 320 us (empty wait 22 us); a dependent tiny dispatch costs ~12 us; a 256x8192 Q8_0 matvec 58-110 us; the 8192x2048 Q4_K matvec 150 us warm, 228 us with cold weights.
  Dispatch count is therefore NOT the main cost (about 45 dispatches per layer x 12 us = 0.5 ms of 2.9 ms): fusing launches alone would give ~10-15%.
* the matvec kernels read weights at 10-60 GB/s (cold, per matrix class) and 56-62 GB/s when run back to back for 8 rounds of 0.2 s (HBM2 peak is 484 GB/s). Staging the
  weight rows through shared memory with coalesced word reads (tried, 871 check not run on it, p3 144/144) did not help (decode 6.1-6.9, kept out of the tree): the kernel is bound by
  per-element byte decoding (one byte extraction + one shared-memory read per weight), not by the memory pattern. Next kernel step: unpack 4 weights per u32 word (Q8_0, Q4_K,
  Q6_K, Q5_K), 2 lanes per output row less, f16 scale hoisting; IQ expert kernels (gate 53, up 56, down 96 us per layer for 8 experts) the same.
* the card's own clock governor (`power_dpm_force_performance_level=auto`, profile BOOTUP_DEFAULT busy set-point 70) leaves the memory clock at 167-500 MHz (of 945) and the core at
  852-1348 MHz during decode (sampled over 5 s: mclk 167, 500, 500, 500, 945 MHz). That cuts bandwidth-bound phases. I did not change it (power policy is not mine to change):
  testing `pp_power_profile_mode` COMPUTE or `high` on the card is the next cheap experiment and needs approval.
* the earlier chain hang is still unexplained; per-layer wait stays on.

## MI25 speed round 3 (c1 new MI25, Vulkan/RADV, budget 10000, default clock policy)

Approved temporary clock-policy test (new MI25 only, 128-token decode of p3, same binary, same prompt; power cap left at 170 W, original values recorded and restored):

| policy | decode tok/s before kernel work | decode tok/s after word-wise matvec |
|---|---|---|
| auto (default; mclk sat at 167-500 MHz of 945) | 7.18 | 10.12 |
| `power_dpm_force_performance_level=high` (sclk 1500, mclk 945 throughout) | 9.42 | 10.61 |
| manual + `pp_power_profile_mode` 5 (COMPUTE) | 9.71 | 10.72 |

Junction peak 56 C, package power peak 113 W (cap 170). Afterwards `power_dpm_force_performance_level` reads `auto`, `pp_power_profile_mode` shows `0 BOOTUP_DEFAULT*`, `power1_cap` 170000000 (checked by cat). Conclusion: the governor costs ~30% while the kernels are bandwidth-latency bound, and only ~5% once they are not; nothing persistent was changed.

Kernel steps (each: p3 144/144 on the MI25, max |dlogit| 1e-4, no ring timeout; decode of p3, 48 tokens):
| step | decode tok/s |
|---|---|
| matvec with x in shared memory (round 2) | 7.4 |
| word-wise unpacking: Q8_0 (unaligned 32-bit loads), Q4_K, Q5_K (aligned words, 8 words per sub-block), Q6_K | 10.84 (matrix times cold: 8192x2048 Q4_K 228 -> 115 us, HC down 98 -> 74, HC up 103 -> 55, shared up 71 -> 47) |
| HC block: the file's merged down+inject tensor as ONE launch (inject logits view = `lo` + 1 KiB), silu folded into the up matvec's x load | 11.10 |

Full 871 after these: p3 144/144, p1 201/201, p2 258/258 (max |dlogit| 4e-4), p4 268/268 = **871/871**; teacher-forced 6.9-7.2 tok/s, greedy decode 10.2-11.1 tok/s.
Per token now (p3 decode): ~90 ms = resident layers 46 ms (24), slot layers 36 ms (16), head/embed ~8 ms. A dependent dispatch costs ~15 us, so fusion is worth ~0.6 ms/token per dispatch pair removed; the remaining cost is kernel arithmetic (IQ expert kernels 59/58/87 us per layer for 8 experts, HC matvecs, delta-net mixer) and the 320 us wait per layer.
Not done: IQ2_S / IQ3 expert kernels word-wise, delta-net conv+head fusion, router+shared fusion, sync once per token (the chain hang is still unexplained), batched prefill. 20 tok/s not reached; llama.cpp HIP 38.7 tok/s.

## MI25 speed round 4 (c1 new MI25, Vulkan/RADV, budget 10000, DPM auto)

Measured with device timestamps (`LB_Q4_GPUPROF=1 LB_Q4_PROF=1`, per call): HC attn 105 us, HC ffn 108 us, delta-net mixer 294 us, attention mixer 345 us, routed+shared MoE 238 us (resident layer), slot-path experts 323 us, PLE 609 us, head 2240 us.
One resident delta layer is therefore ~0.75 ms of device time, yet a token took ~90 ms (40 layers): the card was busy ~40% of the time. The rest is the per-layer wait (submit and completion latency ~0.3 ms) plus gaps between dependent dispatches.

Steps (p3 144/144 on the MI25 after each; decode = greedy p3, 48-64 tokens):
| step | decode tok/s | note |
|---|---|---|
| (round 3 end) | 11.1 | |
| 4-deep x-fill in the matvec; word-wise IQ2_S/IQ3_XXS/IQ3_S index/sign loads | 10.8-11.1 | matrices faster (HC down cold 89 -> 56 us, qkv 122 -> 102, 8 experts gate 63 -> 44 us) but token time unchanged: dispatch gaps dominate |
| qkv+z, router+gate scalar, shared gate+up, routed gate+up each as ONE launch (views of one output buffer; `silu_mul_gu`) | 11.2-11.3 | `LB_Q4_NOGU=1` disables the experts one |
| prompt tokens skip the head/logits (`forward_opt`, used by the server) | prompt +6% | needs `sync_recycle`; without it scratch is not recycled and it is slower |
| **two resident layers in flight** (`LB_Q4_PIPE=N`, default 2): after each resident layer a 1-float read is enqueued, the wait is for the layer N back | **15.5-16.7** (depth 1: 12.8, depth 3: 14.9-15.8, 0 = old per-layer wait: 11.2) | no ring timeout in any run; chain length stays at 2-3 layers |

Full 871 with depth 2: p3 144/144, p1 201/201, p2 258/258, p4 268/268 = **871/871**, max |dlogit| 5e-4; teacher-forced 9.6-12.3 tok/s, greedy decode 15.5 tok/s; no ring timeout; junction max 46 C.
Not done / still open: sync-free chain (the unexplained hang for chains of ~18 layers, see round 1 notes: depth 2-3 runs without a problem), pipelining the 16 slot-path layers (each needs the router ids on the host), batched prefill (weight decode would be shared by N tokens; the layer-major loop needs the hang resolved first), fusing delta-net conv+head, HC rms+mix. 20 tok/s not reached; llama.cpp HIP 38.7 tok/s.

## MI25 round 5: residency (c1 new MI25, Vulkan/RADV, DPM auto, 2026-12-06)

Finding: the slot-path layers were the cost (16 layers, 31 ms/token), and VRAM allows most of them to be resident. Two things were found by sampling `mem_info_vram_used` / `mem_info_gtt_used` every 5 s:
* Uploading the resident layers back to back keeps every queued upload's staging buffer alive (large BAR: in VRAM). An all-resident load hit 17.13 GB of 17.16 GB and amdgpu spilled 3.9 GB of the weights to system memory (GTT): 21 tok/s but a 7 s first span. Fix: `gpu.sync()` after each layer upload. Steady state afterwards is all in VRAM, gtt 0.02 GB.
* cubecl's pool rounds the 311 MB layer buffers up: measured steady VRAM use is 13.44 GB (32 layers resident), 14.84 GB (36), 16.25 GB (40), i.e. about 0.35 GB per layer plus ~2.2 GB of dense weights, state and scratch. Card total 17.16 GB.

New switches (dev.rs): `LB_Q4_RES=N` forces N resident layers (default stays the budget rule), `LB_Q4_SLOTS=N` sets the slot-pool size. Setting for this card, **36 resident + 1000 slots for the other 4 layers: 14.84 GB used, 2.3 GB free** (the rule says keep >= 2 GB; 37 layers would leave 1.97 GB, 40 leave 0.9 GB). Run: `LB_Q4_RES=36 LB_Q4_SLOTS=1000 qwen4-gpu-check ... --budget-mb 10000`; the server takes the same environment.

| config | decode tok/s (p3, 64 tok) | teacher-forced tok/s | VRAM steady | p3 144 vs CPU path |
|---|---|---|---|---|
| 24 resident + 2128 slots (round 4) | 16.99 | 10.2 | 12.37 GB | 144/144 |
| 32 resident, 8 slots (cache thrashes) | 6.36 | 4.9 | 13.44 GB | 144/144 |
| 36 resident + 1000 slots | **23.03** (24.93 in the full run) | 16.8 | 14.84 GB | 144/144 |
| 40 resident (all) | 27.43 | 24.2 | 16.25 GB (0.9 GB free: below the headroom rule) | 144/144 |

Full 871 with 36 resident + 1000 slots: p3 144/144, p1 201/201, p2 258/258 (max |dlogit| 5e-4), p4 268/268 = **871/871**; teacher-forced 19.7-21.3 tok/s (prompt speed, one token at a time), greedy decode 24.9 tok/s (p3, 32 tokens); no ring timeout (journal count 0); junction max 55 C. Longest wait-to-wait span 323 ms.

Device time per call now (`LB_Q4_GPUPROF=1`, per-call numbers; the ms/token column of that report divides by the wrong token count when a teacher-forced run precedes decode, so per token I multiply by layers): HC attn 105 us x 40, HC ffn 108 us x 40, delta-net mixer 293 us x 30, attention mixer 344 us x 10, resident MoE 239 us x 36, slot-path experts 323 us x 4 (+ 91 us route+shared), PLE 609 us, head 2240 us: about 34 ms of device time per token against ~40 ms wall, so decode is now device-bound, not latency-bound. Biggest items: delta-net mixer 8.8 ms, resident MoE 8.6 ms, HC blocks 8.5 ms, attention 3.4 ms, head 2.2 ms.

Not done: items 2 (batched prefill), 3 (chain-hang code review; PIPE stays 2), 4 (fusions), device-side expert lookup for the 4 remaining slot layers (they still wait for the router ids on the host, ~1.7 ms each, 6.8 ms/token); with the headroom rule they could not all be resident anyway unless the pool rounding (0.35 GB vs 0.31 GB per layer) is removed.

## Outside idea pass-along (operator, 2026-12-07) - UNVERIFIED claims, for planning only

Source: a Facebook post the operator screenshotted (author and hardware not visible in the screenshot). It claims
Qwen4-35B-A3B served by an engine it calls "NInfer" (Docker on WSL2, OpenAI-compatible API into an agent harness):
~42k tok/s prompt processing peak, ~970 tok/s short bursts, 400-550 tok/s sustained generation, 524,288-token
context with an FP8 KV cache in a 6 GiB GPU pool, prefix-reuse caching hitting 88-97 % in agent sessions,
single-stream, and "DFlash2" speculative decoding (draft window 7, drafts accepted 35-43 % of the time), which the
author says is where the 400-550 tok/s comes from. Sampling: temp 1.0 / top-p 0.95 / top-k 20, up to 64K output.
Nothing here is measured by us; the hardware is unknown (numbers like these imply a large modern GPU with FP8),
so do not compare tok/s with the MI25.

What transfers to lemonade-burn qwen4, in rough order of value for our agent workloads:
1. **Prefix reuse / KV checkpoints on the device path.** Agent sessions resend long prefixes; their 88-97 % hit
   rate says most prompt work is avoidable. Today the device path keeps only the one conversation it extends.
   Note qwen4 mixes attention (KV cache, prefix-reusable) with delta-net layers (recurrent state: reuse needs a
   state snapshot at the prefix boundary, like llama.cpp's checkpoints for hybrid models).
2. **Speculative decoding with the model's own MTP/nextn block** (in the GGUF, not run by us yet). A draft window
   of several tokens accepted ~35-45 % gives more tokens per verify step; verifying k drafts needs a batched
   (k-token) forward, which is the same work as batched prefill. Measure acceptance on our prompts before
   claiming a speed-up; greedy output must stay identical to non-speculative (871 check).
3. **Batched prefill** (already open item): 42k tok/s prompt says prefill is a batched-matmul job, not a
   one-token loop. Prerequisite for 2.
4. **KV precision**: FP8 KV is not available on Vega/Pascal; a q8_0 or f16 KV with the same pool idea (fixed GPU
   pool sized for long context) is the analogue. Context beyond 2048 also needs QSA on the device.

## Round 6: batched prefill, MTP speculative decoding, prefix reuse (c1 new MI25, 2026-12-07)

Power cap: every run in rounds 1-5 and the step-1 / prefix-reuse / first spec runs below were at **170 W**; the operator raised the new MI25 to **185 W** (sysfs, runtime only) during this round, so runs logged `cap_uW=185000000` / "power cap 185 W" are at 185 W. Therm logs now carry `pw_uW` (power1_input) and `cap_uW`; the runner stops and drops the cap to 170 W at junction >= 85 C. Junction max over this round: 59 C (170 W runs), 52 C so far at 185 W; power peak 153 W.

### Step 1: batched prefill (`DevModel::forward_batch`, `qwen4-gpu-check --batch N`)
Layer-major over a batch of up to 16 tokens (`LB_Q4_BATCH`): dense matvecs go through `qmvn` (4 tokens per launch, the weight row decoded once into 32 registers, x tiles of 1024 columns in shared memory), the HC rms / mix / combine, router, shared-expert silu, MoE combine and the (token, expert) pair launches of resident layers are one launch for the whole batch; delta-net, attention, PLE and the 4 slot-path layers still go token after token. Submissions stay short (two layers in flight as before).
Check: 871/871 top-1 vs the CPU path (p3 144, p1 201, p2 258, p4 268; max |dlogit| 5e-4), no ring timeout, junction max 51 C. (An 8-token / 1056-wide tile kernel made 1 workgroup per CU and was 3x slower than single tokens; a first bench without warm-up was dominated by shader compile; both fixed, see git log.)
Prompt tok/s, prefill only (no logits but the last), steady state excluding the first call (shader compile), batch 16 vs one token at a time:

| | p3 (144) | p1 (201) | p2 (258) | p4 (268) |
|---|---|---|---|---|
| one token at a time | 20.2 | 24.9 | 20.8 | 23.6 |
| batch 16 | 34.0 | 33.4 | 33.0 | 34.9 |
(whole run incl. first call: 19.0 / 23.6 / 20.0 / 22.8 -> 27.2 / 28.0 / 28.7 / 30.4). Teacher-forced with logits at every position: 19.3-22.8 -> 28-31 steady. Micro-bench (`LB_Q4_BENCHB=1`), 16 tokens through one matrix, 16 single launches vs batched: 1.0-1.5x only: the matvec kernels are bound by per-token dot work and latency, not by weight decoding, so sharing the decode buys little. A real GEMM-style tile (dequantised weight tile in shared memory, register-blocked outer product) is the next step for a large prefill gain.

### Step 2: MTP (nextn) speculative decoding
Block `blk.40` = attention + 256-expert MoE layer fed by `eh_proj([enorm(emb) ; hnorm(h_s)])` per hyper-connection stream, with its own head mixer, output matrix shared (math from qwen4exp.cpp `graph_mtp`; llama.cpp b12973 does run it: `common/speculative.cpp` draft-mtp, pairing (h_p, x_{p+1}) at position p+1).
(a) CPU `Model::mtp_step`, `qwen4-check mtp`; llama.cpp reference `qwen4_ref mtp` (tools/qwen4-ref). p3, 144 positions, MTP logits vs llama.cpp: top-1 130/144, mean |dlogit| 0.287 (trunk vs llama.cpp is 0.22), all 14 disagreements are near ties (llama.cpp top1-top2 margin 0.2-1.7); MTP top-1 equals the actual next token 74/143 (ours) vs 75/143 (llama.cpp).
Acceptance, simulated on the CPU path over the 4 x 96 generated tokens (cycle process: draft k, verify, advance by accepted + 1), P(draft j accepted | earlier ok): p1 0.58 / 0.19 / 0 / 0; p2 0.91 / 0.53 / 0.29 / 0.09; p3 0.67 / 0.20 / 0 / 0; p4 0.84 / 0.45 / 0.19 / 0.03. Tokens per verify step: k=1 1.58-1.90, k=2 1.79-2.44, k=3 1.79-2.74, k=4 1.79-2.82 (more drafts add little).
(b) device `DevMtp` (`LB_Q4_MTP=1`; experts uploaded as two buffers, one 450 MB buffer made the allocator keep a second staging copy: +2.2 GB instead of +0.5), `mtp_batch / mtp_catchup / mtp_draft`, rollback by device copies of the recurrent state (`snap_save/restore`) plus a replay of the accepted tokens when a draft is rejected. Device acceptance on p3 k=1 (96 tokens) 38/57 = exactly the CPU simulation.
(c) results, all at 185 W, greedy 64 tokens after p1..p4 (`qwen4-gpu-check --spec k --gen 64`, token stream compared with spec OFF): **output identical in all 20 runs**, no ring timeout, junction max 59 C, power peak 171 W. Decode tok/s spec OFF -> ON (acceptance of drafts, tokens per verify step):

| config | p1 | p2 | p3 | p4 |
|---|---|---|---|---|
| RES=34 k=1 | 22.5 -> 14.6 (57%, 1.57) | 19.5 -> 17.3 (94%, 1.94) | 19.4 -> 15.6 (70%, 1.70) | 20.4 -> 16.1 (78%, 1.78) |
| RES=34 k=2 | 21.3 -> 9.4 (38%, 1.75) | 21.1 -> 15.1 (76%, 2.52) | 19.8 -> 10.2 (40%, 1.80) | 19.8 -> 11.8 (58%, 2.13) |
| RES=34 k=3 | 22.0 -> 8.1 (25%, 1.75) | 20.8 -> 12.5 (59%, 2.74) | 19.5 -> 8.5 (27%, 1.80) | 21.4 -> 10.0 (44%, 2.29) |
| RES=36 k=1 | 21.3 -> 14.1 | 21.5 -> 19.1 | 20.0 -> 16.0 | 22.2 -> 17.0 |
| RES=36 k=2 | 21.5 -> 10.0 | 22.5 -> 15.7 | 21.1 -> 10.2 | (run) |
VRAM peak: RES=36 + MTP 15.6 GB (1.6 GB free, below the 2 GB rule), RES=34 + MTP 14.9 GB (2.3 GB free), no MTP RES=36 14.84 GB. Decode drops from ~21 to 15-24 tok/s without MTP ... (spec OFF column is the single-token path).
**Speculation is a net loss on this engine at every k.** Why (p3 k=1, 96 tokens): verify of 2 tokens 80 ms (a 2-token batch costs ~2 single tokens since the MoE and most matvec work scale with tokens), draft 8 ms, replay after a rejected draft 44 ms x 19 of 57 cycles, snapshot 1 ms, MTP catch-up 3 ms. A step produces 1.6-1.9 tokens for ~2.1 token-times. It would pay only with a verify batch much cheaper than k+1 single steps (a real GEMM-style batched kernel, step-1 follow-up) and replay-free rollback (per-token state snapshots or a recurrent state that can step back).

### Step 3: prefix reuse
`DevModel::checkpoint(len)` / `restore` (host copy of the 30 delta-net states, PLE history and the K/V cells 0..len; 89 MB at 487 tokens, 0.09 s to take, 0.14 s to restore), wired into the server `Decoder::checkpoint/rewind` for the device path (the server's existing prompt-cache logic then keeps checkpoints at the prompt end and 32 tokens before it); server prompts now run through `forward_batch`.
`qwen4-prefix` (engine only, 487-token shared context + 48-token user turn, 32-token answer, then a 40-token second turn whose history was re-rendered): from position 0 14.43 s, from the checkpoint 1.36 s (10.6x), last-position logits bit-identical (max |dlogit| 0). Server on c1 (`lbs --gpu`, 250-token first prompt + 24 new tokens, turn 2 292 tokens): cache ON turn 2 1.88 s (extends the kept session), re-rendered history 1.91 s (rewind to checkpoint); `LB_PROMPT_CACHE=0` 8.79 s and 8.05 s (4.7x / 4.2x, decode of 24 tokens ~1.2 s included in all). Turn 1 8.8 s (first request compiles the batched kernels).


## Two cards: MI25 + RX 6700 XT on c1 (2026-12-15, branch `fable/qwen4-two-card-2026-12-15`)

Reuses the `lb_qwen35::pipeline` design (a contiguous layer range per card, last card holds the head, the activation crosses cards through
the host) with the wgpu card picker of ENGINE_VULKAN 10.3. What crosses here is the hyper-connection state, 4 x 2048 floats a token.
`DevModel::new_range` (one card's layers), `lb_qwen4::pipe::Pipe`; `LB_Q4_CARDS=bus:0000:23:00.0,bus:0000:0c:00.0 LB_Q4_SPLIT=10,30`.
`qwen4-gpu-check` and `lemonade-burn-server --features qwen4-vulkan` take the pipe when `LB_Q4_CARDS` is set. Hard rule kept: never both MI25s
(23:00.0 and 2a:00.0) at once; 2a:00.0 was not opened. Model and binaries read from t440 over the link (`/mnt/t440/models`, `/mnt/t440/data`),
results on c1 `/mnt/models/q4split-20261215/out`, copies in t440 `/mnt/fast/q4split-20261215/out`. Thermal guard (stop at 85 C junction / 80 C edge)
never fired; no amdgpu ring timeout in the kernel log over all runs.

Correctness (teacher-forced vs the CPU path, `qwen4-check compare`): split 10/30: p1 201/201, p2 258/258 (max |dlogit| 2e-4), p4 268/268, p3 144/144
= **871/871**; split 20/20 p3 144/144; batched (`--batch 16`) p3 144/144. Server: same chat twice, identical text, correct code.

Speed (UD-IQ2_M, p3, all 40 layers resident across the two cards, DPM auto, power cap 185 W on the MI25):

| config | teacher-forced tok/s | greedy decode tok/s | batched prompt tok/s |
|---|---|---|---|
| MI25 alone, 36 resident + 1000 slots, model over NFS | 5.8 | 16.3 (32 tok) | |
| MI25 alone, 40 resident (0.9 GB free: below the headroom rule; control only) | 24.2 | **26.6** (64 tok) | |
| MI25 20 + 6700 XT 20 | 14.6 | 15.8 | |
| MI25 30 + 6700 XT 10 | 14.9 | 16.3 | |
| MI25 10 + 6700 XT 30 | 17.3 | 17.4 (32), 18.4 (256) | **47.2** (after the first chunk; one MI25 in round 6: 33-35) |
| server, 10/30, 41-token prompt + 71 tokens | | 4.8 s a request end to end | |

Why decode is slower on two cards than on one (measured, read only): sampling `pp_dpm_sclk` / `pp_dpm_mclk` / `gpu_busy_percent` every 0.5 s during the
10/30 decode, the MI25 sat at **852 MHz core and 167 MHz memory** (of 1500 / 945) and the 6700 XT jumped 500-2660 MHz; package power 5-43 W
against 142 W for the one-card run. Each card waits while the other works, so the DPM governor never clocks either up. Round 3 measured the
same governor cost on one card (~30 %) and that `power_dpm_force_performance_level=high` removes it. Not tried here: that is a clock-policy change,
run before only as an operator-approved test. Other open items: the 6700 XT reports subgroup width 64 to wgpu, so it also takes the portable
delta-net kernel; the 2.2 GB of dense weights and the 6700 XT's 12 GB would also hold the UD-Q4_K_XL file's layers only if the split moves more
layers to the MI25 (not measured).

### Clock test (operator OK 2026-12-15: "upcap the mi25 power as long as you have a temp guard")

`/mnt/models/q4split-20261215/clk-test.sh` on c1: MI25 `power1_cap` 185 -> 260 W and `power_dpm_force_performance_level=high`, 6700 XT level `high`
(cap left at 203 W); a trap restores auto / 185 W / 203 W on any exit (checked by cat afterwards); guard tightened to stop at 80 C junction / 75 C edge.
p3, all 40 layers resident, greedy 256 tokens; every run p3 144/144 vs the CPU path, max |dlogit| 1e-4; guard never fired, no ring timeout.

| split (MI25 / 6700 XT) | DPM auto: decode tok/s | high: teacher-forced | high: decode tok/s | peak junction / power (MI25) |
|---|---|---|---|---|
| 10 / 30 | 18.4 | 18.6 | 20.4 | 37 C / 60 W |
| 20 / 20 | 15.8 (32 tok) | 19.1 | **21.9** | 44 C / 86 W |
| 30 / 10 | 16.3 (32 tok) | 18.8 | 19.6 | 46 C / 86 W |

With `high` the MI25 holds 1500 MHz / 945 MHz throughout; the 6700 XT's core clock still drops between bursts (500-1655 MHz, mclk 1000). Two cards
still decode slower than one MI25 with all 40 layers (26.6 tok/s at DPM auto): the cards run one after the other, each token pays two host hops, and
the 6700 XT is not faster per layer (portable delta-net, subgroup width 64, core clock dropping). The pair's gains are prompt speed (47 tok/s batched)
and room: 28 GB for files that do not fit one card.

## Round 7: per-expert residency, streaming, q8_0 KV (branch `fable/engine-qwen4-expert-stream-2026-12-07`, 2026-12-07)

Prior art read, nothing copied: Strata (Niko1221/Strata, MIT) and PolyStrata / Nauti-Strata (VecSzn/PolyStrata, MIT, both "Copyright (c) 2026 Niko1221 and the Strata
contributors" plus VecSzn): hot experts in VRAM by a routing profile, cold experts from host RAM, a CPU lane. MIT would allow copying with the notice; I wrote this
from the idea alone (their code is C++/CUDA, ours is Rust/CubeCL), so no licence text is carried over. Lemonade-burn is dual MIT/Apache-2.0.

### What was built (all in `crates/lb-qwen4/src/dev.rs`, `crates/lb-q4-gpu`; defaults unchanged)
* `LB_Q4_PROFILE_OUT=file`: every run counts the router's picks of the slot-path layers (layer x expert u32 file, "LBQ4PRF1"); several runs add up. Record one with
  `LB_Q4_RES=0 LB_Q4_SLOTS=8000 LB_Q4_PREFILL_ONLY=1 qwen4-gpu-check --tokens a.u32,b.u32 --batch 16 ...` (several token files = several sequences in one load).
* `LB_Q4_EXPERT_MB=N` + `LB_Q4_PROFILE=file`: per-expert VRAM budget. The hottest experts by the profile are PINNED, one compact buffer per layer (+ `n_used` staging
  slots for the token's misses, + a small LRU ring `LB_Q4_COLD_SLOTS` for the batched path). Misses are packed straight into the staging slots (one host copy) and
  written asynchronously; the layer then runs the same three multi-expert launches as a resident layer (the host rewrites the id list with buffer positions).
  Without these variables nothing changes. First version (commit bcf1de7) used one 1.25 MB slot per expert; second (1b79150) the per-layer buffer.
* Slot ring: misses of a layer are packed on all cores (rayon) and queued together; `Gpu::write_u32_owned` and `pack_slot` remove two 1.25 MB host copies per miss.
* `LB_Q4_KV=q8`: K and V of the attention layers as q8_0 (int8 x 32 with an f32 scale: 8.5 bits a value) with q8 prep / scores / softmax / output kernels
  (`qw_attention_q8`; head_dim 256 only; checkpoints / prefix reuse / MTP rollback refuse it). `LB_Q4_KV_SELFTEST=1` (no model): attention output q8 vs f32 on random data.
* `LB_Q4_BENCH_STREAM=1`: pack / copy / host-CPU-compute time of one cold expert on the machine at hand.
* `qwen4-gpu-check --tokens a,b,c,d --refs ra,rb,rc,rd`: several sequences in one model load, with top-1 agreement and logit deltas printed against reference logits.

### Measured: c1 MI25 (23:00.0, RADV, 170 W cap, DPM untouched, LB_Q4_PIPE=2, one card at a time, 0 ring timeouts in the journal after every run, no safety stop)
Model UD-IQ2_M (experts 12.8 GB = 10240 x ~1.25 MB; dense + state 1.97 GB). Test prompts p1..p4 (871 positions), teacher-forced vs the CPU path, then 48 greedy tokens after each.
"Expert MB" = card memory given to experts. Decode tok/s = the four 48-token runs (p1, p2, p3, p4). Every row below passed **871/871** top-1 vs the CPU path, max |dlogit| 4.8e-4
(f32 KV). The routing profile (pins) was recorded on four other texts (docs, code, 2.4k tokens), not on p1..p4.

| expert MB | config | decode tok/s | picks missed (of 341k) |
|---|---|---|---|
| ~12000 | whole layers: RES=38 + 130 slots | 22.4-24.2 | 3241 (0.9%) |
| ~12000 | whole layers RES=34 + 1000-slot LRU ring | 20.1-21.9 | 2367 (0.7%) |
| ~12000 | pinned per expert (v1, separate slots) | 8.0-9.2 | 1274 (0.4%) |
| ~12000 | pinned per expert, per-layer buffer (v2) | 7.4-8.6 (a 9.25 outlier in the p2-profile run, which overlapped a model load by mistake for ~1 min: do not cite) | 13604 (4.0%) |
| ~8000 | whole layers RES=25 + 130 slots | 7.1-7.8 | 71788 |
| ~8000 | **whole layers RES=19 + 1500-slot LRU ring** | **9.7-10.9** | 19462 (5.7%) |
| ~8000 | RES=12 + 3400-slot ring | 8.5-9.7 | 14957 (4.4%) |
| ~8000 | LRU ring only, 6400 slots, all 40 layers | 7.3-8.3 | 15465 (4.5%) |
| ~8000 | pinned per expert (v1) | 4.8-5.7 | 72431 (21%) |
| ~8000 | pinned per expert (v2) | 2.9-4.5 | 112454 (33%) |
| ~6000 | **RES=10 + 2300-slot ring** | **7.6-10.1** | 26437 (7.7%) |
| ~6000 | whole layers RES=19 + 130 slots | 4.1-5.6 | 179256 |
| ~6000 | pinned per expert (v1) | 3.8-5.3 | 156534 (46%) |

q8_0 KV (12 GB pinned v1 config, decode 8.5-9.6 tok/s): top-1 vs the f32-KV CPU path **844/871 (96.9%)** (p1 193/201, p2 256/258, p3 135/144, p4 260/268), mean |dlogit|
0.12, max 24.8 (one position of p2; the CPU path vs llama.cpp has the same 5-24 max on p2). The attention kernel itself is right: `LB_Q4_KV_SELFTEST` gives 0.51% relative L2
(worst 0.64%) over 96 positions on the MI25, the expected size of q8_0 noise, so the lost top-1 agreement is this model's sensitivity (near ties, 10 attention layers), not a bug.
The reference here is f32 KV, not f16 (not measured against f16). VRAM: per position and attention layer K+V is 2 x 2 heads x 256 = 1024 values: 4096 B in f32, 2048 B in f16,
1152 B in q8_0 (72% less than f32, 44% less than f16). With 10 attention layers: 41 KB / 20 KB / 11.5 KB per position; at the device cap of 2048 that is 84 MB / 42 MB / 24 MB.
Against 12.8 GB of experts this is small at 2048 context; it matters only once the device path gets long context (it is capped at 2048 today). **q8 KV is a memory option, not free.**

### What this says (MI25, measured)
1. **Host round trips, not copy bandwidth or hit rate, set the speed.** A resident layer needs no read-back and is queued ahead of the card (PIPE=2). Any layer whose
   experts are chosen by the host costs ~2-3 ms more (route read-back, then encode, then wait). 40 such layers = 8 tok/s however good the hit rate: pinned-per-expert at
   12 GB (0.4% misses) is 8.5 tok/s against 23 for whole layers, with the same bytes on the card.
2. **A static profile from other texts generalises badly**: it claimed 93-98% of its own picks at 6-8 GB, and held-out p1..p4 missed 21-46%. A plain LRU ring at the same
   budget missed 4.5% (it adapts to the prompt). Pinned experts have no cache for their misses in v2 (33% vs 21% for v1, which had the ring).
3. **Best use of a budget today: whole layers resident + an LRU ring for the rest** (9.7-10.9 tok/s at 8 GB, vs 7.3-8.3 ring only and 7.1-7.8 whole layers with a tiny ring).
   The per-expert pin is correct (871/871) but is not a win on this engine as built; keep it off. What would make it win is a sync-free pinned layer: detect a miss on the device
   (an id remap kernel + flag) and redo the token from the recurrent-state snapshot (`snap_save/snap_restore`, 0.1 ms of copying). That only pays if a token almost never
   misses; at the measured 0.4% per pick, 320 picks a token give a miss in ~70% of tokens, so it needs near-complete coverage, i.e. the whole 12.8 GB. Not built.
4. **The CPU lane does not pay on this host class** (`LB_Q4_BENCH_STREAM`): see below.

### CPU lane and copy cost (`LB_Q4_BENCH_STREAM=1`, one 1.25 MB expert, layer 20)
| host | pack into slot words | copy to the card (blocking) | 8 queued, one wait | host CPU computes the expert |
|---|---|---|---|---|
| t440 (P100 Vulkan, 48 threads) | 0.21 ms | 0.53 ms (2.4 GB/s) | 0.58 ms | 19.2 ms on 1 thread; 8 experts on 48 threads 3.7 ms each |
| c1 (MI25, E5-2680 v2, 40 threads, no AVX2) | 0.28 ms | 1.01 ms (1.2 GB/s) | 0.93 ms (1.3 GB/s) | 16.6 ms on 1 thread; 8 experts on 40 threads 3.4 ms each |
Computing a cold expert on the CPU is 3-30x slower than copying it, on both hosts. A CPU lane (Strata's) wins only where the host-to-card path is slower than ~0.1 GB/s
per core of expert compute, e.g. a 1070 on a single-channel DDR3 box. Not built for this engine; the number says do not.
The copy path is far below PCIe 3.0 x16 (~12 GB/s): one `write` of 1.25 MB per expert is latency-bound (c1 1.0 ms, 2 of those ms are not bandwidth). A batched / larger-chunk
upload is the way to a faster ring; measured misses per token at 8 GB are ~22 experts (28 MB), i.e. ~20-30 ms of the ~95 ms token on c1.

### c1 RAM bandwidth (ML350p Gen8, 2 x E5-2680 v2, 106 GB seen at 2026-12-07 10:00; STREAM-style triad / read-sum over 3 x 800 MB, OpenMP)
Per NUMA node (10 threads): triad 11.1 GB/s, read 16.2-16.3 GB/s; one thread 9.3-9.9 triad / 12-13.7 read; both nodes at once or 40 threads: triad 22.0, read 31.9 GB/s;
a node-1 CPU reading node-0 memory: the same 11.1 / 16.1 (the interconnect is not the limit). The card sits on node 1 (MI25s) or node 0 (6700 XT).
Streaming floor if every expert came from host RAM (400 MB per token = 8 experts x 40 layers x 1.25 MB): 400 MB / 16 GB/s = 25 ms (40 tok/s) from one node; but the copy
path measured above (1.3 GB/s) gives 310 ms (3.2 tok/s). So on c1 the card-copy path, not RAM, is the floor, by ~12x. The 40x gap of Nauti-Strata on the 1070 was not this.

### 6700 XT (c1 0c:00.0, RADV, 203 W cap untouched, 12 GB; reported subgroup width 64 so the portable delta-net kernel runs), same checks
| expert MB | config | decode tok/s | 871 top-1 |
|---|---|---|---|
| ~8000 | RES=19 + 1500-slot ring | 7.6-9.2 | 871/871, max dlogit 4.5e-4 |
| ~5000 | RES=8 + 1800-slot ring | 6.3-8.6 | 871/871 |
(MI25 at the same ~8 GB config: 9.7-10.9.) Junction max 28 C during these runs (short), MI25 50 C max on the 12 GB whole-layer run. No ring timeout in the journal at any point.

## Round 8: checkpoint to a file, hand-off between cards and machines (branch `fable/engine-qwen4-handoff-2026-12-10`, 2026-12-10)

Operator questions behind it: can the prompt be read on one card and decoded on another, does passing that state over the network cost
much, and can long reads be saved to disk and reused. Everything in the tables is measured; figures marked "estimate" are arithmetic on
the measured bytes per token and are not runs.

### What was built
* `DevCheckpoint::write_to` / `read_from` (`crates/lb-qwen4/src/dev.rs`): "LBQ4CKP1", then the delta-net state and PLE history as f32 and
  the K/V cells in the encoding asked for. `KvEnc`: `F32` (as on the card), `F16`, `Q8` (ggml q8_0: blocks of 32, f16 scale + 32 int8,
  8.5 bits a value). f16 and q8 are file encodings only: the restored cache on the card is f32 holding the rounded values. The on-card
  q8 cache (`LB_Q4_KV=q8`) still refuses checkpoints.
* `DevModel::check_fits`: a checkpoint from another model shape or a longer context is refused before `restore` writes anything.
* `qwen4-handoff --mode prefill | resume | local` (`src/bin/qwen4-handoff.rs`). `prefill` runs the first N-1 prompt tokens (batch 16),
  takes the checkpoint and writes "LBQ4HND1" + the N token ids + the checkpoint, one file per `--kv` value. `resume` restores it on any
  card, runs the last prompt token and greedy-decodes. `local` is the same work on one card with no checkpoint: the reference.
* Unit tests `dev::ckp_tests` (4): f32 file bit-exact, f16 / q8 bounds with the fixed state untouched, ggml q8_0 rounding on a known
  block, foreign and cut files refused. `cargo test --release --features cuda -p lb-qwen4 --lib ckp_tests`.

### Runs (UD-IQ2_M, prompt = the first 1,984 tokens of docs/WORK_TO_WEIGHTS.md, 48 greedy tokens, CUDA build, f32 K/V on the card)
Scripts and logs: `/data/builds/lb-qwen4-handoff-run/` (`run_t440b.sh`, `run_node.sh`, `t440_run2.log`, `c2_run1.log`, `c2_run2.log`,
`c4_run1.log`, `c4_run2.log`). `LB_Q4_RES` = expert layers resident on the card; the rest go through the slot ring.

| card (host) | RES + ring | prefill tok/s (1,983 tokens) | decode tok/s (48) | expert misses in the run | host load |
|---|---|---|---|---|---|
| Tesla P100 16 GB (t440, AF:00.0) | 36 + 652 slots | 54.8 and 61.3 | 27.1 | 1,400 of 66,272 picks | 28-30 (other jobs) |
| Tesla P100 16 GB (c4, AF:00.0, model over NFS / 25G) | 36 + 689 slots | 49.2 (first process, cold page cache) and 60.5 | 25.6 | 1,234 | 2-5 |
| RTX 2060 12 GB (c2, 03:00.0, PCIe Gen3 x4; 728 MiB held by another process) | 26 + 768 slots | 26.2 and 27.8 | 13.3 | 43,898 of 231,952 | 3-8 (a Strata seat on the T10 shares the 8 cores) |

The three `local` runs give **bit-identical logits on all 48 positions** (P100 t440 = P100 c4 = RTX 2060): the CUDA device path is
deterministic across sm_60 and sm_75 and across hosts.

The 12 GB card reads the prompt at half the P100's rate here. With 10 fewer resident layers it misses 31 times as often (19 % of picks
against 2 %), on a host with 8 AVX-only cores and a x4 link. Which of the three costs most was not separated. It is not evidence about
the card's arithmetic: no run had all experts resident on it (IQ2_M experts are 12.8 GB).

State size (all three cards wrote byte-identical files for each encoding):

| K/V in the file | file for 1,983 tokens | per token | resumed run vs the same card's `local` run (48 tokens) |
|---|---|---|---|
| f32 | 150,340,020 B | 40,960 B | 48/48 ids, logits bit-identical |
| f16 | 109,728,180 B | 20,480 B | 48/48 ids, max abs logit diff 0.253, mean 0.0012 |
| q8_0 | 90,691,380 B | 10,880 B | 48/48 ids, max abs logit diff 1.44, mean 0.053 |

Fixed part: 69.11 MB (30 delta-net states + PLE history), whatever the length. The agreement row is the same to the printed digit for
the same-card hand-off on the t440 P100 and for the cross-machine one (prefill on c2's RTX 2060, resume on c4's P100). The reverse
(P100 state resumed on the RTX 2060, f32) is also bit-identical. 48 tokens after one prompt is a small sample: it shows the state
moves intact, not how often q8_0 flips a token over long generations (round 7 measured the on-card q8 cache at 96.9 % top-1 against f32).

Times for the 1,983-token state:

| step | time |
|---|---|
| read the state back from the card (`checkpoint`) | 0.10-0.15 s |
| encode + write + sync, local disk (t440) | 0.11 s f32, 0.17 s f16, 0.22 s q8 |
| encode + write + sync from c2 to t440 over NFS on 1 GbE | 1.41 s f32, 1.15 s f16, 0.96 s q8 |
| read the file on c2 from t440 over NFS on 1 GbE (uncached copy, t440 side in RAM) | 1.31 s f32, 0.97 s f16, 0.78 s q8 (113-116 MB/s) |
| read + decode the file, local or 25G | 0.18-0.64 s f32, 0.50-0.51 s f16, 0.41-0.42 s q8 |
| `restore` to the card | 0.09-0.18 s |

So a hand-off of this prompt over 1 GbE costs about 1.3-2.2 s end to end with f16, against 32-40 s to read the prompt on a P100 with
this engine (4-7 %). The 25G path was only exercised as c4's NFS mount (the file read is inside the 0.42-0.64 s row); it was not timed
on its own.

A resumed process starts with an empty expert ring: decode over the first 48 tokens was 23.4-24.8 tok/s on the P100 (25.6 `local`) and
5.0 tok/s on the RTX 2060 (13.3 `local`).

One failure worth recording: two `qwen4-handoff` processes on one P100 (two sessions, same minute) both died with "out of device memory
allocating 351272960 bytes" during the first batched pass. Alone, the same setting (RES 36, 12 GB of experts) fits. The scripts now
wait while another `qwen4-handoff` is alive.

### What this says
1. Moving the read costs little: the state is 69 MB + 20.5 KB a token at f16, and 1 GbE moves it at about 115 MB/s. Estimates from the
   measured bytes: 8k tokens 233 MB (about 2 s on 1 GbE), 32k tokens 724 MB (about 6.3 s). Not runs: the device path stops at 2,048.
2. A prefill split only pays when the reading card is much faster than the decoding card. On this engine today the 12 GB RTX is the
   slower reader, so the split is a loss here until (a) the prefill is a real batched GEMM (round 6, step 1 note) and (b) the reading
   card holds the experts it needs.
3. A saved read is reusable only as the exact start of a prompt (the delta-net state is a function of the whole prefix); two saved
   reads cannot be joined.
4. Long context. The GGUF says `context_length = 1048576`; the indexer keeps 512 blocks of 4 cells per attention layer. Estimates for
   1,048,576 tokens from the measured per-token bytes: K/V 21.5 GB f16 or 11.4 GB q8_0, pooled indexer keys 128 values per 4 tokens per
   attention layer = 1.34 GB f32 for the 10 layers. None of it is built on the device: `cap` is 2,048 and attention is dense.
   **Operator rule (2026-12-10): the long-context attention over a quantized K/V must gather the selected cells, not run the whole cache
   through a mask.** llama.cpp b12973 does the second (`build_qsa_sel` result passed to `build_attn_mha` as `kq_mask_qsa` over the full
   K/V view); `qsa.rs` on our CPU path already returns the cell list. The device version is to be index-list kernels over a q8_0 cache,
   compared with f16 / f32 caches and with llama.cpp's masked path for agreement.

### Round 8, later the same day: T10, AMD cards, read on one card and decode on another, a portability fault, the long-context CPU check

Same prompt, same tool. Operator asks: numbers for the T10 ("T4") and the AMD cards, and "just the read on it, the rest on a P100 or
another card". Logs in the same folder: `c2_t10_run1.log`, `c2_run3.log`, `c1_run1.log`, `c1_run2.log`, `c4_run3.log`,
`xpath_run1.log` .. `xpath_run3.log`.

| card (host, backend) | RES + ring | prefill tok/s | decode tok/s (48) | note |
|---|---|---|---|---|
| Tesla T10 16 GB (c2, CUDA) | 36 + 689 | 82.8, 83.2, 86.5 | 40.0 | c2 = 8 AVX-only cores; the card is on a x16 link |
| RTX 2060 12 GB (c2, CUDA), host CPU free | 26 + 768 | 35.1 | 25.3 | the earlier 26-28 / 13.3 shared the 8 cores with a Strata seat |
| Instinct MI25 16 GB (c1, wgpu / RADV, 170 W cap) | 36 + 689 | 27.7 | 13.4 | host threads on node 0, card on node 1; junction max 55 C, 149 W |
| RX 6700 XT 12 GB (c1, wgpu / RADV) | 26 + 768 | 12.5 | 8.0 | junction max 33 C, 78 W |

T10 against a P100 at the same setting: 1.4-1.7x on prefill, 1.5x on decode, and the T10's logits and hand-off files are bit-identical to
the P100's. The 12 GB cards (26 resident layers) miss about 43,900 picks during the prompt against about 1,200 with 36 layers.
The AMD cards give the same 48 ids as the CUDA cards; logits differ (max abs 0.032 on the 6700 XT, 1.60 on the MI25, mean 0.0006 and
0.062). The MI25's larger difference is unexplained. Its decode here (13.4) is below round 7's 22-24 tok/s, which was measured after
prompts of 144-268 tokens; this run decodes at position 1,984 with dense attention. Not separated.

**Read on the T10, decode on a P100** (c2 -> file on t440 over 1 GbE NFS -> c4 over 25G NFS), 1,983 prompt tokens + 48 decoded, model
load excluded from every row:

| layout | read | hand-off | first logits + 48 tokens | total |
|---|---|---|---|---|
| P100 does everything (c4) | 32.8 s | - | 1.7 + 1.9 s | 36.4 s |
| T10 reads, P100 decodes (f32 file) | 23.8 s | 0.08 + 1.38 + 0.70 + 0.16 = 2.3 s | 2.0 + 1.9 s | 30.1 s |
| T10 does everything (c2) | 24.0 s | - | 1.0 + 1.2 s | 26.1 s |

The split is 1.21x the P100 alone; the P100's 48 ids and logits are bit-identical to its own `local` run (f16 file: 48/48 ids, max abs
logit diff 0.25). The T10 alone is faster than the split for one request because it also decodes faster. The split is for the case
where the reading card is the scarce one. (One f16 read on c4 took 2.9 s against 0.5 s before; not investigated.)

**Fault found and fixed: a state saved on the fused-kernel path resumed wrong on the portable path.** A P100 state resumed on either
AMD card gave a different first token (max abs logit diff 19.5). It reproduces on one NVIDIA card with `LB_Q4_DN_SIMPLE=1` (17.8),
so no AMD card is needed to test it. Two layout differences between the delta-net kernels, both now removed in `checkpoint` / `restore`:
1. conv state: the fused kernel double-buffers `st2` (after `len` tokens the live copy is half `len % 2`), the portable kernel shifts in
   place in half 0. A checkpoint now carries the live copy in both halves.
2. recurrent state: fused `[head][i][j]`, portable `[head][j][i]`. A checkpoint now carries the fused layout; the portable path
   transposes on the way out and in.
The first fix alone was built, tested across the two paths and still failed (0/48 ids); only the cross-path run showed the second
difference. File magic is now "LBQ4CKP2"; "LBQ4CKP1" files (fused path only, written on 2026-12-10) are made canonical when read.
After both fixes, T10 with the two kernels: fused state -> portable resume 48/48 ids, max abs logit diff 2.0e-5; portable state -> fused
resume 48/48, 1.9e-5 (the two kernels' own `local` runs differ by 1.7e-5); same-path resumes stay bit-identical.
Unit tests: `conv_state_is_made_canonical`, `head_blocks_transpose_in_place` (6 in `ckp_tests` now).
Checked on the real AMD case afterwards: a T10 state (CUDA, fused kernel) resumed on the RX 6700 XT (wgpu / RADV, portable kernel,
subgroup width 64) gives 48/48 ids, max abs logit diff 1.6e-4 against the T10's own `local` run and 0.032 against the 6700 XT's
(the 6700 XT's own `local` run differs from the T10's by the same 0.032, so the resumed run follows the card that read the prompt).
Not rechecked: the MI25, and the AMD -> NVIDIA direction on real AMD hardware (covered only by the two-kernel run on the T10).

A second, smaller fault: a logits file written from c2 to the NFS share came out 13 rows short (33 MiB exactly) with no error printed.
`qwen4-handoff` now syncs the logits and ids files and fails loudly; the state file was already synced. The next run from c2 did fail
that sync with "Input/output error (os error 5)": c2 mounts t440's `/data` as NFS v3 `soft,timeo=50,retrans=2`, so a slow answer from a
loaded t440 becomes EIO on the client, and without a sync the data is dropped silently. For hand-off files over that mount: always sync
(done), and retry or use a socket if this becomes a seat.

**Long context, CPU path against llama.cpp (first run of the selection branch).** 2,600 tokens of the same document, llama.cpp b12973
teacher-forced (ubatch 32) against `qwen4-check logits` (`run_qsa_cpu.sh`, logits `long2600.ref.f32` / `long2600.rs.f32`):

| positions | top-1 agreement | mean abs logit diff | max |
|---|---|---|---|
| 0..2047 (attention dense in both) | 1899 / 2048 = 92.7 % | 0.214 | 7.4 |
| 2048..2599 (ours gathers 512 blocks + tail; llama.cpp masks the whole cache) | 519 / 552 = 94.0 % | 0.219 | 10.9 |

No step at the boundary: `qsa.rs` selects the same cells llama.cpp's mask keeps, to within the difference the two engines already have
below 2,048 (activation rounding in llama.cpp, see "Measured results"). 552 positions and one document; nothing longer was run
(the CPU path does about 1 token/s). This is the reference the device gather kernels will be checked against.

**c1.** The machine logged corrected machine checks on Processor 2 at boot (as on earlier boots), about 25-40 kernel log lines a minute
idle and during the RX 6700 XT run, and 865-1,402 a minute during the three minutes the MI25 ran (EDAC mc1 0 -> 251 corrected). About
five minutes after the MI25 run ended the iLO logged "Uncorrectable Memory Error (Processor 2, Memory Module 1)" and c1 reset. It came
back with 106 GB instead of 149 GB and no machine checks. No MI25 run was repeated.
Correction (same day, after a second test): the MI25 was not the cause. With all DIMMs in use c1's corrected-error storm starts about
ten minutes after every boot, load or no load (an idle boot at 05:05Z shows the same 850-1,500 lines a minute from minute 10); the MI25
run above simply began at that minute. A repeat with the full 149 GB (12:12Z, two runs: prefill 24.9 and 28.0 tok/s, decode 13.4,
junction max 56 C) saw the same storm start at minute 10 and continue ten minutes after the load ended, with no reset. The boot with
the firmware's map-out (106 GB) logged no machine check in 70 minutes.

## Round 9: long context on the device, QSA as a gather (branch `fable/engine-qwen4-handoff-2026-12-10`, 2026-12-10)

The device path was capped at 2,048 tokens because its attention was dense. It now runs any `--cap`: beyond the model's selection
budget (2,048 cells) each attention layer attends to the selected cells only. Operator rule: gather, not a mask (round 8, point 4).

### What was built
* `lb-q4-gpu/src/qwen_ops.rs`, section "QSA": `qsa_key_kernel` (the token's indexer key into a ring of the current block; on the
  block's last token the pooled key: mean in token order, RMS norm, NEOX rotation to the block's first position), `qsa_query_kernel`
  + `qsa_score_kernel` (`sum_h relu(q_h . pool_j) / sqrt(128)` for every complete block), `qsa_attn_sel_kernel` and
  `qsa_attn_sel_q8_kernel` (softmax attention over a LIST of cells; f32 and q8_0 caches). All portable (no plane ops); indexer key
  length 128 only. The attention kernels read `sel[0..n]` cells and nothing else.
* `lb-qwen4/src/dev.rs`: `DIdx` per attention layer when `cap` is above the budget (indexer weights, ring, pooled keys
  `[cap / 4][128]`, the selection list); `DevModel::attn_qsa` used by the single-token and the batched forward. Dense attention while
  the complete blocks fit the budget; beyond: scores on the card, ONE read-back per attention layer, the host picks the blocks with
  `qsa::cells_from_scores` (the function the CPU path now calls too, so both select identically from equal scores), the list goes back
  and the gather kernel runs. A model built with `cap` within the budget has none of this and runs exactly the old code.
* Checkpoints carry the indexer state (file magic "LBQ4CKP3", fourth section; f32 always: it decides which cells are read and is 1/32
  of the K/V bytes). `check_fits` refuses a long-context restore of a checkpoint without it.
* Test and diagnostic switches (never set in service): `LB_Q4_QSA_TOPK=N` shrinks the selection budget so the sparse branch runs on
  short sequences, on the CPU path and the device alike; `LB_Q4_TRACE_ROUTE=<gap>` (CPU) prints expert-routing decisions whose 8th and
  9th router logits are closer than the gap; `LB_Q4_TRACE_SEL=<gap>` (device) the same for the block selection.
* Not built: MTP with a long context (refused), checkpoints of an ON-CARD q8 cache (refused as before), top-k on the card (the
  read-back), a plane-op version of the gather kernel.

### Checks (c2 Tesla T10, CUDA unless stated; logs `qsa_dev_run1..4.log`, `dev_vs_cpu_run1..2.log`, `route_trace*.log` in the run folder)
| check | result |
|---|---|
| budget cut to 64 cells, p1..p4 (871 positions, 6,030 gathered attention steps), one token at a time, vs the CPU path with the same budget | **871 / 871 top-1, max abs logit diff 2.1e-4**, mean 2.7e-6 |
| the same in batches of 16 | 870 / 871; the one miss explained below (a routing tie, not the gather) |
| the same through the wgpu / Vulkan build with the portable delta-net and the generic attention kernel (the code path AMD cards take), p3 | 144 / 144, max 1.5e-4 (single) and 1.6e-4 (batched) |
| REAL budget, 2,600 tokens, `--cap 4096`, vs the CPU path: positions 0..2047 (dense) | 2,026 / 2,048 = 98.9 %, mean abs logit diff 0.04 from position 322 on (see below), bit-level equal before |
| the same, positions 2,048..2,599 (gathered) | 545 / 552 = 98.7 %, mean 0.04: no change at the boundary |
| the same run against llama.cpp b12973 | 92.7 % below 2,048 and 93.8 % above (the CPU path: 92.7 % and 94.0 %) |
| q8_0 cache + gather, budget 64, p3, vs CPU (f32) with the same budget | 137 / 144, mean 0.147 |
| q8_0 cache, dense, p3, vs CPU (f32) dense: the q8 noise level with no selection | 135 / 144, mean 0.142 (round 7 measured the same) |
| q8_0 cache, real budget, 2,600 tokens, vs CPU (f32) | 2,503 / 2,600 = 96.3 %, mean 0.12 |
| save and resume past the budget: 2,500-token prompt, `--cap 4096`, 48 tokens | f32 file: 48 / 48 ids, logits bit-identical. f16 file: 48 / 48 ids. q8 file: the first 37 tokens equal, then a different token |

State at 2,499 tokens: 69.13 MB fixed + 42,238 B a token as f32 (40,960 K/V + 1,280 pooled indexer keys); files 174.7 MB (f32),
123.5 MB (f16), 99.5 MB (q8).

### Two things the comparisons showed that are NOT faults
* Device and CPU logits agree to float noise (max 3.9e-4) up to position 321 of the long sequence and differ by about 0.04 from 322 on.
  The same happens with the generic attention kernel, with the portable delta-net kernel, with 1,024 expert slots (no eviction) and
  with 200 (4,110 misses): it is none of those. `LB_Q4_TRACE_ROUTE` on the CPU: token 322, layer 13, expert 38 (router logit
  -4.599567) is in and expert 198 (-4.599573) is out, a gap of 5.2e-6. The device's rounding takes the other one, and the recurrent
  state carries the difference from there. Two experts the router rates equal; neither run is wrong.
* The single batched miss: p2 with budget 64 departs from the single-token run at token 95 when that token is the last of its batch
  (batch 3, 8, 16) and not when it is the first (batch 5). No selection near-tie there (`LB_Q4_TRACE_SEL`). `LB_Q4_TRACE_ROUTE`:
  token 95, layer 16, experts 241 and 36 at -4.649539 and -4.649541, gap 1.9e-6. The batched matvec rounds a token differently by its
  place in the batch.
  Consequence for testing: on long sequences device-vs-CPU agreement is bounded by these ties (about 99 %), so kernel checks belong on
  sequences shorter than the first tie, or with the budget override, as above.

### Speed (T10, IQ2_M, 36 resident layers; measured, nothing tuned in the gather)
* teacher-forced 2,600 tokens, `--cap 4096`: 34.2 tok/s one token at a time, 53.6 tok/s in batches of 16.
* 2,500-token prompt read in batches: 69 tok/s (the last 450 tokens gather). Decode after it: 25.2 tok/s, against 40.0 at 1,984 tokens
  where attention is still dense and uses the tuned split kernels. The gather costs a read-back and a generic kernel per attention
  layer (10 per token); its work does not grow with the context, the block scoring grows by 128 values per 4 tokens.
* Next for speed: pick the blocks on the card (no read-back), and a split version of the gather kernel. (Both done in round 10; the
  second is what mattered.)

### 8,000 tokens (`--cap 8192`, T10, batches of 16, teacher-forced; reference llama.cpp b12973 on the CPU; `dev8k_run1.log`, `run_ref8k.sh`)
Same document as the 2,600-token runs, continued (the first 2,600 tokens are identical). Only the top-1 id and its logit per position
were kept (`long8000.*.top1.*`); the 8 GB logit files were removed. No CPU-path run at this length (about 1 token/s).

| positions | f32 K/V device vs llama.cpp, same top token | q8_0 K/V device vs llama.cpp | q8_0 device vs f32 device |
|---|---|---|---|
| 0..2047 (dense) | 1899 / 2048 = 92.7 % | - | - |
| 2,048..3,999 | 92.9 % | - | - |
| 4,000..5,999 | 92.8 % | - | - |
| 6,000..7,999 | 94.7 % | - | - |
| 2,048..7,999 (all gathered, up to 2,000 blocks to choose 512 from) | 5562 / 5952 = 93.4 % | 93.2 % | 96.7 % |

The agreement with llama.cpp does not fall as the context grows. Speed: 39.97 tok/s (f32) and 39.57 tok/s (q8_0) over the 8,000
tokens, 59,490 gathered attention steps; peak card memory 14.4 GB (f32) and 14.6 GB (q8_0) with 36 resident expert layers (the
samples are 5 s apart, so the two are not distinguishable; the K/V itself is 0.33 GB at f32 and 0.09 GB at q8_0 at this length).

### What this opens
A saved read longer than 2,048 tokens can now be made, saved, moved and resumed on the device. Not measured yet: anything longer than
8,000 tokens (memory: K/V at f32 is 41 KB a token, so 32k tokens is 1.34 GB; the q8_0 cache is 11.5 KB a token, 0.38 GB), decode
speed at that length, and the AMD cards themselves (only the Vulkan build on an NVIDIA card).

## Round 10: block pick on the card, fast gather kernels, saved reads in the server (same branch, 2026-12-10, later)

Operator: "my hope was it saved ttft not so much generation speed"; then "build that [a prefix cache in the server] and the move to
gpu you also recommended, but make it smart, so it knows what gpus to recommend".

### Where the long-context decode time went (T10, 2,500-token prompt + 48 tokens, `--cap 4096`; `run_pick_t10.sh`, `run_gather_t10.sh`)

Round 9 ended at 25 tok/s past the 2,048-cell budget against 40 dense, and named the read-back of the block scores as the next thing
to remove. That was a guess, and it was wrong. Measured one change at a time:

| setup | decode tok/s | read tok/s |
|---|---|---|
| 1,983 tokens, `--cap 2048` (no indexer at all) | 39.4 | 86.2 |
| 1,983 tokens, `--cap 4096` (indexer kept up, attention still dense) | 39.4 | 84.1 |
| 2,500 tokens, block pick on the host (round 9) | 25.3, 25.4 | 68.7, 69.2 |
| 2,500 tokens, block pick on the card | 26.5, 26.8 | 69.9, 70.9 |
| 2,500 tokens, pick on the card + the card's fast gather kernels | 37.0, 37.3 | 79.2, 80.6 |

Keeping the indexer up costs nothing. Taking the read-back away gave 5 %. The loss was the gather attention kernel: it was the
portable one-cube-a-head form, while the dense attention on a card with 32-wide planes runs the plane-wide kernel (or its
three-launch split where the card profile sets `LB_QW_ATTN_SPLIT`). One call at 2,052 cells, on the card alone
(`qwen4-pick-check`): dense 0.078 ms, portable gather 1.078 ms, new gather 0.109 ms (T10); 0.110 / 1.445 / 0.147 ms (P100, c4).

### What was built

* **`qsa_select_kernel`** (`lb-q4-gpu`): the block pick on the card. One cube of 256 units. The key of the `n_top`-th best score is
  found bit by bit from the top (32 counts over the scores; a score's key is its place in `f32::total_cmp`); then each unit takes a
  run of consecutive blocks, counts those above and equal to the key, and from the counts of the units before it knows where its
  first kept block goes. The list comes out in position order, ties to the earlier block, the tail appended: the same list as
  `qsa::pick_cells` (the host function, now also callable without a model config). `LB_Q4_QSA_PICK=host` keeps the host pick.
* **Gather twins of the fast dense kernels**: `qsa_attn_sel_wide_kernel` (of `qw_attn_decode_wide_kernel`) and
  `qsa_scores_split_kernel` / `qsa_softmax_split_kernel` / `qsa_out_split_kernel` (of the three split kernels). Each is its dense
  kernel with position `t` replaced by `sel[i]` for K and V and by `i` for the scores. `Gpu::qsa_attention_sel` chooses among them
  with the condition the dense path uses. `LB_Q4_QSA_ATTN=portable` keeps the old kernel (AMD cards take it as before).
* **`qwen4-pick-check`**: a card check that needs no model. The pick against the host over 2,206 score lists (all different, five
  values, three quarters exact zeros, all equal, rising, falling, the cut inside a long run of equals, the smallest positive
  numbers, very large; six geometries; up to 262,144 blocks = the model's whole context; every tail length). The gather over the
  list `0..n` against the dense attention, bit for bit, at 13 lengths from 1 to 4,095. The gather over 2,052 of 2,500 cells against
  the portable kernel and a host sum in f64. Timings of each.

### Checks

| check | T10 (c2) | P100 (c4 card 0) |
|---|---|---|
| pick: lists different from the host | 0 of 2,206 | 0 of 2,206 |
| gather over `0..n` not bit-identical to dense | 0 of 13 | 0 of 13 |
| gather over a real selection, max abs difference from the f64 host sum (largest value 0.034) | 2.1e-8 (portable 4.3e-8) | 2.1e-8 (portable 4.3e-8) |
| full model, pick on the card against pick on the host, 48 tokens | ids and logits bit-identical | not run |
| full model, fast against portable gather, 48 tokens | same 48 ids, max abs logit difference 2.8e-5 | same 48 ids, 2.8e-5 |
| full model, 2,500 tokens + 48: decode tok/s, portable -> fast | 26.5 / 27.7 -> 37.0 / 37.3 (two runs each) | 18.6 -> 24.9 (one run each; dense 25.6) |
| full model, 2,500 tokens: read tok/s, portable -> fast | 70.7 / 71.9 -> 79.2 / 80.6 | 41.2 -> 57.5 |

The P100's 48 logit rows with the fast gather are bit-identical to the T10's (max abs difference 0). Log `c4_gather_run1.log`.

The pick alone costs 0.033 ms at 640 blocks (2,560 tokens of context), 0.068 ms at 8,192 blocks (32,768 tokens), 0.55 ms at 65,536
and 2.08 ms at 262,144 blocks (1,048,576 tokens) on the T10; on the P100 0.077 and 0.166 ms at the first two. It is one cube, so it
does not use the card's width: at contexts in the hundreds of thousands of tokens it would be 5 to 20 ms a token and has to be
spread over cubes first. Not done.

### Saved reads in the server (`crates/lb-server/src/saved.rs`)

The server already kept the last conversation in memory and rewound to a checkpoint when the next prompt started the same way
(`Session`, for every decoder). What it lacked for time to first token: a state that outlives the process, that another card or
node can pick up, and that exists for a prompt which is NOT a continuation of the last one. Now:

* `LB_SAVED_READS_DIR=<folder>` turns the disk tier on for a decoder that can write its state (`Decoder::state_identity`,
  `save_checkpoint`, `load_checkpoint`; qwen4exp on a card implements them with `DevCheckpoint::write_to` / `read_from`; the other
  families are unchanged and have no saved reads yet). One file a state, named by a hash of the model identity, the token count and
  a hash of the tokens, so the longest saved start of a prompt is found from the file names; the tokens inside are compared with
  the prompt before the state is used. Written under a temporary name, synced, size-checked, renamed.
* A request first takes what memory has, then looks on disk for a longer saved start and loads it when that beats reading: tokens
  saved over this process's measured reading speed against bytes over its measured loading speed (until both are measured, it
  loads). The reply's `timings` carry `saved_read_n` and `saved_read_load_s`.
* States are written AFTER the reply (the client does not wait for the disk): the one `LB_PROMPT_CACHE_TAIL` tokens before the
  prompt's end, when it covers at least `LB_SAVED_READS_MIN` (256) tokens more than the longest state of that prompt already saved.
* **Where prompts part.** A state near the end of a prompt holds part of its question, so another question on the same document
  cannot start from it. The server cannot know where a document ends, but the second prompt shows it: the read of a prompt that
  shares a long start with one read before (the conversation in memory, or a saved read: the tokens are in the file) stops at the
  point where they part and keeps a state there. From the third prompt on, that state is what is loaded.
* Resume points through one long read, every `LB_SAVED_READS_EVERY_S` (120) seconds of reading at the measured speed, written at
  once and removed when the read is done and its final state is on disk. Not exercised yet (it needs a read of several minutes).
* The folder is kept under `LB_SAVED_READS_MAX_GB` (16), the files used longest ago going first. `LB_SAVED_READS_ENC` = f32
  (default up to 8,192 tokens: bit-identical), f16 (default above), q8. The checkpoints a conversation keeps in memory are now
  bounded by `LB_PROMPT_CACHE_MB` (8192): a qwen4exp checkpoint is the whole state, 41 kB a token.
* The qwen4exp device decoder no longer caps the context at 2,048 (`--ctx` decides; `saved.rs` and the gather make longer ones useful).

Unit tests: 7 in `saved.rs` (longest start found and returned; another model's file, a damaged file and a hash collision are not
used; the folder's size; load against read; the shared start; the stops of a read), 23 in the crate.

**Measured through the HTTP server** (T10 on c2, IQ2_M, `--ctx 4096`, a document of 7,600 characters as the system message plus a
question of about 60 tokens, 24 answer tokens, greedy; `saved_reads_test.py`, log `saved_reads_t10_run3.log`). "To first token" is
the server's own `timings.prompt_s`.

| request | prompt tokens | taken from memory or disk | to first token |
|---|---|---|---|
| 1. document + question 1, nothing saved | 3,080 | 0 | 40.54 s |
| 2. the same again | 3,080 | 3,048 (memory) | 0.73 s |
| 3. the same after a server restart | 3,080 | 3,048 (disk, loaded in 0.28 s) | 1.32 s |
| 4. question 2 on the same document | 3,078 | 0 | 40.39 s |
| 5. question 3 | 3,078 | 3,018 (memory, the point where the prompts part) | 1.08 s |
| 6. question 4, never asked, after a restart | 3,083 | 3,018 (disk, loaded in 0.28 s) | 1.95 s |
| 7. question 2 again | 3,078 | 3,018 (memory) | 1.12 s |

The answer to question 1 is the same text cold, from memory and from disk (f32 file), and question 2's the same on both asks. Files:
198 MB for 3,048 tokens and 197 MB for 3,018, each written in under 0.5 s after the reply; the state 28 tokens further in request 4
was not written (it adds less than 256 tokens). Answering right after a load ran at 37.9 to 39.3 tok/s here (40 warm).

Two runs before this one found faults, both in my own scenario or rule and not in the engine: with questions shorter than the
32-token tail every prompt shared the state near the end, so "a new question" was not tested at all; with long questions the first
rule for keeping a state where prompts part asked for 256 tokens after that point, which a question after a document never has, so
requests 4 to 6 each read the whole document again (40.3, 40.9 and 41.6 s). The rule now only asks that reaching the point takes
at least 256 tokens of reading.

**Another card on another node** (P100, c4 card 0, the same GGUF from its own mount; the T10's two files copied with rsync to a
folder on t440 that c4 mounts over 25G; log `saved_reads_c4_peer_run1.log`). The identity hash came out the same on both nodes.

| request on the P100 | taken from | to first token |
|---|---|---|
| a question nobody has asked, nothing ever read on this card | 3,018 tokens from the T10's file, loaded in 0.41 s | 3.15 s |
| question 1 | 3,018 (memory) | 1.77 s |
| question 1 with saved reads off (this card's own cold read) | 0 | 58.01 s |

The P100's answer to question 1 from the T10's read is the same text as from its own cold read. This is "one card reads, another
answers" with nothing in between but the folder: 58.0 s against 3.15 s to the first token on the P100.

Known costs and limits: the second question on a document pays one full read (a client that marks where its document ends could
avoid it; not built). Server start to ready was 16 to 22 s with the model in the page cache. A state is 41 kB a token at f32, so a
32,000-token state is 1.4 GB and takes seconds to load from a slow share. Saved reads are for the device path with an f32 cache on
the card; with `LB_Q4_KV=q8` on the card they are off.

### Which card reads, which answers (outside this repo: `cesaropsserver/scripts/card_plan.py`, `var/card-speeds.json`)

A table of measured runs (22 from the round 8 logs: T10, P100, RTX 2060 12 GB, MI25, RX 6700 XT; each with its log file and line)
and a recommender that sums measured figures only: one card alone, or one reads and another answers with the hand-over of the
state file; `--saved N` for a prompt a saved read already covers; held cards left out; `--live` asks each node whether a card is
busy. A card kind with no run is listed as not measured (RTX 2060 SUPER 8 GB, GTX 1070, P106, RX 570, WX 9100).

### Does this carry to other models?

* Saved reads: the store and the server logic know nothing about a model. A family gets them by writing and reading its own state
  (three functions). Only qwen4exp on a card does today; LFM2 and qwen35 have the in-memory reuse only. Whether a model is a
  mixture of experts or dense makes no difference to the state (experts are weights; the one effect is the expert cache being cold
  after a load).
* The block pick and the gather are for this model's indexed attention. A model with ordinary dense attention has nothing to pick.
* The card table is keyed by model and quantisation: any model with measured runs gets recommendations.

### Not done

* Reads longer than 8,000 tokens through the server, resume points on a real long read, eviction under a full folder on a real run.
* The pick kernel spread over the card for contexts of hundreds of thousands of tokens.
* Saved reads for the other model families; a wide gather for the q8_0 cache on the card; the AMD cards (they keep the portable
  gather; `qwen4-pick-check` has not been run under Vulkan).
* A way for a client to say where its document ends, so the second question does not pay a full read.


## Round 11: big-batch reading, drafts that pay, all 40 layers on one card (branch `fable/engine-qwen4-batch-2026-12-12`, 2026-12-12)

Operator: "What's in there [Keyhole, github.com/iTroy0/Keyhole, Apache-2.0] we can use in ours. Go ahead and build it." Ideas taken: read each expert once
for all the positions that picked it, in big pieces; keep the recurrent state after every token of a checking pass so that a refused draft recomputes nothing;
check a draft only while the head is confident. Written from the ideas; no code of Keyhole is used.

### What was built
* **`iqgemm`** (`lb-q4-gpu`): a tiled GEMM over raw GGUF rows of every format of `iq` (Q8_0, Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, f32, bf16 in this file),
  dense and grouped by expert. `qwen4-gemm-check --model M` compares it with the matvec kernels on one matrix of every (role, format) and times both.
* `forward_batch` up to 512 tokens (`LB_Q4_BATCH`, default 256 on cards with 32-wide subgroups, 16 elsewhere): the GEMM where it pays (by row length, from the
  check above), the whole-batch delta-net and attention kernels of `qprefill` (the delta-net got the sigmoid gate of this architecture), experts grouped on the
  host from the batch's picks. `LB_Q4_BATCH_OLD=1` is the round 6 path. `batch_cap()` is smaller when the slot ring could not hold a batch's experts.
  Past the 2,048-cell budget attention still goes token by token inside the batch.
* `Want::Check` + `keep_first`: the delta-net kernel writes its state after each token (63 MB a token); going back is a copy. `spec_step` / `take_back`.
  Drafts and checks are picked on the card (`qw_argmax_rows`, `qw_argmax_p`); the matvec is built per 2, 3 and 4 tokens.
* MTP with a context beyond 2,048: the MTP block attends to every cell (it only drafts); at most one draft a step there (the indexer's ring of raw keys).
* Server: greedy requests draft when `LB_Q4_MTP=1` (`LB_MTP_DEPTH` default 1, `LB_MTP_FLOOR` default 0.3, `LB_MTP_LOG=1`).

### Two faults found on the way
* The first run gave other text at every batch size: the borrowed delta-net kernel gates with SiLU (qwen35moe); this architecture gates with a sigmoid.
* At batch 64 one of four texts departed from the CPU path (869/871). One running f32 sum over a whole row rounds worse than the matvec's 32 partial sums,
  enough to flip near ties between experts. Summing slab by slab (and fma) brought the error under the matvec's: 871/871.

### Checks
* Every (role, format): largest difference from the matvec 1e-6 to 4e-6 of the output's rms (T10).
* Teacher-forced p1..p4 against the CPU path, batch 64: 871/871, mean |dlogit| 2.55e-6 (single tokens 2.61e-6).
* 2,600 tokens at `--cap 4096` against the CPU path: 2571 (single), 2571 (old), 2572 (16), 2571 (64) of 2600; all four first depart at token 322, the
  near tie of round 9.
* 1,983-token prompt + 48 greedy tokens: the same ids at 16, 64, 128, 256 and 512. Drafting: output identical to no drafting in every run.

### Speed (IQ2_M, 1,983-token prompt, kernels compiled during the run counted in)
| card | setup | read tok/s | decode tok/s |
|---|---|---|---|
| T10 (c2) | before: batch 16, 36 resident layers | 85.7, 86.2 | 39.8, 40.1 |
| T10 | batch 512, 36 layers | 230 | 40-43 |
| T10 | batch 512, **all 40 layers** (`LB_Q4_RES=40`, budget 12,600 MB, 15.6 of 16.4 GB used) | **255** | **47.8** |
| T10 | 2,500 tokens at cap 4096: old -> 512 | 85.8 -> 206 | 42.7 |
| T10 | 8,000 tokens at cap 8192, batch 512 | 177 | 42.7 |
| P100 (c4) | before: batch 16, 36 layers | 51.3 | 27.7 |
| P100 | batch 512, 36 layers | 211 | 27.8 |
| P100 | batch 512, **all 40 layers** (16.1 of 16.4 GB used at cap 4096) | **289** | 29.4 |

Drafting, 128 greedy tokens after p1..p4, kernels warm, 40 layers, one draft, floor 0.3:

| card | without | with |
|---|---|---|
| T10 | 48.0 / 47.8 / 47.6 / 47.5 | 52.0 / 60.4 / 52.2 / 57.6 |
| P100 | 29.9 / 29.8 / 29.5 / 30.0 | 35.0 / 41.3 / 36.4 / 40.4 |

Three drafts a step lose to one at every floor tried (0, 0.3, 0.5, 0.7). Before this round drafting lost at every setting.

### The server over HTTP (T10, `--ctx 8192`, greedy; eight requests: code, three replies cut at 7, 8 and 9 tokens, a story and its second turn, a 5,924-token document and a second question on it)
| | before (batch 16, 36 layers) | batch 256, 40 layers | drafting, 38 layers |
|---|---|---|---|
| document, 160 tokens out | 83.5 s | **37.9 s** | 43.1 s |
| read / decode tok/s on it | 74.6 / 39.8 | 173.7 / 42.2 | 152.0 / 38.7 |
| code, 200 tokens | 43.3 tok/s | **47.3** | 41.4 |
| text against "before" | | same, 8 of 8 | same, 8 of 8 |

**On a 16 GB card with a real context, leave drafting off.** 40 layers + the MTP block + 8,192 cells do not fit (out of memory on the first long batch, the
request fails); with two layers off the card the drafts do not earn back what those layers cost. Drafting is for larger cards or short contexts (2,048 fits).

Qwen3.6-35B (`qwen35moe`, shares `qprefill`): installed engine 20261121 against this build on two P100s, prompts of 1,872 and 603 tokens: same text,
457-465 and 266-269 tok/s read, 69-70 decode, both. Scripts and logs: `/data/builds/lb-qwen4-batch-run/`.

### Not done
* Attention past 2,048 cells still runs token by token in a batch: the main cost of long reads now (263 tok/s warm below the budget, 177 over 8,000 tokens).
* A drafting server that runs out of card memory fails the request; it should refuse the setting at start.
* Drafts for sampled (not greedy) requests; AMD cards (the whole-batch kernels need 32-wide subgroups); a GPU-side wait on the host for off-card experts.

## Round 12 (2026-12-21): what does a missed expert cost? Measure it, take the cheaper side (`LB_Q4_LANE=1`)
For a model that does not fit the card. At load the engine times, on the machine it runs on and for each expert size in the file, 1..8 experts computed on
the CPU and 1..8 copied to the card. Then:
* **A miss goes to the cheaper side.** Alone or split; in a batch per expert, by how many tokens use it (`Costs::copy_from`). The CPU's part runs while the
  card computes its own experts.
* **Experts start on the card by milliseconds saved per byte**: uses in the profile x the cost of missing one / its size. Slots have the exact size of the
  layer's experts (UD-Q4_K_XL: 1.90, 2.04 and 2.30 MB), a layer's slots are one buffer allocated at its exact size (the pools rounded it up to a 465 MiB page).
* **Loading ahead only when it pays.** Uses are counted and fade (`LB_Q4_HEAT_HALF`, 128 tokens); an expert is brought in for coming tokens when it is ahead of
  the coldest one on the card by more uses than a copy costs. No constant of one machine is in this rule.
* CPU side: exact AVX-512 rows for Q4_K, Q5_K and Q6_K (`lb_gguf::kernels_k`), checked against dequantise-then-dot. Other CPUs take the slow row path; the
  measurement then sends the misses over the bus.

Knobs: `LB_Q4_LANE=1`, `LB_Q4_PROFILE`, `LB_Q4_RES` (whole layers), `LB_Q4_CPU_THREADS` (else measured), `LB_Q4_SWAPS` (4 a token), `LB_Q4_HEAT_HALF`, `LB_Q4_FLUSH=0`.

### Measured (c4: Xeon Gold 6148, P100 16 GB on PCIe x8, process on the card's NUMA node, UD-Q4_K_XL 36 GB, `--cap 4096`, other seats answering on the machine)
| | CPU, 20 threads | copy to the card |
|---|---|---|
| 1 expert | 0.15 - 0.31 ms | 1.06 - 1.51 ms |
| 8 experts | 0.52 - 0.73 ms | 6.1 - 10.1 ms |

So here the CPU takes every miss of a single token, a swap must gain 4 to 7 uses, and an expert is copied for a batch when about 12 of its tokens use it.

| | before: 9 whole layers + ring | measured misses, 6 whole layers |
|---|---|---|
| decode after p1 / p2 | 17.1 / 12.9 tok/s | **25.5 / 23.2** |
| the same with one draft (floor 0.3; layout as above, budget 11,000) | - | 24.2 / **28.4** (24.6 / 23.8 without) |
| read 2,600 tokens | 38.1 tok/s | **141.9** |
| decode after the 2,600 tokens | 14.4 | **23.1** |

One run each. All layers on the card is 29.4 tok/s on this card (round 11, a smaller file), so the misses are no longer the main cost: of 48-55 ms a token
(synchronised phases) the expert step takes 17-20, the CPU 7-10 of it.

What the parts give (decode after p1 / p2, before the early hand-off): with the profile 22.1 / 20.6; without any profile 20.3 / 20.5 (99 misses a token instead of 56);
no swaps 124 misses a token; process on the other NUMA node 18.2 / 17.7; 0, 6 or 10 whole layers: within 3 %.

Checks: 267/267 top-1 against the engine without it, one token at a time, in pairs and in batches of 64, max |dlogit| 4.4e-5; drafting gives the same 128 tokens as
not drafting; the path without `LB_Q4_LANE` still 267/267.

### Faults found on the way
* Batches under 64 tokens skipped the new path and copied every miss: 410 ms to check two tokens (now about 60).
* A read of a batch's rows fetched the whole 512-row buffer, 0.5 ms a layer.

### The server with measured misses (12-21, evening)
`LB_Q4_LANE=1 LB_Q4_RES=6 LB_Q4_PROFILE=packing/qwen4-35b-a3b.lbq4prf lemonade-burn-server --model <UD-Q4_K_XL shard 1> --gpu --gpu-budget-mb 11000 --ctx 12288`
on one P100 (15.0 GB of the card; 15.4 GB with `--ctx 20480`).

Fault found: with thinking on, `content` came back empty and the whole reply sat in `reasoning_content`. The qwen4 files mark `<think>`, `</think>`,
`<tool_call>` and `</tool_call>` as control tokens (type 3; the qwen35 files mark them user-defined), and a decode drops control tokens. The tokenizer now
keeps these four. The questions that failed for it (4 of 4) pass with the same token counts.

A fixed set of questions a program checks (thinking on, temperature as the client sends it, one run each), same file and card:

| | reasoning | JSON | long text | code | write speed |
|---|---|---|---|---|---|
| this server | 8/8 | 5/5 | 4/4 (17,500-token prompts, `--ctx 20480`, about 100 tok/s read) | 6/8 | 25.7 tok/s |
| llama.cpp (`--fit on`) | 8/8 | 5/5 | 4/4 | 6/8 | 30.2 tok/s |

Streaming a 2,759-token prompt: 117-121 tok/s read, 20-21 tok/s written; the same prompt asked again answers in 1.3 s (kept state).
Missing: the server does not take `tools`, and it does not read pictures.

### Not done
* AMD cards; a machine where the copy wins (the rule is unit-tested, not run there).
* The CPU reads the experts from the page cache of one NUMA node; nobody has placed them.

### Where the rest of the gap is
Nauti-Strata, same file, same card (`--no-graphs --kv fp16`, 40K context, `strata_bench` short chat, medians of 6): 53.0 tok/s, and still 48.6 with its draft
block off. Burn without drafts: 23-25. Burn with every layer on the card is 29.4, so what is left is the card's own work a layer (stream mixing, delta-net,
router, head), not the experts. Strata with a flat profile instead of ours: 40.9 (agent turns 39.2 against 53.8). Strata at 8K / 128K context: 53.5 / 49.9.

## Round 13 (2026-12-22): the GSQ-RCO IQ3_XXS file (the 12 / 8 GB pick), checked on the CPU against llama.cpp

File: `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (ISTA-DASLab, 15.5 GB; part 2 = the n-gram table of the UD-Q4_K_XL file). Its types:
experts IQ1_M (2 tensors), IQ2_XXS (11), IQ2_XS (9), IQ2_S (22), IQ3_XXS (10), IQ3_S (66); dense IQ4_XS (20: attn_qkv_gate, attn_q, ssm_out),
Q4_K (31), Q5_K (37), Q6_K (10), Q8_0, BF16, F32.

What changed:
* Merged `cesarops/deepseek41-iq-gpu-2026-12-18` (its rescue copy): the card kernels for IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M, Q3_K, IQ4_NL in
  `iq.rs`, the DeepSeek 4.1 runner. No conflicts. That branch's `gguf_mmvq.rs` (kernels ported from another project, used by nothing
  here) was taken out again; `iq.rs` got its own Q4_0, Q4_1, Q5_0, Q5_1 and Q2_K instead, written from the layouts in `lb-gguf`.
* `iq.rs`: IQ4_XS (kind 16) in the fused dot (`sub_dot`) and the decoder (`dec_sub`). With it every type of the GSQ file has a card
  kernel, and with the five above the generic kernel reads all 19 GGUF quant formats plus F32, F16 and BF16.
* `GgmlType::id()`, the inverse of `from_id` (round-trip test over ids 0-63); the `transcode_gguf` example uses it (its own table broke the
  build a third time when Q4_1 / Q5_1 arrived).
* `qwen4-check info --tensors` (every tensor as `TYPE name ne0 rows`), `compare` prints the reference's lead of its top-1 over its top-2 at each
  disagreement and the agreement where that lead is > 1 and > 2 logits. `dequant_vs_ggml.sh` takes `DQ_TARGETS`, `DQ_OUT`, `QWEN4_CHECK`,
  `GGML_DEQUANT`; `dequant_targets_gsq.txt` lists the GSQ tensors.
* `LB_QWEN_ACTQ=1` rounds the activation to Q8_K for IQ1_S / IQ1_M and to Q8_0 for IQ4_NL weights too (ggml-cpu.c `vec_dot_type`).
* `tests/iq_matvec.rs`: IQ4_XS in the seeded parity test; the real-tensor test adds the first tensor of every type of the given file it does not
  already cover; it runs without a card on Mesa's CPU Vulkan device (header of the file).

Measured (t440 CPU, nothing on a card):
* Dequantisation against ggml's `to_float`, one or two tensors per type, 5 rows each: 0 differing bits in all 12 (IQ1_M x2, IQ2_XXS, IQ2_XS,
  IQ4_XS x2, IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q5_K, Q6_K). `DQ_TARGETS=tools/qwen4-ref/dequant_targets_gsq.txt tools/qwen4-ref/dequant_vs_ggml.sh`
* Tokens of p3: identical to llama.cpp's (48).
* p3 continued greedily for 96 tokens by lb (CPU, 1.1 tok/s prefill), the 144 positions teacher-forced through llama.cpp b12973 (CPU):

| a against b (144 positions) | top-1 agree | b leads by > 1 logit: agree | > 2 logits | mean / max abs logit diff |
|---|---|---|---|---|
| llama.cpp ubatch 1 against ubatch 32 | 129 | 99/103 | 84/84 | 0.283 / 7.02 |
| lb (f32 activations) against llama.cpp ubatch 32 | 131 | 99/103 | 84/84 | 0.291 / 5.45 |
| lb (f32) against llama.cpp ubatch 1 | 128 | 103/108 | 83/84 | 0.283 / 6.46 |
| lb `LB_QWEN_ACTQ=1` (before the IQ1/IQ4_NL addition) against ubatch 32 | 125 | 99/103 | 84/84 | 0.286 / 8.73 |
| the same against ubatch 1 | 129 | 104/108 | 83/84 | 0.279 / 7.11 |

lb sits inside llama.cpp's own batch-size spread on this file. The one disagreement at a lead above 2 logits is position 11 (in the prompt)
against ubatch 1 (lead 3.20 there, 1.39 at ubatch 32): an open question, not looked into.

Card kernels on a real card (Tesla P100, CUDA, `tests/iq_matvec.rs` with `QWEN4_MODEL` = the GSQ file): 5 of 5 tests pass. Seeded rows: IQ2_XXS,
IQ2_XS, IQ1_S, IQ1_M, IQ4_XS `qmv` and `qmvn` within 3.3e-8 of the CPU dequantisation (relative to sum|w x|); real tensors of the file, one per
type (F32, Q8_0, BF16, IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ1_M, IQ2_XS, IQ4_NL, Q4_K, Q5_K, Q6_K): within 5.9e-8.

Not done yet: the server with the GSQ file on a card (speed, exam).

### Routing scrape on the card path (`NAUTIBURN_SCRAPE_DIR`)
The qwen4 device forward now records the router's picks for the NautiBurn histogram (`lb_capture::scrape`, the files the other families
write): decode, the lane batch path and the slot batch path, resident layers included (a non-blocking read in decode, one read a layer a
batch in prefill, only when the scrape is on). The server writes a prefill and a decode file after each request and drops the rows of a
broken one; a position computed twice (a rejected draft) keeps its last pass. `NAUTIBURN_MODEL_ID` defaults to `qwen4-35b-a3b`,
`NAUTIBURN_CLASS_ID` to `lb-qwen4`. Checked on a P100 through the server: a 39-token prompt gave 1,560 prefill rows (40 layers x 39
positions) and 3 generated tokens 120 decode rows. Not covered: resident layers of the non-lane batch path.

### CPU side on processors without AVX-512 (`lb_gguf::kernels_k`, `KLevel`)
The exact K-quant rows (the CPU's share of missed experts) had an AVX-512 version only; an Ivy Bridge Xeon (AVX, no AVX2, no FMA) and every
AVX2 machine ran dequantise-then-scalar-dot. Added an AVX set for Q4_K, Q5_K, Q6_K (bytes unpacked in SSE registers, 8 float lanes) and a
level of its own (`k_level()`: Reference, Avx, Avx512); the unit test runs every kernel the CPU has against dequantise-then-dot.
`cargo run --release -p lb-gguf --example k_bench`, one thread, 512 rows x 2048:

| CPU | type | reference | AVX | AVX-512 |
|---|---|---|---|---|
| Xeon with AVX-512 | Q4_K / Q5_K / Q6_K | 3611 / 3928 / 4092 ns a row | 593 / 671 / 670 | 221 / 272 / 294 |
| Xeon E5-2680 v2 (AVX only) | Q4_K / Q5_K / Q6_K | 2983 / 3553 / 3801 ns a row | 581 / 634 / 725 | none |

The i-quants (the experts of the GSQ files) have no fast CPU row yet on any processor.

## Round 14 (2026-12-22): tool calls in the server

Branch `cesarops/qwen4-tools-2026-12-22`. Not yet run with the model on a card: everything below was checked without one (no forward
pass), against jinja2 and the file's tokenizer.

### What the file's template asks for
`tokenizer.chat_template` of the UD-Q4_K_XL file (11,373 bytes; `gguf_facts <file> --key tokenizer.chat_template` prints it; a copy is
`crates/lb-server/tests/data/qwen4-chat-template.jinja`):
* Tools go into the first system turn, after the effort line: `# Tools`, then one line of JSON per tool between `<tools>` and
  `</tools>` (Python `json.dumps`: key order as sent, `", "` and `": "`), then the call format.
* A call, after `<think>..</think>` and the turn's text: `<tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n</tool_call>`.
  A text value is written as it is, any other value as JSON. Several calls follow each other with nothing between them.
* A tool result is its own turn: `<|im_start|>tool\nCONTENT\n<|im_end|>\n`. The results after one assistant turn are put in the
  order of its calls when every `tool_call_id` names one of them, else left as sent.
* `<tool_call>` and `</tool_call>` are single control tokens (248058, 248059; kept in decoded text since round 12). The function and
  parameter tags are plain text. The vocabulary also has `<tool_response>` tokens; this template does not use them.

### What was built (`crates/lb-server`)
* `chat_template.rs`: the file's own template, rendered with minijinja 3.1 set up the way transformers sets up jinja2 (`trim_blocks`,
  `lstrip_blocks`, `raise_exception`, Python methods on values from minijinja-contrib, the `{% generation %}` tag passed through, and
  a `tojson` that writes what `json.dumps` writes, floats included: `1e-05`, `1e+16`, `0.0`). It is used for a request that has
  `tools`, asks for a call, or carries tool calls or tool results. Any other request gets the built-in prompt as before.
  Three places where Rust and Python part were found by comparing random requests and closed: serde_json reads a long float to a
  neighbouring double unless `float_roundtrip` is on (now on for lb-server); a value exactly half way between two shortest forms
  is written with the even digit by Python and the upper one by Rust; Python's `strip` also takes off U+001C to U+001F.
* `tool_calls.rs`: reads the calls out of the reply. A value is text when the tool's schema declares the parameter a string
  (an id `0042` stays `"0042"`); otherwise it is kept as JSON when it parses as JSON, and is text when it does not. One
  newline on each side of a value belongs to the format, the rest to the value. A `<tool_call>` block holding a JSON object
  `{"name": .., "arguments": {..}}` is read too. A block that is not a call comes back as content, unchanged.
* Request: `tools` (function tools), `tool_choice`, `role: "tool"` messages, assistant `tool_calls` (`arguments` as the JSON string
  OpenAI clients send, or as an object). Key order is kept from the request body to the prompt.
* Reply: `message.tool_calls` (`id`, `type: "function"`, `function.name`, `function.arguments` as a JSON string, keys in the order
  the model wrote them), `finish_reason: "tool_calls"`, `content` without the call text (`null` when there is no other text),
  `reasoning_content` as before. Streaming: each call whole in one `delta.tool_calls` chunk (with `index`) once its closing tag is
  there; text that may be the start of a tag is held back until it is known; the last chunk says `tool_calls`.
* `tool_choice`: `"auto"` (default); `"none"` (the tools are not listed, the reply is not searched); `"required"` and a named
  function only with thinking off: there is no constrained sampling, so the prompt itself opens the call (`<tool_call>\n<function`,
  or `<tool_call>\n<function=NAME>\n`) and the model goes on inside it.
* Refused with 400 and the reason: `"required"` or a named function with thinking on, or without tools, or naming a function that
  is not in `tools`; any other `tool_choice`; tools that are not function tools; `arguments` that hold no JSON object; whatever the
  template itself refuses (an unknown role). 501 when the file has no template the server can compile.
* MCP needs nothing in the server: the agent program speaks MCP and hands its tools over as `tools`; the model only has to write calls.

### Crates looked at first
| crate | result |
|---|---|
| minijinja 3.1.0 + minijinja-contrib 3.1.0 (Apache-2.0) | used: 31 of 31 reference cases equal to jinja2; 2 new packages in `Cargo.lock`, no new ones below them |
| hf-chat-template 1.0.0 (MIT OR Apache-2.0) | not used: 19 of the 31 cases equal (it writes `0.00001` where Python writes `1e-05`), and it turns on `preserve_order` of serde_json for the whole workspace |
| tool-parser 1.11.0 (Apache-2.0) | not used: it has a parser for this format, but brings 46 new packages (a Python parser, tokio, an OpenAI protocol crate) |
| dynamo-parsers 13.1.2 (Apache-2.0) | not used: 85 new packages (reqwest, quinn, jsonschema, ...) |

### How it was checked
* Prompts: `scripts/qwen4/chat_cases.py` renders 31 requests with jinja2 3.1.2 (no tools; tools; a system turn and tools; a call, its
  result and a follow-up; two calls with the results swapped; every JSON type and text with newlines, quotes and non-ASCII; content
  as parts; `tool_choice`; thinking on and off; one request the template refuses) into
  `crates/lb-server/tests/data/qwen4_chat_cases.json`. The Rust render is the same text in all 30, and the refusal has the
  template's message, both in the module and through the HTTP route (the request struct, the handler, a tokenizer of one token a
  byte, a worker thread that records the prompt). `LB_CHAT_CASES=<file>` checks more cases of the same form; 16 further prompts
  from a question file outside this repository were equal.
* Random requests: `scripts/qwen4/chat_fuzz.py` (seed 1 with 400 requests, seeds 2 to 6 and seed 77 with `ctl` with 600 each;
  4,000 in all, 134 of them refused by the template) against the Rust render: all 4,000 equal. Before the three changes named above, 70 of the first 400 differed, each in
  the last digit of a 16 or 17 digit float. The reply reader over the 7,169 assistant turns of those prompts: the same result
  whole, cut in two at every character (1,161,611 cuts) and one character at a time.
* Replies: every assistant turn of the 31 reference renders (24 calls) reads back as the calls it was written from. One call, two
  calls, a call after reasoning, nested JSON and non-ASCII, text before a call, blocks that are not calls, a reply cut inside a
  block, and the reply cut into chunks at every position (two chunks everywhere, three around the tags, one character at a time).
  Through the route: plain and streamed replies, `tool_choice` none, required and named, and each refusal.
* The file itself, metadata only (`LB_QWEN4_GGUF=<file> cargo test --release -p lb-server --features qwen4 a_model_file`): its
  template is the copy in `tests/data`; the two tags are one token each and survive a decode; a reply with reasoning and a call,
  fed token by token through the stream decoder, gives the call; a prompt that opens a call ends in tokens the call itself starts
  with. `=get` and `=find` are single tokens, which is why the "required" prompt stops at `<function` and not at `<function=`.

### Not done, not checked
* No run with the model. Whether it writes its calls in exactly this form, with thinking on and off, is what the first run on a
  card has to show; so is whether it goes on correctly inside a call the prompt opened.
* A call the model writes inside an unclosed reasoning block stays reasoning.
* The reply is read as text, so a reply that spells `<tool_call>` without closing it is held back until it ends (and is then
  sent as content), and a text value that itself holds `</parameter>` or `</tool_call>` ends there. A parameter with an empty
  name makes its block no call.
* An integer above 2^64 - 1 in a request is written as a float (Python keeps every digit).
* `parallel_tool_calls` is not read. No constrained sampling, so nothing forces the arguments to fit the schema; a call to a
  function that is not in `tools` is passed on as a call.
* Content parts that are not text are left out, as in requests without tools: the server does not read pictures.
* `strftime_now` is not provided (this template does not call it). Other families do not read `tools` yet; the qwen35moe loader
  would have to hand over its file's template, and that template's call format be checked against `tool_calls.rs`.
* Text in a message that spells a control token (`<|im_end|>`, `<tool_call>`) becomes that token, as before; the template's own
  note says the encoder it was written for does not allow that.

## Round 15 (2026-12-22): the measured-miss rule replayed over a seat's scrapes (`lb-calibrate lane`)

A question from outside the engine: the scrapes show that the most recently used experts, and the experts a token id used before,
foretell a token's experts far better than the most used ones (`nautiburn-histodb foresee`). What is that worth in tokens a second?
No card is needed to answer it: `crates/lb-calibrate/src/lane.rs` runs this engine's own rule (`lb_qwen4::lane::{Costs, Bank}`, the
single-token path of `measured_moe` for answers and the batch path for prompts) over a seat's scrape files in the order they were
served, and counts the miss work by the cost lines the engine printed at load. Beside "as built" it runs the same room with nothing
brought in, with every miss brought in (plain recent use), with the token id used to bring experts in before their token runs (at
the measured copy cost, and with copies that cost nothing as a ceiling), and with every expert on the card.

    lb-calibrate lane --scrapes DIR --seat live-lemonade-c1-burn --profile qwen4-35b-a3b.lbq4prf --resident 6 --pinned 3438 \
        --cpu-ms 0.20,0.26,0.54,1.01 --copy-ms 1.08,1.97,4.45,9.10 --token-ms 66.7 [--try-swaps 1,16] [--try-half 32,512]

`--pinned` and the two cost lists are the engine's own log lines ("pinned N hot experts", "measured: expert of ... CPU 1/2/4/8 = ...").

### c1 (P100 16 GB, E5-2680 v2 with the AVX rows, budget 11,000, 6 whole layers), the seat's traffic of 12-22: 221 answers, 56,121 tokens
| answers, a token | experts on the CPU | copies | miss work | tok/s if all of it adds to the token |
|---|---|---|---|---|
| as built (4 swaps a token, use fades in 128 tokens) | 26.3 (8.2 % of picks) | 1.3 | 5.5 ms | 15.0 (the seat's measured speed) |
| nothing brought in (the profile's experts stay) | 124.9 (39 %) | 0 | 16.6 ms | 12.9 |
| every miss brought in | 17.3 | 17.3 | 21.4 ms | 12.1 |
| as built + token id ahead, copies at their cost | 26.1 | 1.4 | 5.6 ms | 15.0 |
| as built + token id ahead, copies free | 19.5 | 28.0 | 4.3 ms | 15.3 |
| every expert on the card | 0 | 0 | 0 | 16.3 |

1 swap a token: 14.8; 16 swaps, or use fading in 32 or 512 tokens: 15.0. Prompts as built: 24.5 experts on the CPU and 4.2 ms a token.
With the cost line of the build before the AVX rows (0.43 ms an expert): as built 12.5 ms, every expert on the card 18.5 tok/s.
With room for half the experts (`--pinned 1700`): as built 64.8 on the CPU and 11.3 ms; token id ahead with free copies 10.7 ms.

What it says: the rule as built already takes what recent use can give (15.0 against 12.9); copying every miss in loses, because a
copy costs five uses; the token id is worth at most 0.3 tok/s here, and only with copies that cost nothing; no way of choosing
experts can give more than 9 % on this seat, because a miss costs 0.2 ms. The time of a token is elsewhere.

Limits: a cost model, not a run on the card. It was not compared with the engine's own count on the same texts (the server does not
print `lane_report`; `qwen4-gpu-check` does). One point agrees: with nothing brought in it gives 125 misses a token, and round 12
measured 124 on c4 with swaps off. The CPU's part overlaps the card's own experts in the engine, so the tok/s column is the most a
way can gain. One expert size is assumed (the file has three, 1.90 to 2.30 MB), one cost line for the whole day (the seat ran three
builds that day), and the prompt batch is taken as 256 tokens.

## Round 16 (2026-12-23): where a decoded token's time goes on a P100, and short rows in the matvec kernel

The question: is the number of kernel launches a token makes what holds decode back? The note of 12-06 said "roughly 1600 dispatches
per token" at 44 W on the MI25, and that was repeated to the operator on 12-22 as the lever. It was measured here before anything was
built. It is not the lever on this card. What the measuring found instead was a fault of shape in the one kernel that does most of a
token's work.

Card and setup for every number below: t440, Tesla P100 16 GB, CUDA, UD-IQ2_M, every layer on the card (`LB_Q4_RES=40`,
`--budget-mb 12600`, `--cap 2048`), `qwen4-gpu-check` on p3 (144 tokens read one at a time), then greedy tokens. Other sessions' jobs
ran on the machine's processors the whole time (load 7 to 30); the card ran nothing else. Scripts and logs:
`/mnt/fast/qwen4-launches-20261223/`.

### What was built
* **The launch trace now covers the Qwen4 kernels** (`Gpu::tr` after every launch of `qwen4_ops.rs`, `qwen_ops.rs` and the matvecs of
  `iq.rs`, which report their weight format and row count). `LB_Q4_LAUNCHES=N` with `--gen`: `qwen4-gpu-check` decodes N more tokens
  counting the launches (kernel, rows, host time since the launch before), then N with every launch between two device events, and
  prints one line a kernel. The device column is the time from the end of one launch to the end of the next; where the card waits
  for the host it is the host's time, and the events themselves slow the token (42 to 82 ms a token with them, 27 to 34 without),
  so it ranks the kernels and does not add up to a token.
* **`LB_Q4_PAD=N`** (measuring only): N more small launches in every layer on a buffer nothing reads. The time they add, divided by
  N x 40, is what one small launch costs in the chain.
* **Short rows in `qmv_kernel`** (`lanes_for`). The kernel gave every row 32 units and a unit took whole blocks of 32 weights. A row
  of 256 weights has 8 blocks: 24 of its 32 units did nothing, yet took part in every step of the cube. A row of 512 has 16. Now a
  row gets as many units as it has blocks (8, 16 or 32) and the cube carries 16, 8 or 4 rows. In this file that is the stream
  mixers' up matrix (8192 rows of 256, twice a layer), the routed experts' down matrices (8 x 2048 rows of 512) and the shared
  expert's down. `LB_Q4_LANES=32` is the old shape. The blocks of a row are added in the same order as before (the idle units added
  zeros), so the result is the same bits.
* **No waits inside a token on CUDA.** The read after every resident layer (`LB_Q4_PIPE=2`) is there for RADV on Vega, where a long
  chain without a wait hangs a gfx job (round 1). On CUDA, with neither `LB_Q4_PIPE` nor `LB_Q4_SYNC_EVERY` set, the one-token path
  now queues all its layers and waits once, at the read that ends the token. The batch path is as it was.
* The copy of the router's weights into `w8` is made only in layers that read it (the slot paths); a resident layer never did.
  `LB_Q4_W8COPY=1` puts it back.

### The launches of a token
1,010 a token as the engine was (970 without the copy): 12 matvecs and 12 small kernels in a delta-net layer, 4 more in an attention
layer, 10 for the head, the embedding and the n-gram layer. Not 1,600: rounds 3 and 4 fused launches after that count was written.

### The card is the limit, not the launches
| | tok/s | a token | host has queued the 40 layers after |
|---|---|---|---|
| as it was (waits of `LB_Q4_PIPE=2`) | 29.86, 29.71 | 33.5 ms | (waits in between) |
| the same without any wait (`LB_Q4_PIPE=0 LB_Q4_SYNC_EVERY=0`) | 30.62, 30.78 | 32.7 ms | 16.0 ms |
| `LB_Q4_PIPE=4` / `8` | 28.97 / 29.78 | | |

Without waits the host is done queueing at 16 ms and then waits for the card until 32.7. The card read 86 to 93 % busy and 105 to
121 W while decoding (1 s samples). So a recorded graph, or any other way to make launching cheaper for the host, has nothing to win
here; round 2 found the same on the MI25 and the Qwen 3.6 engine on this card (ENGINE_SECOND_FAMILY.md).

What a small launch costs the card, with `LB_Q4_PAD` on the final build without waits, two runs each:

| small launches added a layer | a token | host has queued after |
|---|---|---|
| 0 | 27.2, 27.4 ms | 8.6, 9.4 ms |
| 13 | 28.5, 28.4 ms | 13.1, 15.6 ms |
| 26 | 29.9, 29.9 ms | 17.9, 18.3 ms |

2.1 to 2.6 us of card time a small launch, about 9 us of host time. The 11 small launches left in a layer are therefore about 1 ms of
a 27 ms token. Fusing every one of them away could give about 4 %.

### The kernel's shape (bench of `LB_Q4_BENCH=1`, us a launch, one matrix repeated in a chain)
| matrix | old shape | new shape (two runs) |
|---|---|---|
| stream mixer up, Q6_K, 8192 rows of 256 (layer 0 / layer 3) | 54.7 / 57.9 | 25.5, 19.0 / 24.8, 20.1 |
| routed experts down, IQ3_XXS, 8 x 2048 rows of 512 | 88.4 | 47.5, 45.7 |
| shared expert down, Q5_K, 2048 rows of 512 | 22.0 / 21.9 | 22.4, 15.9 / 24.7, 16.4 |
| rows of 1024 weights and more (same code either way): mixer qkv 8192 x 2048 Q4_K | 82.3 | 83.5, 82.0 |

The small matrices of this bench (under about 25 us) move by 10 us from run to run with the machine's load: the first new-shape run
had every one of them slower, the kernel being the same. The two large ones do not.

`LB_Q4_WIDE=1` (one row a cube for few long rows, an older switch never run on this card): stream mixer down 37.5 / 37.1 us against
28.5 to 34.5 without. No gain here either; it stays off.

### A token, before and after (256 greedy tokens, three rounds, alternating, final build)
| | tok/s |
|---|---|
| as it was (`LB_Q4_LANES=32 LB_Q4_PIPE=2 LB_Q4_W8COPY=1`) | 29.40, 29.75, 30.16 |
| the new shape, with the waits (`LB_Q4_PIPE=2`) | 35.94, 34.62, 35.16 |
| **the defaults now** | **36.86, 37.04, 36.89** |

About 24 % more, of which the shape is about 18 % and the waits 3 to 5 %. The copy alone was not measurable (old shape with and without
it: 28.22, 30.00, 30.00 against 29.86, 29.76, 29.91; new shape: 35.43, 35.37, 35.56 against 35.19, 35.33, 35.36).

The code as committed has one more edit than that build (the copy's switch is read once a token): 36.48 and 36.92 tok/s with the
defaults. The old settings were run once beside it and gave 21.08; that run is not counted. Another session's model had taken the
card in between, this run read the file from disk again (256 s to load instead of 35), and 20 ms of its 47 ms token were outside the
layers, on the host. A run that the same event would have put on a busy card did not start (the run script refuses a card in use).

### The server over HTTP
P100, `LB_Q4_RES=36`, `--gpu-budget-mb 12046 --ctx 8192`, the eight requests of round 11 (`http_test.py`, temperature 0). The engine
of the day before (`20261222-qwen4-request-bd1c7d5`) and this one (`20261223-qwen4-shortrows-865fcfd`), one after the other, twice.

| tok/s | old | new |
|---|---|---|
| code, 200 tokens written | 27.4, 27.5 | 32.6, 33.4 |
| story, 120 tokens written | 27.7, 27.8 | 33.4, 34.1 |
| the story's second turn | 26.7, 28.0 | 33.6, 34.3 |
| a document of 5,924 tokens: read | 124.9, 124.9 | 123.7, 127.7 |
| the same document: written | 24.2, 24.8 | 29.5, 29.9 |
| text against the first old run | 8 of 8 the same | 8 of 8 the same, both runs |

Writing gains 19 to 22 %. Reading a long prompt does not change: the batches go through other kernels.

### Checks
* The four reference texts, every position against the CPU path: **871/871** top-1, mean |dlogit| 2.61e-6, max 4.67e-4, with both
  shapes. The logits of the two shapes are the same bytes at all 871 positions (865 MB compared with `cmp`).
* `tests/iq_matvec.rs` on the card, both shapes: the real short-row tensors (8192 and 333 rows of 256, 1001 rows of 512), several
  matrices in one launch with short rows and with row counts the cube does not divide (new test), and the tall grid at a size that
  needs the second grid dimension in either shape: all within 2.5e-7 of the plain sum.
* One older case of that file failed in both shapes, so not from this change: it picked the 4-wide F16 `ple_conv1d` tensor, and this
  kernel takes a row as whole blocks of 32 (it returns zeros; the engine never gives it that tensor). The test now passes such tensors
  by and says so: 7 of 7 pass with the default shape. F16 then has no case from this file. Buzz task-54e18f50.

### What a token is made of now (bench us of the second new-shape run, a delta-net layer)
Mixer matvecs (qkv+z, ba, out) about 203; routed experts (gate+up, down) 129; stream mixing, both blocks (down, up) 99; router and
shared expert 70; the 11 small launches about 26 by the pad measurement. The token runs qkv+z, the experts' gate+up and the shared
gate+up as one launch each; the bench times their halves, which are added here. 40 layers and a 2.9 ms head come to about 24 ms of
the 27.

The three largest launches take the same time for the same number of weights, whatever the format: the mixer's qkv (Q4_K,
8192 x 2048) 82 us, an attention q (Q8_0, 8192 x 2048) 75 us, the experts' gate plus up (IQ2_S, 8 x 1024 x 2048) 84 us. Each is
16.8 million weights, so about 200 billion weights a second. What is left is therefore the work a weight costs in this kernel, not
one format's unpacking and not the number of launches.

### Not done, not measured
* Any other card. The MI25 and the RX 6700 XT run the same kernel through Vulkan and should take the same shape; not run (c4 was held
  for another session). The T10 and the 2060s: not run. The waits change is CUDA only and was measured on the P100 only.
* The Q4_K_XL file with part of the experts on the card (`LB_Q4_LANE=1`, the layout of the seats): not run.
* No seat runs this engine. It is staged in `/mnt/raid0/engines/lemonade-burn/20261223-qwen4-shortrows-865fcfd` (CUDA).
* One run-to-run spread only: other jobs shared the processors. The before and after were alternated for that reason.
* Strata on this card is at 53 tok/s with a larger file (round 12). This round closes part of that gap and does not explain the rest.

## Round 17 (2026-12-23): what a weight costs, the native-layout kernels, the head; and the card's thermal limit

The question after round 16: the time left is in the matvec launches themselves. The engine has a second family of matvec kernels,
the native-layout ones of `kquant.rs` (Q8_0, Q5_K, Q6_K) that the Qwen 3.6 path runs on. docs/P100_KERNEL_TUNING.md gives them about
half the time a weight of what this path's `iq::qmv` takes. Is that so for the Qwen4 matrices in a chain of launches, as a token
runs them?

### Measured first: `qwen4-gemm-check --native`
New mode of the existing tool: every dense matrix of a file through `iq::qmv` and through the native kernel of its format, 200
launches in a chain and one wait, microseconds a launch. t440 P100, CUDA, nothing else on the card, three runs a file
(`/mnt/fast/qwen4-launches-20261223/native_r2.log`). The native launch takes its output buffer from the pool each time, as a token
does. (A first version let every launch allocate a new one and made the small matrices look 10 us slower; that log is kept as
`native_r1_flawed_loop.log`.)

| matrix | file, format | this path | native | |
|---|---|---|---|---|
| the head, 248320 x 2048 | IQ2_M, Q5_K | 2885, 2885, 2878 | 1035, 1032, 1033 | 2.8x |
| the head | Q4_K_XL, Q6_K | 2729, 2739, 2727 | 1119, 1131, 1109 | 2.4x |
| ssm_out, 2048 x 4096 | IQ2_M, Q6_K | 63.7, 63.4, 62.9 | 31.7, 31.3, 32.0 | 2.0x |
| ssm_out | Q4_K_XL, Q8_0 | 50.4, 50.7, 49.9 | 40.3, 40.1, 38.6 | 1.26x |
| hc down+inject, 260 x 8192 | both, Q8_0 | 30.2, 29.6, 30.2 | 15.4, 15.1, 15.2 (IQ2_M: 22.3, 15.8, 19.4) | 2.0x |
| attn_output, 2048 x 4096 | both, Q8_0 | 50.3, 49.3, 49.9 | 39.7, 39.1, 39.7 | 1.26x |
| qkv gate, 12288 x 2048 | Q4_K_XL, Q8_0 | 106.6, 107.8, 106.1 | 104.9, 105.5, 105.2 | none |
| qkv gate | IQ2_M, Q4_K | 116.4, 117.0, 117.1 | no native kernel for Q4_K | |
| attn_q, 8192 x 2048 | both, Q8_0 | 74.0, 74.2, 74.2 | 72.6, 72.9, 72.6 | none |
| hc up, 8192 x 256 | Q4_K_XL Q8_0 / IQ2_M Q6_K | 15.7, 15.3, 14.9 / 22.0, 17.7, 20.6 | 21.2, 21.5, 22.2 / 28.9, 16.2, 25.4 | slower |
| the small ones (64 to 2048 rows, Q8_0 or Q5_K) | both | 9 to 25 | 9 to 24 | within the spread |

Results agree to 6e-6 of the output's rms. What it says:
* The native kernels win on long rows (4096 and 8192 weights) and on the head. On the large matrices with rows of 2048 both families
  take the same time, about 240 billion Q8_0 weights a second, where the head reaches 450 to 490 billion: a launch of 70 to 110 us
  does not get to the rate a launch of a millisecond gets to.
  The 41.6 us for a Q8_0 8192 x 2048 in docs/P100_KERNEL_TUNING.md is from 300 launches that do not depend on each other, replayed as
  one graph; in a chain, as a token runs, it is 73 us here.
* So a native Q4_K kernel for the IQ2_M file's largest launch is not the next step: the Q8_0 native kernel gains nothing on that
  shape.
* For the IQ2_M file the four that gain are worth about 4 ms of a 27 ms token: the head 1.85, hc down+inject 1.0 to 1.2 (80 launches),
  ssm_out 0.95 (30), attn_output 0.1 (10). For Q4_K_XL about 3.2 ms.

### Built: the head (`LB_Q4_HEAD_NATIVE`)
The Q5_K native kernel reads the file's own layout, which is what `IqMat::upload` puts on the card, so it can take that buffer:
`GpuQ5KNative::on_buffer`, no second copy. The one-token path computes a Q5_K head with it when the card's profile says so
(env > profile > off; on in `nvidia-p100.json`). The batch and draft paths keep the generic kernel. One small launch more a token
(the activation in the order that kernel reads). Not the same bits: the same products added in another order.

The other three need the Q6_K or Q8_0 native layouts, which are not the file's (split into aligned arrays). A second copy on the card
is 206 MB (ssm_out), 168 MB (hc down+inject) and 89 MB (attn_output) for the IQ2_M file, on a card that is full; without a second
copy the batch and draft paths would have to move to the native kernels too. Not built. For the Q4_K_XL file the head is Q6_K
(417 MB as a second copy): not built either.

### Checks of the head (t440 P100, commit 57b5ab1)
* `tests/iq_matvec.rs` on the card: 8 of 8. The new case: both kernels on one buffer against the plain sum, head rows 0..4096 and
  100000..101003 and a 2048 x 512 matrix: generic 3.2e-8, 3.7e-8, 1.9e-7; native 2.9e-8, 2.0e-8, 1.5e-7.
* The four reference texts against the CPU path: **871/871** top-1, mean |dlogit| 2.57e-6 (2.61e-6 with the generic head), max 4.65e-4.
* Decode on that card, 256 greedy tokens after p3: 36.40 tok/s without, 38.73 with (27.5 -> 25.8 ms a token). One pair; the second
  pair (32.78 / 29.59) and everything after it on that card does not count: it had reached its thermal limit (below). The repeats
  and the server were then run on c1 (next section).

### The card's thermal limit (t440, 03:11 to 03:25 UTC)
t440 runs open air with one chassis fan (5400 RPM, inlet 22 C), and the fan that cools this P100 had broken (the operator found that
the same hour; when it broke is not known). After about three hours of the runs of rounds 16 and 17 and a seat on the card, it
reached 79 C. A P100 cuts its own clock there (fleet note c6a5ac29: 1328 ->
405 MHz, 148 -> 53 W). Seen here: tokens of 30.5 and 33.8 ms from 03:11 with the host queueing the layers in 10 ms as before; the
thermal guard's first "HOT ... 80 C > 79 C" at 03:16:11 (none in the four hours before); at 03:24 83 C, 405 MHz, 52 W at 99 % use
and **4.34 tok/s**. Idle afterwards it cooled about 1 C a minute.

What follows for measuring on this card: every number of round 16 and the bench above were taken before 03:11 and the guard saw
nothing then, but no run recorded the temperature, so "the card was cool" rests on the guard's log alone. The run script
(`run_p100.sh`) now records temperature and clock, marks a run in which the card slowed itself, and does not start above 62 C.
Twice in this round a slow run was put down to something else first (other jobs on the machine, a memory limit) without a
measurement; both were the card.

What followed: the seat on that card was started again at 70 C and the card was back at 78 to 80 C within two minutes, loaded and
idle. At 04:05 the operator had the seat stopped and the card put on hold (hold-20261223-t440-p100-fan). Buzz task-e113a054.
His word for runs like these: use c1's P100 and T10, which sit in server air.

### c1's cards: the P100 and the T10 (03:49 to 04:14 UTC)
c1 (ML350p Gen8, 2 x E5-2680 v2), Muse stopped for the time. Same file, same settings, 256 greedy tokens after p3, one card at a
time; the machine idle otherwise (load under 3). Every run with the card cool and at full clock, recorded by the run script: P100
34 to 44 C at 1328 MHz, T10 22 to 54 C at 1590 MHz. Logs: `/mnt/fast/qwen4-launches-20261223/c1/`.

| tok/s | P100 | T10 |
|---|---|---|
| as the engine was before round 16 (`LB_Q4_LANES=32 LB_Q4_PIPE=2 LB_Q4_W8COPY=1`) | 23.28, 23.37 | 26.48, 25.92 |
| the old kernel shape, no waits (`LB_Q4_LANES=32`) | 31.35 | 50.99, 50.85 |
| the new shape, with the waits (`LB_Q4_PIPE=2`) | 24.11 | 26.05, 25.38 |
| round 16's defaults (new shape, no waits), generic head | 37.15, 37.42, 37.44 | 56.80, 56.81 |
| **the head on the native kernel** | **40.16, 40.20, 40.16** | **59.28, 59.01** |

* The head: +7 % on the P100 (1.9 ms a token, what the bench said) and +4 % on the T10. The T10 never ran any of this before.
* On c1 the waits are the larger part of round 16, not the kernel shape: with them the host spends 36 to 37 ms a token in the
  layers on the P100 and 34 on the T10, without them 9. That is about 0.65 ms for each read after a layer. On t440 the same reads
  cost a few ms a token in all, and round 11 measured 47.8 tok/s on a T10 in c2 with the waits on. So it is this machine, not the
  cards. Why a read is that slow on c1 was not looked for. It matters beyond this path: every layer whose experts are not all on
  the card reads its routes back the same way, and the seat that ran there on 12-22 with 6 whole layers did 15 tok/s.
* The kernel shape alone: +19 % on the P100 (31.35 -> 37.4), +11 % on the T10 (50.9 -> 56.8).

The server on c1's P100, `20261223-qwen4-shortrows-865fcfd` against `20261223-qwen4-headnative-57b5ab1`, two pairs, the eight
requests of round 11 at temperature 0 (`LB_Q4_RES=36 --gpu-budget-mb 12046 --ctx 8192`):

| tok/s | 865fcfd | head native |
|---|---|---|
| code, 200 tokens written | 33.8, 34.1 | 36.4, 36.5 |
| story, 120 tokens written | 33.8, 34.1 | 36.7, 36.6 |
| the story's second turn | 34.3, 34.6 | 37.0, 37.1 |
| a document of 5,924 tokens: read | 120.2, 121.2 | 120.9, 121.5 |
| the same document: written | 30.0, 30.2 | 32.1, 32.1 |
| text against the first run | 8 of 8 the same | 8 of 8 the same, both runs |

`qwen4-gemm-check --native` on the T10 (two runs, us a launch, this path / native): the head 1536, 1533 / 994, 1004; ssm_out Q6_K
38.5, 39.4 / 33.3, 32.4; hc down+inject 21.1, 21.0 / 18.9, 18.7; hc up 13.7, 13.1 / 15.0, 12.1. The Q8_0 native kernel is **slower**
there: attn_q 59.7, 59.9 / 107.2, 107.9; attn_output 36.7, 36.2 / 59.9, 59.7. On the P100 it was level or faster. So which matrices
go to a native kernel is a matter of the card, and the switch is in the card profiles: `LB_Q4_HEAD_NATIVE` is on for the P100 and
for Turing (`nvidia-turing-sm75.json`, measured on the T10 only).

### Not done
* The three matrices that need a second layout (on the P100 about 2 ms a token more; on the T10 less, and attn_output must not move).
* The server on a T10; an RTX 2060 (it takes the Turing profile entry unmeasured); AMD cards; the Q4_K_XL file and `LB_Q4_LANE=1`.
* Why a read from the card costs 0.65 ms on c1.
* The engine staged with all of this: `/mnt/raid0/engines/lemonade-burn/20261223-qwen4-headnative-3104f75`. No seat runs it.

## Round 17 (2026-12-24): drafts copied from the context, and settings that move by themselves

Off unless set. Measured on c1's Tesla T10 (table at the end of this round); not on a P100, not on AMD.

* **`LB_Q4_COPY=N`** (3 is the place to stop, docs/PACKING.md): where the context's last tokens stood before, what followed there is checked in
  one longer pass (`lb_qwen4::draft`). How many are checked follows the measured price of passes and how often copies after a match of that
  length were right; none when nothing pays. Greedy and sampled requests: a sampled reply is drawn from the logits after each draft for as
  long as the drawn token is the draft. Not together with the MTP block, not on a model split over cards.
* **More than one draft can be taken back past the selection budget.** The indexer's ring of raw keys is saved before a checking pass and
  the columns that dropped tokens overwrote are put back. Before, a context above 2,048 cells allowed one draft.
* **Card memory:** every draft beyond the first keeps one more copy of the recurrent state of each delta-net layer.
* **`LB_LEARNED=FILE`, `LB_GEARS=1`** (`lb_card_profile::learned`): the engine compares one setting at a time while it answers, in blocks of
  12 passes A B B A inside one answer, takes the new value when it is at least 3 % faster and surely faster, and keeps the verdict for this
  model, card, build and layout. Order: environment, learned, card profile, default. It may try the wait depth of batched passes (CUDA),
  the flush, and swaps a token. None of them changes what is computed.
* `qwen4-gpu-check --drafts N`: right and wrong drafts in turn, taken back to every length, against one-token passes.

**Measured, c1 T10, IQ2_M, 33 layers on the card, 16K context, 12-24.** Written tokens a second over HTTP, greedy, one request at a time, second
ask of each server (the first in brackets); one prompt a kind, so these are three cases, not an average.

| | plain | `LB_Q4_FLUSH=1` | `LB_Q4_COPY=3` | both |
|---|---|---|---|---|
| a file written again with changed comments | 25.3 (25.2, 21.2, 21.5) | 33.9 (33.4) | 35.0 (33.1, 34.0) | 39.9 (36.6) |
| notes into a table | 30.1 (29.1, 29.3, 28.8) | 38.5 (38.6) | 29.2 (26.8, 26.9) | 38.9 (38.8) |
| a story | 41.6 (42.1, 39.7, 41.0) | 44.7 (44.6) | 41.2 (38.9, 41.5) | 44.6 (44.9) |

* The text was the same in every run, also at temperature 0.7 with the same seed (plain against copied drafts).
* The flush was found by the gears themselves: +5.3 % over a mix of passes, after the wait depth had been tried twice and left alone
  (40 against 2: -1.4 %, 6 against 2: +0.5 %). It was the largest gain of the day and had been there all along, off by default without the lane.
  Why the control run shows more than the trial's 5.3 % is not known; the trial counts passes that take turns, not whole answers.
* Taking back works: `qwen4-gpu-check --drafts 3` with one wrong draft in every pass gave the one-token passes' logits (largest difference
  0.0000 with a selection budget of 64, 0.0006 with 512; 37 and 38 passes taken back across a block border). With the file's budget and a short
  context one position of 150 had another most likely token (largest difference 1.93), with right and with wrong drafts alike: it comes from the
  batched pass, not from taking back. Open question.
* A pass of four tokens cost 3 to 4.5 passes of one here (7 layers are not on the card), the dear end of what the replay assumed.

## Round 18 (2026-12-24): the AMD cards of c4 (RX 6700 XT and Instinct MI25), why they were slow, and HIP beside them

UD-IQ2_M, c4 (RADV, Mesa 26.3.2), 6700 XT with 26 whole layers on the card and MI25 with 36, the rest through expert slots; the two cards were
measured at the same time on their own processor. Every run of p3 gave the same 144 top-1 tokens as the reference run (max |dlogit| below
5e-5); the server's answers were the same text before and after and on both cards. Kit, logs and captures: `/mnt/fast/c4-amd-20261224/`.

**6700 XT: two causes.**
* *Clocks.* Under the driver's default power profile the core sat at 500 MHz (of 2,655) between our small launches. With the `COMPUTE` profile
  it stays up. Same 186 W cap; idle 4-5 W either way. The MI25 gained nothing from it. Now set at boot by `amd-ai-tune` on c4.
* *Width.* RDNA2 reports subgroups of 32 to 64; the engine read the 64 and switched off every 32-lane kernel. `RADV_PERFTEST=cswave32` does
  NOT change our pipelines (measured: still 64). `LB_VK_SUBGROUP=32` (vendored wgpu-hal) asks for 32 a pipeline, and `plane_probe` counts the
  width that really runs before kernels are picked.

| 6700 XT, tok/s | before | 32 lanes | COMPUTE | both |
|---|---|---|---|---|
| writing 128-256 tokens | 12.9, 14.0, 14.4, 14.4 | 14.2, 14.6, 15.0 | 20.5, 21.3 | 21.4, 21.5, 21.9, 24.5 |
| reading 1,024 tokens | 18.2 (16 a pass) | 66.3 (128) | not run | 77.5 (128), **119.0** (256) |
| server, first word, edit prompt | 102 s | | | 23 s |
| server, first word, extract prompt | 42 s | | | 8.3 s |

**MI25: kernels.** Its clocks were up. The fused delta-net and the plane-wide attention are now written for `pw` lanes (32 or 64):
delta-net 107 -> 61 us a layer, attention 289 -> 64 us. Writing 256 tokens, alternated: new 31.7, 30.8, 29.9; old kernels 26.7, 26.2, 27.6.

**HIP on the same cards** (llama.cpp b12973, TheRock, `llama-bench`, 144 read / 128 written; its layout differs from ours, so this is the
size of the gap and not a kernel comparison):

| card | reading | writing |
|---|---|---|
| MI25, all layers | 367 | 44.0 |
| 6700 XT, experts of 14 layers on the CPU | 363 | 30.4 |

llama.cpp's Vulkan build failed to load the file on both cards (not looked into).

**No gain:** no waits between layers (`LB_Q4_PIPE=0 LB_Q4_SYNC_EVERY=0`), `LB_Q4_WIDE=1`, `CUBECL_WGPU_MAX_TASKS` 8 or 64.

**Where the rest is** (`LB_Q4_LAUNCHES`): the MI25 is card bound. First: 80 Q8_0 products of 260 rows a token (49 us each, 3.9 ms), the Q4_K qkv
(3.1 ms), the head (2.1 ms); reading has no 64-lane batch kernels yet (36 tok/s). The 6700 XT's launches add up to about 16 ms of a 45 ms token;
the rest is the host: about 1,250 launches a token and the experts copied for 14 layers.

**Tests on both cards:** iq, q5_k, q6_k, q8_0, rows and unit tests pass. `prefill_kernels_match_decode` stops at a difference of 6.5e-9 (its
bound is too tight for these cards). `decode_kernels_match_host` crashes inside `libvulkan_radeon.so` while it builds the pipeline of
`fused_norm_router`, on both cards and at both widths; Qwen 4 does not use that kernel. The crash is repaired (2026-12-25): the
SPIR-V writer left an ID undefined for a constant set at the end of a loop (`weighted_sum_kernel`; `vendor/pliron-spirv/PATCH_NOTES.md`). The 6.5e-9
(MI25 1.8e-8) is open: the test asks for the same bits from two attention kernels that add in a different order.

**RGP:** `MESA_VK_TRACE=rgp MESA_VK_TRACE_PER_SUBMIT=1` writes one capture a submit on both cards, without a display. About 36 submits of each
are kept in `out/rgp`; not opened in the viewer yet.

## Round 19 (2026-12-25): the MI25 reads in whole batches, and the hot MI25 against the cool one

**Kernels.** The chunk delta rule, the chunk attention, the gather attention for batches and the f32 rows take `pw` lanes (32 or 64), so the
whole-batch path runs on the MI25. `LB_Q4_BATCH64=0` goes back. Qwen 4 IQ2_M, 1,024 tokens of a book, speed after the first batch; the three
cards ran at the same time:

| card | old path, batch 128 | new, 128 | new, 256 |
|---|---|---|---|
| MI25 b1, 190 W | 47.6, 47.6 | 156.6, 157.0 | 207.7, 208.5 |
| MI25 da (weak cooling), 110 W | 45.2 | - | 183.6, 186.9 |
| 6700 XT, 32 lanes, COMPUTE | - | - | 136.7, 135.4 |

A batch of 512 ran as 256. Server on b1, first word old -> new: edit 43.7 -> 14.7 s, extract 15.8 -> 4.4 s, talk 1.07 -> 0.89 s.
Writing did not change (30.5 tok/s alone; edit 19.3, with `LB_Q4_COPY=3` 32.6).

**Right answers.** 320 book tokens against the old one-token kernels: 320/320 top-1 on both MI25s and the 6700 XT, max |dlogit| 0.0003.
Server texts the same, old and new and on all three cards. `qwen4-pick-check`: batch forms pass on both widths; on the MI25 it exits 1 because
it wants the ONE-token gather attention bit-identical to the dense one, and there the portable form runs (differences up to 2.9e-7).
That portable form takes 2.6 ms a call against 0.3 ms on the 6700 XT: the next kernel to write for 64 lanes.

**No gain:** `LB_Q4_LANE=1` gives right answers now on both cards but is slower (MI25 30.5 -> 22.4, 6700 XT 22.4 -> 14.9 tok/s writing).

**Hot MI25.** Same HIP load, both at 110 W, one at a time: hot 46/61/54 C (edge, junction, memory, still climbing), cool 31/37/43 C, at the
same power and clocks and a slightly lower voltage. The chip and its settings are normal; the heat does not get out.

**After the system update of c4** (kernel 7.2.8 -> 7.3.10, Mesa 26.3.2 -> 26.3.3), one run a card, first run after a reboot: 144/144 on all three
cards; reading at 256: b1 178.4, da 181.4, 6700 XT 135.8; writing 23.3, 27.9, 20.9. b1 is lower than before the update (208 and 30.5); one run
with cold files does not say whether the update did it. To repeat.

**After the update of c4** (kernel 7.3.10-6, Mesa 26.3.3-1): 144/144 top-1 on all three cards. Reading at batch 256: b1 178.4 on the first run after
the boot, then 199.2 and 204.2; da 181.4; 6700 XT 135.8. Writing: b1 23.3 on the first run, then 29.9; da 27.9; 6700 XT 20.9.
The MI25s went back to 26 MHz and 4 W within seconds after the load; on the old kernel they stayed at 1207 MHz and 33 W for minutes.

## Round 20 (2026-12-25): the n-gram table on a card of its own (`lb-table-host`, `LB_Q4_TABLE`)

`lb-table-host --model FILE --device bus:0000:3d:00.0` holds the 11.5 GB table in one card's memory (11.3 GB used) and gives its rows to every
engine of the machine over a local socket; `LB_Q4_TABLE=tcp:127.0.0.1:8190` makes the engine use it, `LB_Q4_TABLE_CHECK=1` compares each row
with the file. If the host goes away the engine reads the file again. The table is then in no RAM at all.

**Right answers.** 20,002 rows compared at start, 0 differ, on the 6700 XT and on the MI25. Logits with the table from the card and from the
file are byte-identical: 512 positions in batches of 64 (b1), 64 one token at a time (da).

**Cost.** 16 rows (one token): 0.11 ms on the 6700 XT, 0.15 ms on the MI25 back to back; about 0.6 to 1 ms while serving, 2 ms when the card sits at its idle
clock. 4,096 rows (a batch of 256): 11 and 19 ms.

**Through Lemonade on c4, both engines busy at once,** prompts of 1,860, 762 and 60 tokens (edit, extract, talk), first word in s / writing in tok/s:

| engine | weights | edit | extract | talk |
|---|---|---|---|---|
| hot MI25, table on the 6700 XT | Q4_K_XL, 6 layers whole, half the file in the other socket's RAM | 92.4 / 7.5 | - | 5.9 / 11.6 |
| cool MI25, 190 W, table on the 6700 XT | IQ2_M, 34 layers whole | 12.5-13.0 / 18.3 | 5.1 / 26.5 | 1.3 / 28.1 |
| hot MI25, 110 W, table on the 6700 XT | same | 13.9-14.1 / 17.5 | 5.6 / 24.5 | 1.4 / 26.2 |
| cool MI25, table on the hot MI25 | same | 13.0-13.2 / 18.1 | 5.1 / 26.7 | 1.2-1.3 / 28.4 |
| 6700 XT, 26 layers whole, table on the hot MI25 | same | 20.7-22.4 / 17.8-19.5 | 7.6-8.6 / 18.6-20.0 | 2.0 / 22.7 |

Same prompts at temperature 0, 220 tokens each: the MI25 and the 6700 XT give identical texts.

**Heat, ten minutes of this:** hot MI25 at its 110 W limit holds 74-76 C junction, 57 edge, 59 memory from minute 3 on; the cool one 55 / 42 / 47 at
about 130 W. With only the table on it the hot one sits at 30 C, 28 W (5.5 minutes); the 6700 XT reached 69 C.

(The first edit after a start took 17 s on both.) The Q4_K_XL row is one or two requests, not a series.

Pitfalls: a file copied to the node lands in the page cache of the socket that copied it; drop it and read it once with
`numactl --membind=` of the cards' socket.

## Round 21 (2026-12-25): the engine asks itself whether a missed expert goes to the CPU or over the bus

`LB_Q4_LANE` not set now means: time both at load, and take the CPU path only if the CPU computes one missed expert sooner than the bus brings
it. `0` always copies, `1` forces the measured path. An explicit slot layout (`LB_Q4_SLOTS`, `LB_Q4_EXPERT_MB`) is left alone. Give it `LB_Q4_PROFILE`:
without one the first experts on the card are a guess (round 19's "no gain" was such a run, with slow CPU rows on top).

**CPU rows for IQ2_S, IQ3_XXS, IQ3_S** (`lb_gguf::kernels_k`, exact, AVX-512 and AVX), one thread, 2,048 columns, Gold 6226: 15,482 / 15,070 / 15,281 ns ->
460 / 575 / 698 with AVX-512, 886 / 877 / 979 with AVX. Checked against dequantise-then-dot by the unit test.

One missed expert on c4 (Gold 6148), ms: IQ2_M 0.14-0.15 on the CPU (1.44 before) against 0.50-0.58 copied; Q4_K_XL 0.14-0.23 against 0.71-0.83.
At eight misses 0.46-1.00 against 5.0-6.0, and 0.56-0.68 against 6.4-10.3. The CPU takes every miss on all three cards.

144 forced and 200 written tokens, writing in tok/s, every miss copied -> the engine's own choice; 144/144 top-1, max |dlogit| 0.0000:

| card | file | copied | own choice |
|---|---|---|---|
| MI25 b1, 190 W | Q4_K_XL, 6 whole layers | 7.77 | 14.13 |
| MI25 b1 | IQ2_M, 34 whole layers | 28.18 | 29.59 |
| MI25 da, 110 W | IQ2_M, 34 | 26.71 | 27.88 |
| 6700 XT | IQ2_M, 26 | 21.23 | 34.88 |

(b1 ran alone, da and the 6700 XT at the same time; one run each.) Through Lemonade, Q4_K_XL on both MI25s at once, hot card, a 1,860-token prompt: first
word 92.4 -> 25.9 s, writing 7.5 -> 12.8; 762 tokens: 35.9 -> 9.2 s, 9.5 -> 14.5. The first figures also had half the file in the other socket's RAM.

## Round 22 (2026-12-25): GTX 1070, page-locked experts, looking ahead with the later layers' routers, reading over one stage

Card: GTX 1070 (8 GB, Pascal, 8-thread host, 31 GB RAM), UD-IQ2_M, no whole layers (`LB_Q4_RES=0`), 25 % of the experts on the card.

**Page-locked experts.** At load the experts' part of the file mapping is registered with CUDA (`cuMemHostRegister`, 12.5 GB in 2.8 s) and the card
fetches a missed expert from RAM itself: 0.09-0.11 ms against 0.47 through a staging copy and 0.39-0.44 on the CPU. So on this machine a miss belongs on the bus,
not on the CPU: the reverse of round 21's c4. The engine measures both and decides. Skipped when less than `LB_LOCK_LEAVE_GB` (6) would stay free, on wgpu, or
with `LB_NO_REGISTER=1`.

**Which experts are on the card.** Profile at the start, live use after. The memory of use was too long and swaps were capped at 4: 172 misses a token against 42
with "most recently used" on a text unlike the profile. `LB_Q4_HEAT_HALF` now follows the copy's cost, no cap.

**Looking ahead** (`LB_Q4_AHEAD=N`, off). Layer L+n's own router run early on layer L's stream, 871 tokens, share of the 8 experts guessed with 8 guesses
(`qwen4-check ahead`):

| ahead | before L's experts | after |
|---|---|---|
| 1 | 74 % | 80 % |
| 2 | 62 % | 66 % |
| 3 | 53 % | |
| 4 | 47 % | |

Writing, tok/s, page-locked, one text (p4), one or two runs each: ring 20.3; bank without looking ahead 22.7-22.8; one ahead 21.9-22.0; one ahead with the cheap guess 22.6-22.7;
two ahead 22.2. It does not pay here: a miss costs 0.1 ms, the guess costs as much. Not tried where a copy is dear (c4's AMD cards, 0.5 ms and up) or where experts come off an SSD.

**Reading.** A batch's experts that are not on the card go into one buffer (`LB_Q4_COLD_SLOTS`, 128) and run as one launch a matrix kind, before one an expert.
2,048 tokens, budget 3,700 MB, one run each:

| | all | after the first batch |
|---|---|---|
| one launch an expert, batch 256, 189 MB fewer experts on the card | 87 | 96 |
| stage, batch 256 | 135 | 159 |
| stage 256 slots, batch 256 | 121 | 139 |
| stage, `LB_Q4_BATCH=512` | 151 | 180 |

Checks, 144 positions against the build before: one token at a time 144/144 top-1, max |d| 0; batch of 64 144/144, 1.8e-5. llama.cpp on the same card (24 layers' experts on the CPU): writes 12.9, reads 269.

**A fault of the stage change, found on the P100 and fixed (acdc69f).** A batch decided whether to bring the experts' input back before the live CPU costs moved, and decided who
computes after: the CPU could get experts without their input (`spin.rs` index panic, then every request failed on that layer). The costs now move first. The failing case
(P100, 36 whole layers, `LB_Q4_BATCH=512`) ran again and passed.

**Tesla P100 (16 GB), t440, budget 10,800 MB, 16K context**, 300 written tokens and a 2,193-token prompt, by hand, one run each on a machine under other load (15-minute load 31-36 of 48):

| build, whole layers | writes | reads |
|---|---|---|
| 865fcfd, 36 | 18.5 | 21 |
| 45a8675, 36 | 33.3-33.7 | 218 |
| 45a8675, 28 + hottest experts of the other 12 | 35.2-35.9 | 222 |
| acdc69f, 36, batch 512 | 33.1-34.4 | 257 |
| acdc69f, 28, batch 512 | 35.8 | 237 |

Through Lemonade (28, 512): writes 35.3, reads 225, a 13,967-token prompt at 259. GTX 1070 through Lemonade (`LB_Q4_BATCH=512`): writes 20.8-22.1, reads 170-190.

## Round 23 (2026-12-25): experts between card, RAM and disk; the CPU writes into the card's memory; the next layer's launches are ready before they are due

Machine c4: two Xeon Gold 6148 (one processor each for a card), MI25 (16 GB, 190 W, PCIe 3 x16) and RX 6700 XT (12 GB, PCIe 3 x16), Mesa 26.3.3, model
UD-Q4_K_XL on an Optane array (4.5 GB/s), UD-IQ2_M on a SATA SSD (0.5 GB/s). Half of a processor's cores for the engine unless it says otherwise. One text (p4:
144 positions given, 120 written), one run a line unless it says otherwise. "Forced" = the given positions one at a time, first token with its kernel builds included;
"written" = the greedy tokens after them, with the kernels built. Speeds of different texts do not compare.

The question was whether the room left on the card can hold the experts of the next one or two layers before they are due, with those of the two layers after that on
their way from the disk into RAM. Short answer: a store in RAM between card and disk pays a lot; having the next layer's **work** ready ahead of time pays a lot; bringing
in **experts** on a guess pays neither from an Optane nor from a SATA SSD, because the misses that are left cost less on the CPU than the guesses cost.

**A store in RAM (`lb-expert-host/src/ram.rs`, `stage.rs`).** When the experts that are not on the card do not fit in RAM (or `LB_Q4_RAM_MB` says so), those used
most stay there, the others are read straight from the disk by threads of their own when a layer names them. Before this the page cache did it, badly. MI25, 6 whole
layers, a memory limit on the process, written tok/s:

| memory | before | store, guesses two layers ahead | store, no guesses |
|---|---|---|---|
| 8 GB | 17.81 | 26.70 | 29.38 |
| 6 GB | 16.82 | 26.31 | 29.04 |
| 5 GB | – | 26.06 | 29.32 |

`LB_Q4_STAGE=2` or `4,3` guesses that many layers ahead with those layers' own routers. Not set, the engine tries two layers ahead for a while and keeps it only if tokens get
faster ([`Tries`]). It said no in every case here (6700 XT, IQ2_M from the SATA SSD, 6 GB: 23.87 without, 21.60 with, verdict -10.6 %). How often the routers name an expert
that is used: one layer ahead 46.9 / 65.1 / 80.9 / 92.1 % with 8 / 16 / 32 / 64 guesses, two ahead 45.4 / 63.5 / 79.5 / 91.3 %.

**Threads (`spin.rs`, `lane.rs`).** With as many computing threads as CPUs the CPU was fastest at load and nine times slower while answering: the driver, the disk and the
writer had no core left. Some stay free now, the engine starts with the fewest threads within 5 % of the fastest, and changes the number when answering shows
another to be clearly better. The threads look for work for 5 ms before they sleep.

**Clocks.** An MI25 left alone runs at a third of its clock between two short launches. Written tok/s with the build of a00cabf: as booted 15.07, `auto` 17.8-20.0, `COMPUTE`
profile 15.06, `high` 17.9-21.6 (105 W, at most 41 C). It stands on `high` while it works, set by the thermal guard, not by the engine. The 6700 XT is best on `COMPUTE`.

**Direct writes (`bar.rs`).** The CPU can reach all of these cards' memory. Experts, the list of what is on the card and the rows of experts the CPU computed are written there by
the CPU itself (8.8-9.7 GB/s with one thread), not through the queue. The card looks up by itself which of the routed experts it has, so its launch does not wait for
the CPU. Launches go over 8 at a time. MI25, 6 whole layers, written tok/s, one step after the other: c42b952 20.79; a00cabf (the store) 18.24; the device
thread looks before it sleeps 22.87; direct writes 25.24; launches in groups of 32 / 14 / 8 / 4: 25.01 / 26.12 / 26.77 / 27.61; the card's own look-up 30.94.

**Kernels on whole words (`spans.rs`).** The matvec of `iq.rs` takes 32 weights at a time at byte addresses, so every load is one word with shifts. 64 weights begin
at a whole word in Q8_0, Q4_K, Q5_K and F32 (128 in Q6_K); with the index known to be small, Mesa joins the loads. Long rows read the activations from
their buffer: in shared memory a row of 8,192 leaves room for one thread of ten. Microseconds a launch, before and after (`qwen4-gemm-check --shapes`):

| matrix | MI25 | RX 6700 XT |
|---|---|---|
| Q8_0 260 x 8192 | 49.8 → 18-19 | 23.9 → 12 |
| Q8_0 8192 x 256 | 18.6-20.4 → 13-14 | 13-15 → 11-12 |
| Q8_0 12288 x 2048 | 115 → 79 | 50 → 26 |
| Q8_0 2048 x 4096 | 55 → 33 | 27-30 → 13-14 |
| F32 256 x 2048 | 25.5 → 13.6 | 15.5 → 14.6 |
| 8 experts in, Q4_K / Q5_K | 43.0 → 21.5 / 44.9 → 24.5 | 27.7 → 12 / 24.6 → 13.4 |
| 8 experts out, Q5_K / Q6_K | 43.1 → 27.4 / 39.1 → 33.6 | 30.5 → 14.2 / 23.8 → 16.6 |
| the head, Q6_K 248320 x 2048 | 1899 → 1155 | 1298 → 1172 |

On by default on Vulkan. `LB_Q4_SPANS=0` the old ones, `1` these on CUDA too (not measured there).

**Hold and go.** With those kernels the experts' launches were twice as fast and a token was not: the card waited for the CPU in each of the 40 layers, which needs the
layer's routing, computes one or two experts and only then queues what follows. Now a layer writes its routing and the experts' input into RAM that the card does not cache
(`Mail`: `VK_AMD_device_coherent_memory`, a last word says that the rest is there), and while the CPU waits for it and computes, the next layer's launches are recorded and
written into a command buffer that is kept back (`HOLD`, `READY`, `GO` in the vendored cubecl-wgpu) until the missing rows are in place. Every miss of such a layer goes
to the CPU, also where a copy would be a little sooner; the engine takes this path when that costs less than the 0.12 ms a layer it saves (`Lane::flows`). `LB_Q4_FLOW=0`: off.
The other way, an event the card waits for, was not built: a process that dies in between leaves the card waiting until it is reset.

Written tok/s:

| card, file, whole layers, budget | kernels of `iq.rs` | `spans` | and hold and go |
|---|---|---|---|
| MI25, Q4_K_XL, 0, 12,000 MB | 31.46 | 37.30 | 45.7-46.7 |
| MI25, Q4_K_XL, 0, 13,500 MB | – | 39.28 | 47.53 |
| MI25, Q4_K_XL, 0, 12,000 MB, 6 GB of RAM | 29.04 | – | 36.41 |
| MI25, Q4_K_XL, 0, 12,000 MB, 5 GB of RAM | 29.32 | – | 35.64 |
| MI25, IQ2_M, 36 | 35.51 | 45.67 | 45.72 |
| MI25, IQ2_M, 0, 12,000 MB | 34.52 | – | 50.21-50.26 |
| RX 6700 XT, IQ2_M, 4, 6,000 MB | 39.76 | 41.33 | 58.07 |
| RX 6700 XT, IQ2_M, 0, 9,500 MB | – | 44.18 | 67.13-68.53 |
| RX 6700 XT, Q4_K_XL, 0, 9,500 MB | 36.50 | 39.93 | 54.0-56.3 |

(c42b952 on the same day: MI25 19.59, RX 6700 XT with IQ2_M and 4 whole layers 24.24.) **No whole layers** on these cards any more: the same card memory holds the
experts used most of all layers, and what they miss is computed while the card has other work.

**Reading.** `qwen4-gpu-check --batch` reads back the 248,320 scores of every position, which no server does; `LB_Q4_PREFILL_ONLY=1` does not, and is what counts. Two changes:

- *Three at once* (`forward_batch`). The card starts at once on the experts it has. Of the others the ones with most uses are written into the card's memory, for good where an
  expert used less makes room, else into the stage, until that would take as long as the CPU needs for the uses of the rest. Before, the card stood still while the CPU
  computed, and copies went through the queue. `LB_Q4_BATCH_DIRECT=0`: as before.
- *All tokens in one launch* of `spans` for the matrices with few rows, which the 4-token kernel or the GEMM did. 64 tokens, ms, MI25 | RX 6700 XT: 260 x 8192 2.52 → 0.34 |
  1.07 → 0.27; 64 x 2048 0.37 → 0.07 | 0.23 → 0.07; 512 x 2048 0.35 → 0.14 | 0.21 → 0.09. The GEMM takes over at 80,000 tokens x rows.

Five texts one after the other, 1,742 tokens, tok/s after the first batch:

| tokens a batch | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| MI25, Q4_K_XL, 961c2ef | 55.7 | 52.4 | 68.1 | 101.6 | 116.7 | |
| three at once | | | 92.5 | | 188.6 | |
| and all tokens in one launch | 108.4 | 144.7 | 136.5 | | **200.8** | 200.2 |
| RX 6700 XT, IQ2_M, 961c2ef | | | 122.5 | 177.0 | 195.2 | |
| three at once | | | 162.3 | | 283.9 | |
| and all tokens in one launch | 145.8 | 173.7 | 205.0 | | **305.3** | 304.7 |
| RX 6700 XT, Q4_K_XL, the same build | | | 134.4 | | 182.0 | |

Experts grouped over the batch (from 64 tokens on) against one product a pair: RX 6700 XT 283.9 against 198.7 at 256, MI25 200.8 against 181.7 at 256, 136.5 against 137.0 at 64. (With the random
routing of `qwen4-gemm-check` the pairs look faster up to 128 tokens: a real text asks for the same experts more often.)

**Checks.** One token at a time, 144 positions against the run with everything in RAM: every combination above 144 of 144 and a largest difference of 0.0000, both cards, both files.
Batches of 64 and 23 on both cards, and of 64 on the MI25 with a limit of 5 GB, 871 positions against this repository's CPU path (`qwen4-check logits`): 871 of 871 and at most 0.0002,
or 870 of 871 and 3.78 with every difference from position 462 on. There the eighth and the ninth expert of layer 16 are 4.8e-7 apart, one step of an f32
(`LB_Q4_TRACE_ROUTE`), and which side of it a run falls on changes with who computes what. The same at position 854 (layer 20, 6.7e-6). Tests: `tests/kept_back.rs` (300 rounds on both
cards), `tests/iq_matvec.rs` (both cards), the unit tests of `lb-expert-host`, `lb-qwen4`, `lb-q4-gpu`. (The message of commit 333dd68 also names batches of 40 and `partial_write.rs`:
those had not run then; round 24 has them.)

**Settings on c4:** `LB_Q4_RES=0`, a budget of 12,000 MB (MI25) or 9,500 MB (RX 6700 XT, with `LB_VK_SUBGROUP=32`) at 4K context, less by what a longer context takes.

Not done: `spans` measured on CUDA; hold and go for layers that are whole on the card; the 64-lane form of the attention over a selection (round 24); the choice of `LB_Q4_RES` by the engine;
the indexer's BF16 matrices in `spans`; two batches under way at a time, so that the CPU works while the card is in the mixers.

## Round 24 (2026-12-25): writing after long prompts, save points that cost what the last turn added, several conversations at once

Machine, cards and files as in round 23, everything in RAM, no whole layers, 12,000 MB for the MI25 (Q4_K_XL) and 8,600 MB for the RX 6700 XT (IQ2_M), context 20,480.

**After 2,048 tokens the MI25 wrote at half speed.** Every speed of round 23 was taken after a short prompt. Past `idx_top_k` cells each of the ten attention layers scores the blocks of
its cache, picks 512 of them and gathers their cells, and on planes of 64 lanes the gather fell back to the portable kernel. Now (`qwen_ops.rs`):

- the attention kernels, dense and over a list, take planes of 32 or of 64 lanes;
- both cards run them as three launches over the whole card instead of one cube a head (`LB_QW_ATTN_SPLIT=1`, in the two profiles);
- the pick finds its key four bits a round, with plane sums, instead of one bit (`qsa_select_wide_kernel`; `LB_Q4_QSA_PICK=portable`: the old one).

`qwen4-pick-check`, ms a call:

| | MI25 before → after | RX 6700 XT before → after |
|---|---|---|
| attention over 2,052 selected cells | 2.59 → 0.166 | 0.298 → 0.103 |
| dense attention, 2,052 cells | 0.581 → 0.152 | 0.207 → 0.141 |
| the pick, 640 / 2,048 / 5,120 blocks | 0.099 / 0.129 / 0.260 → 0.030 / 0.045 / 0.093 | 0.053 / 0.069 / 0.113 → 0.015 / 0.030 / 0.065 |

Written tok/s after a prompt of so many tokens (`qwen4-gpu-check`, 100 tokens written):

| | 400 | 1,700 | 2,400 | 4,000 |
|---|---|---|---|---|
| MI25, 333dd68 | | 39.03 | 20.74 | |
| MI25, now | 47.74 | 46.55 | 41.58 | 41.50 |
| RX 6700 XT, 333dd68 | | 60.14 | 51.85 | |
| RX 6700 XT, now | 64.17 | 65.32 | 56.96 | 54.35 |

**Save points.** `DevModel::checkpoint` read whole buffers: the space for 20,480 tokens, 840 MB, whatever the conversation's length, and `restore` wrote all of it back. The server took two for each
request. "Hello" took 1.4 s to the first word, a second turn 1.1-1.3 s. Now a checkpoint reads exactly the cells it covers, and one that follows another of the same sequence only those after it: the
others are shared (`KvPart`; the cells of a token never change). When the card still holds the text, going back writes the running state only (`restore_same`). Files on disk are as before.

| 2,303 tokens | MI25 | RX 6700 XT |
|---|---|---|
| a checkpoint after 901 more tokens / of all | 118-131 / 173-192 ms | 93-140 / 174-225 ms |
| back to it, the text still on the card | 16-28 ms | 17-40 ms |
| back to it after another text | 36-39 ms | 55-63 ms |

**Several conversations (`lb-server/src/kept.rs`).** The server kept the conversation on the card and nothing else: a 30-token health check between two turns cost the next turn its whole prompt.
Now a conversation that has to leave the card stays in host memory with its save points, and goes on from there. Where two prompts of at least 256 common tokens part, a state is kept (before: only
with saved reads on disk). `LB_PROMPT_CACHE_MB` bounds all of it together; the default is a sixteenth of the machine's memory, at most 8 GB (before: 8 GB for one conversation). 2,200 tokens are about
160 MB. The one used longest ago goes first. Only for decoders whose checkpoint is the whole state (qwen4exp on a card); Inkling 2, LFM2 and qwen35 are as before. The state after a prompt is taken
once the first word is out.

Through the server on the MI25, seconds to the first word, prompts of 2,100-2,200 tokens; before = 333dd68:

| request | before | now |
|---|---|---|
| chat A | 10.76 | 10.94 |
| 29 tokens (a health check) | 0.33-0.39 | 0.20-0.25 |
| chat A, second turn | 9.31 | 0.30 |
| chat B, the same instructions, another question | 9.54 | 0.31 |
| chat A, third turn, after another health check | 9.67 | 0.30 |
| chat B, second turn | 9.44 | 0.36 |
| chat A, fourth turn, after two health checks | 9.62 | 0.40 |
| the turn after a 2,205-token prompt, nothing in between | 1.30 | 0.22 |

**Checks.** One token at a time, 144 positions, both cards, both files: 144 of 144, largest difference 0.0000. Batches of 64 and 40 on both cards and of 64 on the MI25 with a limit of 5 GB, 871
positions against the CPU path: 871 or 870 of 871 (the tie of round 23). `qwen4-pick-check` on both cards: 1,986 lists the same as the host's pick, the gather over `0..n` bit-identical to the
dense attention at 13 lengths. `qwen4-prefix --long` with every product on the card (`LB_Q4_EXPERT_MB`, `--bits`, RX 6700 XT): save points after 1,301, 1,602 and 2,103 tokens, back to each of them, with
the text on the card and after another one, 0 of 496,640 logits with other bits; where the CPU does a part of the products (both cards) the same top-1 and differences no larger than between two plain runs.
Card tests on both cards: `partial_write` 3, `kept_back` 2, `iq_matvec` 9, `p100_variants_bitwise` 3 (the split attention against one launch, bit by bit), `rows_kernels_match_one_row` 3, all passed;
`prefill_kernels_match_decode` and `decode_kernels_match_host` stop where round 18 says they do.
The server: 60 turns of four chats in random order on a toy decoder give the answers each chat gives alone.

Not done: block scores in plane-wide form; the running state (70 MB) kept on the card for the last save point; several conversations for Inkling 2 (its checkpoint would have to hold the K/V cells).

**GTX 1070 (c3, CUDA, UD-IQ2_M, `LB_Q4_RES=0`, `LB_Q4_BATCH=512`).** Engine of the morning (acdc69f) and this one (1790651), same session, one run each; logits of the 144 forced
positions the same (144/144, max |dlogit| 0.0000).

| | acdc69f | 1790651 |
|---|---|---|
| 300 words after 144 tokens, tok/s | 22.90 | 24.47 |
| 144 forced tokens, tok/s | 18.22 | 16.51 |
| reading 2,400 tokens, after the first batch | 173.9 | 174.7 |
| 100 words after 2,400 tokens | 19.38 | 20.28 |
| second turn after a health check or another chat, first word (server) | 11.3-12.1 s | 0.61-0.71 s, the first time 1.61 s |
| second chat with the same instructions, first word | 11.24 s | 0.66 s |

The forced tokens are slower in this one pair (page-locking took 4.2 s against 1.3 s in the same runs, so the machine was not equally quiet); not looked into.

## Round 25 (2026-12-26): prompts in half precision, two cards reading at once

**Switches.** `LB_Q4_HALF_READ=1` reads prompt batches in f16 (off by default; writing stays f32). `LB_Q4_CARDS`, `LB_Q4_SPLIT` and `LB_Q4_BATCH` as before; with several
cards and more than one batch the cards now work at the same time (`Pipe::read_prompt`). `LB_Q4_HALF_SKIP`, `LB_Q4_HALF_TILE`, `LB_Q4_DN_GROUP` and `LB_Q4_WIDE` put single old forms back.

**Speed.** c1, Tesla T10 (layers 0-20) + Tesla P100 (21-39, 190 W limit), UD-Q4_K_XL, all experts on the cards, 36,391 tokens by 2,048:

| | tok/s |
|---|---|
| f16 experts kernel, first form | 1,364 |
| delta rule on 8 state rows a plane | 1,467 |
| experts read-ahead, 128 x 128 tiles, attention in f16 | 1,723 |
| hyper-connection steps in f16, weights off the input's register bank, input made ahead | 2,024, 2,006 |
| the build that is deployed (c4dc7e7: large buffers allocated alone) | 1,977, 1,970 |

Writing on two cards: 35 tok/s after that prompt, 40 after a short one. The drafting block (MTP) still needs one card holding the whole model; copied drafts run over several cards since round 26.
For comparison, Scream-P100 states 2,067 (125 W) and 2,406 (185 W) read, 153 written with drafts, for the same file on two P100s; not run here.

**Accuracy.** UD-IQ2_M, all layers, 3,484 places, f16 against f32 on this build: same top word in 98.68 % of places, in the top five in 99.97 %, KL median 1.9e-5, mean 5.4e-3, largest 1.4.
Not measured for UD-Q4_K_XL over all places. Batches of 2,048 and 1,000 give bit-identical logits; 512 and 300 take other kernels (KL up to 8e-7) and write the same 24 words.

**Card memory.** Two faults that only prompts of changing length show:
- `Gpu::recycle` kept spare buffers by exact size, so every batch length left its own set on the card. Now a larger spare buffer serves a smaller request, and outgrown ones are dropped (`spare.rs`).
- CubeCL's adaptive pool sizes its pages after the largest buffer it ever served. With a layer's experts in it, one small buffer more could take a 563 MiB page, and the card was full. On CUDA,
  buffers from 1 MiB up are now allocated alone (`Gpu::alloc`, `alloc_from`).
After such a failure the server answered `/health` with ok and every request failed: fixed in round 26.

**Tests.** Crate tests on the P100, `LB_Q4_HALF_READ` 0 and 1: all pass but `qk_rope_and_causal_attention_equal_decode_steps_with_gqa_and_a_prior_chunk` (one value 6e-8 off where
the test asks for equal bits); it fails the same way at 4dbcccb, before this round. Through Lemonade on c1: 24 to 30,000 token prompts in mixed order, a tool call, a chat of five
turns, three requests at once, a prompt too long: all answered as they should. The first long prompt after a start waits 12 to 34 s for the kernels to compile.

## Round 26 (2026-12-26): what the card has free, faults that show, copied drafts over several cards

Measured on t440's P100 alone. c1 (T10 + P100) was held for a drive swap: **nothing of this round has run on two real cards yet.** "Two stages" below is one P100 opened twice.

**Memory (CUDA).** With the weights, caches and batch buffers on the card, the engine asks the driver what is free, keeps some for the work and gives the rest to experts.
- `--gpu-budget-mb` is now an upper limit; leave it out for all that is free. Before, the number was believed.
- Kept for the work: 1.0 GB + 0.15 MB a batch token (`LB_Q4_SPARE_MB` sets it). With 0.5 GB and batches of 256 the third request ran out of memory.
- `LB_Q4_SPLIT` left out: layers are split so that the fuller card has the most left over (`fit.rs`). `qwen4-gpu-check --plan 16700,17060 --cap 36864 --batch 2048` shows it
  without a card. For c1's two cards and UD-Q4_K_XL that is 21,19, the split found by hand.
- A card that cannot hold its layers even without experts, or `LB_Q4_RES` layers that do not fit: the start ends with the sizes and what to change.
- Not on Vulkan: no free memory from the driver there, so the budget (default 9000) and an even split, as before.

**After a full card.** CubeCL marks what a failed launch should have written, and skips every later launch that reads it, so one failure ended every request until a restart. Now the working
buffers are written again (`DevModel::recover`), and a pass as long as the failed prompt (at most 2,048 tokens) is tried. `/health` says `error` (503) from the failure until that pass
works. Tested by filling the card from another program: that request fails, the next one (16,928 tokens) is answered, no restart.

**Copied drafts over cards** (`LB_Q4_COPY=3`, at most 3 with this model). Two stages, 48 tokens, all drafts right and one wrong in every pass: the same most likely token at every place, logit
difference 0. Through the server, a file to print again with one name changed: 33 to 43 tok/s, the same words. The first pass of a length compiles its kernels, and that time was taken for its
price (1,097 ms; really 64), so drafting stopped after two tries; now each length is timed at the start.

**Tests.** Half-precision accuracy as in round 25, every figure. Server 64, split 4; crate tests as in round 25, with the same one known failure.

### Round 26 on the T10 + P100 of c1 (2026-12-26, build 9fea3b0, UD-Q4_K_XL, batch 2,048, context 36,864)

- **Answers.** 23 of 23 checked answers right through Lemonade (up to 30,089 tokens, a growing conversation, three at once, a tool call); a prompt over the context is refused and the next one answered. Lowest free memory 1,111 MiB on the T10, 1,718 MiB on the P100.
- **Split.** The engine picks 22 + 18 layers here (`--plan` with this morning's numbers said 21 + 19). It evens out the free memory, not the work: 36,391 tokens read at 1,950 and 1,940 tok/s, against 2,019 with `LB_Q4_SPLIT=21,19` (one run). Same words. The c1 adapter therefore sets 21,19. Open: weigh the split by the time each card needs.
- **Copied drafts.** Printing a file again with one name changed: 58.4 and 58.4 tok/s with drafts, 36.7 and 38.6 without. New text: 40.2 with, 40.3 without. Same words in all four cases.
- **Not good yet.** The first request with a tool list after a start took 22.8 s before the first word (187 tokens), the first 4,000-token prompt 9.2 s. Cause not looked into.

## Round 27 (2026-12-27): the most used experts on the cards, the rest in RAM; one engine over two cards against two engines on one RAM copy

c1, Tesla T10 + Tesla P100, UD-Q4_K_XL, batch 2,048, context 36,864, `LB_Q4_RES=0 --gpu-budget-mb 8000`, `LB_Q4_COPY=3`. Greedy, up to 400 tokens written. Tokens/s.

| | card memory T10 / P100 | read 4,063 (first long prompt) | read 14,942 | read 29,126 | write (4 texts) | copy a file | 6 answers |
|---|---|---|---|---|---|---|---|
| every expert on the cards, one engine | 13.9 / 14.9 GiB | 136 | 1,660 | 1,755 | 40.0-40.2 | 59.3 | right |
| hot experts, one engine, profile of 12-21 | 11.4 / 11.8 GiB | 139 | 712 | 1,003 | 34.8-38.3 | 48.3 | right |
| the same, lock shared by both cards, new profile | 11.4 / 11.8 GiB | 197 | 869 | 1,236 | 35.2-38.7 | 48.9 | right |
| two engines at once: T10 | 14.4 GiB | 176 | 524 | 537 | 32.2-38.1 | 41.0 | right |
| two engines at once: P100 | 14.5 GiB | 220 | 505 | 502 | 25.8-30.3 | 36.0 | right |

- **Two engines** (one a card, 10 CPU threads each, `--cpunodebind=1` both): about 68 tok/s written together against 38 for one engine given two requests, which it answers one after the other (the second waited 11.0 s). Alone each writes as fast as with the other at work (T10 32.7-38.1, P100 26.6-30.8), so the CPU and RAM are not the limit at this load.
- **RAM:** both map one file: 34.6 GB shared, 0.6 GB of its own each (`smaps_rollup`).
- Each card holds 7.0 GB of experts in the two-engine form (3,368 and 3,393 of 10,240; 82.3 % of the recorded picks), 7.4 GB in the one-engine form (98 % of the picks of its layers).
- **Fault fixed:** the second card of one process got `CUDA_ERROR_HOST_MEMORY_ALREADY_REGISTERED` and went on without the page lock (a copied expert 0.82-1.08 ms instead of about 0.2). The first card now locks the experts of all layers, portable, and the others share it. The gain in the table (1,003 to 1,236) is lock and profile together; they were not measured apart.
- **Profile:** `packing/qwen4-35b-a3b.lbq4prf` is now the written tokens of 12-24 and 12-25 (124,216). Replay on 12-25 with 37 % of the experts held: profile of 12-21 76.6 %, written tokens of 12-24 alone 84.8 %, best a fixed set could do 85.3 %. For prompts it is poor in every form (38 %; built on prompts 61 %), which is why reading loses more than writing.

## Round 28 (2026-12-27): against Nauti-Strata on the same cards; Muse Glimmer's baseline

c1, Tesla T10 + Tesla P100 at stock power, the same file (UD-Q4_K_XL), context 36,864, greedy, thinking off, 6 of 6 check answers right for every run.
Nauti-Strata 9deb5234a. Reading is warm (third round of prompts, nothing cached); the two longest are single runs. Tokens/s.

| read | 516 | 1,958 | 4,232 | 7,390 | 14,942 | 29,126 |
|---|---|---|---|---|---|---|
| ours, everything on the two cards | 478 | 840 | 1,169 | 1,472 | 1,660 | 1,755 |
| Strata over the two cards | 400 | 644 | 594 | 620 | 648 | 690 |

| write | story | explain | code | copy a file |
|---|---|---|---|---|
| ours over the two cards | 40 | 40 | 40 | 59 |
| Strata over the two cards | 76 | 87 | 106 | 171 |
| ours, one engine a card, both at work (T10 / P100) | 38 / 30 | 36 / 29 | 32 / 26 | 41 / 36 |
| Strata, one engine a card, both at work (T10 / P100) | 83 / 60 | 83 / 59 | 90 / 64 | 153 / 111 |

- **We read faster at every length measured, they write 1.9 to 2.9 times faster.** They use the model's own draft layer (about one draft a pass, 54 % taken) and a pass of 2 tokens
  costs them about 20 ms. Ours: 24.4 ms for 1 token, 45.6 for 2, 52.0 for 3, 62.7 for 4, and no draft layer on a split model (`Pipe::has_mtp` is false with two stages).
  A cheap pass of 2 comes first: at 45.6 ms for two tokens even a draft that is always right gains little.
- **Correction:** the 136 tok/s for a 4,063-token prompt in round 27 was the first long prompt after a start. It loses about 28 s once.

**Muse Glimmer 1.5 30B (dense, UD-Q4_K_XL), llama.cpp, same cards**, context 36,864; "drafts" is its DFlash 2 drafter (Q4_K_M). Tokens/s. The two rows marked * are
from the longer set (400-token texts, read 13,568), the others from a short one (250-token texts, read 3,995); the server's own timings.

| layers T10 / P100 | drafter | read | story | explain | code |
|---|---|---|---|---|---|
| 12 / 40 | none | 173 | 16.0 | 16.0 | 16.0 |
| 30 / 22 | none | 303 | 18.4 | 18.4 | 18.4 |
| 44 / 8 | none | 570 | 20.8 | 20.8 | 20.8 |
| 12 / 40 * | T10 | 172 | 23.6 | 21.5 | 20.3 |
| 30 / 22 * | T10 | 297 | 28.9 | 28.9 | 26.9 |
| 44 / 8 | T10 | 502 | 33.5 | 33.3 | 30.6 |
| 44 / 8 | P100 | 480 | 31.8 | 31.7 | 28.8 |

- Every layer moved from the P100 to the T10 takes about 0.45 ms off a written token (the same slope between 12, 30 and 44 layers), although the P100 has the faster memory. So in
  llama.cpp the P100 is held back by its kernels. Our own Q4 one-row kernel read 310 to 320 GB/s of the P100's 605 (docs/WORK_TO_WEIGHTS.md): about level with a T10, not ahead of it.
- 44 / 8 with the drafter fills the T10 (15.0 of 16 GiB).
- 17 x 23 came back right in every short run. The find-a-word checks prove nothing here: the model was still thinking when its 60 or 500 tokens ran out.

**Slow first request, found.** The server warmed up with 4 tokens, a value meant for the CPU pass, so the kernels of a prompt batch were built inside the first request.
Same engine build, fresh start each, first request of 691 tokens: warm-up 4: 28.8 s; 128: 8.4 s; 700: 2.9 s (the later prompts read alike in all three). The time moves to the start:
27.6 s, during which `/health` says loading. A card now warms up with 700 tokens (`warm_up_tokens`), the CPU pass still with 4. Measured by setting `LB_WARMUP`
on build 9fea3b0; a build with the new default has not been started on c1 yet.

## Round 29 (2026-12-27): kernels for the P100 and the T10, and cheap passes of 2 to 4 tokens

c1, Tesla T10 (21 layers) + Tesla P100 (19 layers), UD-Q4_K_XL, context 36,864, every expert on a card. Milliseconds a pass, the middle of 16
(`qwen4-gpu-check --passes 4`); "check" also returns the likeliest token of every position and can be taken back.

| | 1 written | check 2 | check 3 | check 4 |
|---|---|---|---|---|
| round 28 kernels, a read after every layer | 17.9 | 44.5 | 42.3 | 44.1 |
| no reads inside a short pass (89cefdf) | 17.9 | 26.1 | 32.2 | 39.6 |
| + weights decoded once for 2 to 4 tokens (`lb_q4_gpu::several`), BF16 in `spans` | 17.8 | 23.3 | 28.3 | 35.0 |

(The first row already has the new one-token kernels; the build before them needed 24.4 ms for one token.)

Server, the same five texts, 300 tokens each, greedy (tokens/s): story, explanation and code 40.3 -> 55.4; copying a file with one word changed 59.8 -> 102.1.

**What it was**
- *One matrix shape for all cards was wrong.* `spans::rule` now has rows for GP100 and for Turing and later: units a row and rows a unit, each measured with the
  file's own matrices (`qwen4-gemm-check --shapes`). On these cards the activations belong in shared memory; straight from the buffer the same shape takes up to 3 times as long.
- *Address sums.* LLVM could not fold offsets into loads because the sums could wrap. They are now marked no-wrap (vendor/cubecl-llvm, vendor/pliron-llvm); worth sending upstream.
- *A pass of 2 cost 2.5 passes of 1* because every layer started a read-back, a leftover from cards that hang in long chains. Up to 8 tokens on CUDA now run through.
  **First guess, wrong:** that the depth of those waits was too small. A depth of 64 changed nothing; starting the reads was the cost.
- *A read of one position brought back the whole buffer* (64 MB, 23 ms). `store::first_bytes` cuts it to what was asked for: 41 -> 18.4 ms.
- *BF16* (keys and values of the layer embeddings, the indexer): 8192 x 2048 in 234 us instead of 511 on the P100, 220 instead of 411 on the T10.

`several` against the kernel before it, microseconds, P100 / T10: 12288 x 2048 Q8_0, 4 tokens 205 -> 138 / 210 -> 124; 8192 x 256 Q8_0, 4 tokens 97 -> 16 / 69 -> 16;
output head Q6_K, 2 tokens 3,153 -> 1,505 / 2,436 -> 1,397. Rows of 4,096 and 8,192 weights and the F32 router gain nothing and keep the old kernel.

**How much is left in the one-token kernels.** Plain CUDA written by hand (nvcc, the file's own layout) needs 70 us for 12288 x 2048 Q8_0 on the P100, ours 90; for the
other matrices it is no faster than ours. Reading memory alone runs at 602 GB/s (P100) and 394 GB/s (T10). So on the T10 the large matrices are near the limit; the
P100 might gain about 5 % of a pass, and only with weights stored in another order. A small launch costs a card about 2.3 us (round 16), so fusing them is worth 4 % at most.

**Accuracy.** 871 of 871 positions with the CPU path's likeliest token on both cards (UD-IQ2_M, largest logit difference 6.2e-4 on the P100, 5.9e-4 on the T10). Passes of
4 tokens on the pair, all drafts right or one wrong in every pass: 200 of 200 positions as in one-token passes.
1,200 tokens of the Q4_K_XL file on the pair, build 89cefdf against this one: the same likeliest token at all 1,200, largest logit difference 6.8e-5.

**The server's texts changed with this build, and why.** Three of five greedy texts part from the old build's within the first 130 words. Cause: the half-precision
prompt read (`LB_Q4_HALF_READ=1`). A sum that differs in its last bit can round to another half, a step about 1,000 times larger. With `LB_Q4_HALF_READ=0` both builds write
the same five texts to the letter (hash 4e3db027). So a text hash compares builds only with the half read off.

Card tests: `prefill_kernels_match_decode` fails on both cards by one unit in the last place (0.19770558 against 0.19770552). It fails the same way on ddf0adb, before this
round; left open.

## Round 30 (2026-12-27): the model's own draft layer over two cards, beside the copied drafts

`LB_Q4_MTP=1` loads the file's draft layer (MTP) on the last card, for greedy and sampled requests, on one card or several. It takes about 0.75 GB there, so the
planner gives that card less: on the T10 + P100 with 36,864 tokens of context 22 + 18 layers instead of 21 + 19 (a fixed `LB_Q4_SPLIT=21,19` is refused).
Where the context has something to copy, the copied drafts go first (`LB_Q4_COPY`); else the draft layer is asked, one draft at a time, for as long as the next one is
worth its time by the measured prices (`draft::Guess`). `LB_MTP_DEPTH` is the most in a pass (default 3). `LB_MTP_FLOOR` is gone.

**What a draft costs:** 2.9 ms after a pass of one token, 3.2 ms after a pass of two; 1.4 ms of it is the output head. The head now scores only the first 131,072 words
for a draft (`LB_Q4_MTP_WORDS`). One draft a pass, always checked, 300 tokens, `qwen4-gpu-check --spec` (tokens/s; without drafts 55; in brackets drafts that were right):

| words | p1 | p2 | p3 | p4 |
|---|---|---|---|---|
| 248,320 (all) | 50.9 (54 %) | 69.1 (92 %) | 63.3 (74 %) | 71.9 (100 %) |
| **131,072** | 52.7 (54 %) | 70.8 (92 %) | 64.6 (73 %) | 72.3 (95 %) |
| 65,536 | 52.6 (53 %) | 71.4 (90 %) | 65.5 (73 %) | 67.6 (82 %) |
| 32,768 | 52.3 (50 %) | 71.0 (88 %) | 64.6 (69 %) | 61.8 (66 %) |

(The first prompt of each run includes compiling.) Every run wrote the same tokens as without drafts.

**Server**, same texts as round 29, 300 tokens each, greedy:

| | story | again | explanation | code | copy of a file | 4,222 tokens read |
|---|---|---|---|---|---|---|
| round 29, no draft layer (split 21,19) | 55.4 | 55.4 | 55.5 | 55.4 | 102.1 | |
| draft layer, split 22,18 | 57.4 | 57.0 | 63.8 | 68.5 | 103.1 | 680 |
| half read off, no draft layer | 55.9 | 56.0 | 55.9 | 56.1 | 97.7 | 345 |
| half read off, draft layer | 54.3 | 57.7 | 61.9 | 68.1 | 97.6 | 354 |

Other requests with the draft layer (without it, half read off, in brackets): a second turn 56.6 to 59.0 (50.6), a sampled story at temperature 0.7 54.1 (55.0),
German 55.0 (55.4), Chinese 54.2 (55.1), two requests at once 65.6 and 61.9 (55.9 and 56.0). 4 of 4 answers right in every run. So the draft layer pays on code,
explanations and lists, and neither helps nor hurts where its drafts are poor: there `Guess` stops asking.

With `LB_Q4_HALF_READ=0` the five texts are the same to the letter with and without the draft layer (hash 4e3db027).

**A fault found on the way: one slow pass spoiled the prices.** The first pass after a prompt of 4,222 tokens waited for the prompt's work and took about 250 ms. It moved
the scale all prices share; the longer passes, still in their first tries, were then fitted to the wrong scale. A plain pass was thought to take 66 ms instead of 18, drafts always
seemed to pay, so no plain pass ran to correct it, and nothing was copied any more (copying 98 -> 66 tokens/s). Now a pass counts as at most twice its known price, and a plain pass
is measured again every 64. Test: `one_slow_pass_does_not_spoil_the_price_of_the_rest`.

**Kernels built in the middle of an answer.** After a rest the draft layer caught up with a batch of 5 or 17 tokens through the whole block: tiles of 16 and 32 rows
that nothing had used yet, 458 and 346 ms the first time. Now the tokens before the last one only write their cells (4.2 instead of 6.3 ms for 17), and the server builds the kernels
of short batches at the start (`warm_short`, 3.4 s). The first read of 4,222 tokens went from 550 to 680 tokens/s with it.

**RTX 2060 (c1, the T10's rule).** `qwen4-gemm-check --shapes`: all matrix kinds of the file, one token, 3,194 us with the old kernels, 2,284 with the shapes the T10 likes best,
2,257 with its own best: 1 % apart, the rule stays. With 2 and 3 tokens the 12288 x 2048 Q8_0 matrix would gain from 4 rows a unit (163 -> 134 us and 185 -> 165 us); not changed.
`several_tokens` 3 of 3 and `iq_matvec` 9 of 9 pass on the card.

**Known limits.** A save point does not carry the draft layer's cells: after loading one the first drafts are worse, the text is not. Prices of the RTX 2060s and the AMD cards
are not measured.
