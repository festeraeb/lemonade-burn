# Inkling-2-Mini in lemonade-burn: design

Date: 2026-11-28. Branch: `fable/engine-inkling2-2026-11-28` (from `cesarops/lb-qwen35-routing-scrape-2026-11-24`, 8e62e8a).

## 1. Intent

Add Thinking Machines' Inkling-2-Mini (GGUF arch `inkling2_loop`, released 2026-11-20) to lemonade-burn as a
lasting engine family, not a one-off demo. It must be correct against llama.cpp first, then fast on small
cards with the experts mostly in system RAM, and it must use what our routing scrapes already show about this
model. The first two target cards are deliberately small: a Quadro M2200 (Maxwell sm_52, 4 GB, Windows laptop
with 48 GB DDR4) and the Quadro P1000 on c2 (Pascal sm_61, 4 GB, Linux). Together they cover Maxwell and Pascal
at 4 GB; the P100 nodes are a later, easier target.

Why our own engine and not llama.cpp: we can change it (placement, caching, scheduling, scrapes), and the
fleet already runs it. llama.cpp stays as the reference we check against.

## 2. Goals, non-goals, anti-goals

Goals
- G1. A CPU reference decoder (`crates/lb-inkling2`) that matches mainline llama.cpp (b12715 or later) on the
  Mainline_Support GGUFs, layer by layer and in teacher-forced logits.
- G2. NVFP4 (GGUF type 40) in `lb-gguf`: dequant, an exact scalar dot, an AVX2 dot, bit-checked against libggml.
- G3. A device path: trunk (attention, router, loop control, norms, output head) on the GPU through CubeCL;
  experts split between GPU-resident slots and CPU misses, with placement and caching tuned to Inkling's
  routing pattern (section 6).
- G4. Runs on the M2200 (Windows) and the P1000 (Linux) inside 4 GB, with card profiles for both.
- G5. Writes NautiBurn routing scrapes with unambiguous slot/pass labels.
- G6. Served by `lemonade-burn-server` behind a feature flag (OpenAI chat, hand-ported chat template).

Non-goals (this branch)
- Vision (mmproj), DSpark speculative decoding, multi-request batching, contexts past 32K, P100 tuning,
  root-layout ("Unsloth looped") GGUFs. Mainline_Support layout only.
- Quants other than Mainline_Support UD-Q4_K_XL on the device path. Its types are NVFP4, Q8_0, BF16, F32
  only. Other Unsloth quants (IQ4_XS, Q5_0, Q4_K, IQ4_NL in UD-IQ4_XS) are a follow-up: CPU dequant first,
  device kernels later.

Anti-goals (would count as failure even if it runs)
- Numerics that drift from llama.cpp without the gap being measured and explained.
- Breaking the qwen35, lfm2, BitNet or MiMo/DeepSeek paths, or their parity numbers.
- Baking in P100 assumptions (16 GB, all experts resident, CUDA-only) into shared code.
- Claiming speedups that were estimated, not measured ([measured]/[estimate] tags as in WORK_LOG).

## 3. Facts the design rests on

Model (from the GGUF header and llama.cpp master `src/models/inkling2*.cpp`):
- 24 physical layers, E=2304, 24 Q heads / 8 KV heads, head dim 128, no RoPE. Layers 6-17 run 3 times;
  every pass restarts from the prelude output (layer 5's output); passes 2-3 get a "message" mixed from the
  previous pass and gated into Q/K/V/FFN inputs by low-rank `loop_*_ctrl_{down,forget,gain}`.
- 48 cache slots: slot = physical layer for pass 1 (0-23), `24 + (pass-1)*12 + (ip-6)` for passes 2-3.
  Each slot has its own KV cache and conv state; weights are shared (`phys(il)`).
- Attention: global at physical 5, 11, 17, 23 (slots 5,11,17,23,29,35,41,47), sliding window 1024 elsewhere.
  Learned relative-position bias (`attn_rel` projection x `attn_rel_bias` table, 1024 bins + zero row),
  per-head per-token sink, Q/K L2 clip at 22.627, RMS-normed V, log-scale `tau` on global layers,
  sigmoid output gate, causal 4-tap convs on K, V (plus dynamic taps on global layers), attention output and
  FFN output. "Attention residuals": block-start states at layers 0/6/12/18 mixed back in by `*_res_query`.
- MoE: 128 experts, top-8, sigmoid router in F32, `exp_probs_b` bias for selection only, weights normalised
  then x8, fused gate_up (first half gate), SITU activation `4tanh(g/4)*sigmoid(g)*25tanh(u/25)`, no shared
  expert, per-expert F32 output scales `ffn_{gate_up,down}_exps.scale`.
- Output: mix, RMS norm, Q8_0 head, softcap 30, vocab padded 201024 -> 200058. Tokenizer: gpt2 BPE with the
  GPT-4o (o200k) pre-tokenizer, no BOS, EOS = EOT = 200006.
- Weight types (UD-Q4_K_XL): experts NVFP4 in 20 of 24 layers, Q8_0 in 4; attention Q8_0; small projections
  BF16; norms, loop control, router F32. UD-IQ4_XS adds Q6_K/Q5_K/IQ4_XS/IQ4_NL/Q5_0/Q4_K; every Unsloth quant
  keeps NVFP4 experts, so NVFP4 is unavoidable.
- NVFP4: 64-value blocks of 36 bytes (4 UE4M3 sub-block scales, 32 nibble bytes), value =
  `kvalues_fp4[n] * ue4m3(d) * 0.5`; llama.cpp's CPU path quantises activations to Q8_0.
- Sizes: one NVFP4 expert (gate_up + down) is about 4.48 MB; everything except experts is about 1.3 GB
  (Q8_0 attention 0.68 GB, output head 0.49 GB, F32 loop control and router 0.14 GB); KV at 16K context is
  about 0.27 GB with q8_0, 0.5 GB F16.

Routing pattern (our scrape: `/data/www/cesarops/moehist/galaxy/data/inkling-2-mini.json` on the T440,
about 15k decode tokens, 5.76M picks, slot-labelled as llama.cpp's cache slots; per-token numbers come from
its single 59-token replay, so they are indicative only):
- Loop passes reuse experts. Within one token, consecutive passes of a looped layer share about 5 of 8
  experts; the 3 passes touch about 13 distinct experts instead of 24; 56-72% of pass 2/3 routing weight
  lands on experts pass 1 already used. Physical layer 17 is the exception (passes diverge, but pass 1 is
  very concentrated: 18 experts cover 90%).
- Temporal locality: 86% of picks were used at the same slot in the previous 16 tokens, 92% in 32.
- Static placement ranked by expected uses per token (passes summed): 450 experts (about 2 GB) serve about
  49% of expert computations, against 15% uniform; nearly all of them are in layers 6-17.
- Prior engine result (docs/ENGINE_RESIDENCY.md, LFM2): a static top-frequency plan is about 2x worse than
  SLRU on held-out traces; decayed LFU only adds 2-5%; Belady would add 60% but needs prediction. Inkling's
  pass-1 picks are a free, partial prediction for passes 2-3.

Engine (read at 8e62e8a and on `origin/fable/engine-mimo-deepseek-2026-11-21`, "SIB"):
- Family crate pattern: `lb-qwen35` (CPU reference `lib.rs`, CUDA `device.rs`/`pipeline.rs`, check binaries)
  and SIB `lb-mimo2`/`lb-deepseek4` (CPU, batched `forward(tokens, cache, taps)`, per-layer dump parity,
  `lb_gguf::act::act_round` emulating ggml's activation rounding, sinks and SWA in mimo2).
- `lb-gguf`: mmap reader; types are added in `types.rs`; SIMD dots dispatch through `simd_level()`. MXFP4,
  `GgufSet`, `act.rs` and the `ggml_ref_check` dequant gate exist only on SIB.
- Residency, SLRU cache (`ExpertSlots`), CPU-miss path and placement-from-scrapes exist only in `lb-lfm2`
  (Q4_0) and `lb-q4-gpu`; qwen35 keeps all experts resident. `lb-expert-host` has placement JSON v1 and
  CPU/GPU backends. Nothing in the repo handles repeated (looped) layers.
- GPU: CubeCL kernels for Q4_0, Q5_K, Q6_K, Q8_0, LittleBit, ternary; no BF16 or FP4 device kernels; wgpu and
  CUDA (nvrtc, dynamic loading). On wgpu, host-to-device copies run 0.3-1.6 GB/s with no pinned memory and a
  2 GiB buffer limit. No sm_52 profile; `nvidia-pascal-sm61.json` (matches P1000) is unmeasured.
- Server: `Decoder` trait in `lb-server/src/main.rs`, per-family `is_x`/`load`, `ChatStyle` rendered in Rust
  (no jinja engine).

Hardware and references
- M2200 laptop: Windows 11, i7-7820HQ (4c/8t, AVX2, no AVX-512), 48 GB DDR4-2400 in 3 sticks (part of RAM is
  single-channel), driver 573.22 (CUDA 12.8). No CUDA toolkit or NVRTC installed; Vulkan works.
- c2: Quadro P1000 (sm_61, 4 GB), 64 GB RAM, Linux. Reached through `fleet-power` on the T440, which wakes
  the node. Operator rule (2026-11-28): wake and use it when needed, but post the claim on Buzz `#ops` and
  check for objections first; the same goes for any other fleet node.
- References: T440 has mainline llama.cpp b12715 (`/mnt/raid0/engines/llama.cpp/20261124-mainline-scrape-*`)
  and the scrape builds; its Inkling copy is root-layout UD-Q3_K_XL, so the Mainline_Support file must be
  fetched there too. The laptop is downloading Mainline_Support UD-Q4_K_XL to `C:\AI\models\Inkling-2-Mini`.

## 4. Approaches considered

- **A. Reference first, then device (chosen).** CPU decoder with layer-by-layer parity against llama.cpp,
  then the GPU trunk and expert placement checked against that decoder. Slower to the first fast token, but
  every later speed change is checked against a decoder known to be right, which suits a model this unusual
  and an engine meant for later use. Chosen by the author (user: "your choice").
- B. GPU/CPU split from day one, checked only end to end. Faster to a usable M2200 demo, but a wrong loop
  gate or bias table on the GPU would have no CPU reference to bisect against.
- C. A general "looped MoE" framework first. Designs for one model with nothing to test it against; the
  reusable parts fall out of A anyway.

## 5. Design

### Phase 0: lb-gguf groundwork
- Merge SIB (`origin/fable/engine-mimo-deepseek-2026-11-21`) into this branch with a real merge, not
  cherry-picks, because `lb_gguf::act` arrives in the same commit as `lb-mimo2` and partial ports would
  collide later. This also brings MXFP4, `GgufSet` and `ggml_ref_check`, and keeps the MiMo/DeepSeek checks
  runnable on the combined branch; re-run their check binaries once after the merge and after the lb-gguf
  changes. No PR target is chosen on this branch; it is pushed to the T440 repo only when asked.
- Add NVFP4: `GgmlType::Nvfp4` (id 40, block (64, 36)), UE4M3 decode, `dequant_nvfp4_block`, scalar and AVX2
  dots against Q8_0-rounded activations (matching ggml's `vec_dot_nvfp4_q8_0`), plus an exact-f32 dot for
  the CPU-miss path. Unit tests on synthetic blocks; dequant bit-gate against libggml with `ggml_ref_check`.
- `lb-addmodel probe` learns `inkling2_loop` keys so the scaffold reflects the real config.

### Phase 1: CPU reference decoder, `crates/lb-inkling2`
- Layout follows SIB mimo2/ds4 (batched `forward(tokens, cache, taps)`), with config read from GGUF keys and
  `phys(slot)` weight sharing. Cache holds 48 slots, each with KV (`[pos][n_kv*hd]`, F16-rounded as ggml) and
  a 6656x3 conv state. Implements every op in section 3; activation-rounding emulation on by default, off by
  env, like `LB_MIMO_ACT_EMU`.
- Tokenizer: byte-level BPE from GGUF with an `INKLING2_PRE` (GPT-4o) regex, `ignore_merges`, vocab cut to
  200058. Chat: `ChatStyle::Inkling2` hand-ported from `chat_template.jinja` (roles, `Thinking effort level`
  line, thinking blocks, tool declare/invoke), checked against a jinja2 render in a unit test.
- Taps use llama.cpp's callback names with the cache slot as the layer index, so dumps line up 1:1.

Parity (gate for leaving phase 1). Two tiers, because a 48-slot chain with loop feedback will compound
any router near-tie (SIB saw full-chain rel L2 of 0.06-0.37 once one expert flipped):
- Reference outputs come from mainline llama.cpp b12715+ on the T440, CPU only, on the Mainline_Support
  UD-Q4_K_XL file: per-slot activation dumps (eval-callback tool, as SIB) and teacher-forced logits
  (`scripts/qwen/ref_logits.c` pattern, `logits` and `logits1` modes).
- Hard gate, isolated: an `--isolate` mode feeds each sublayer llama.cpp's own inputs (attention incl.
  rel-bias/sink/convs, attention-residual mix, loop control, router + top-8, experts, output head). Every
  isolated op at every slot must reach rel L2 <= 1e-3 with emulation on, and the router must pick the same
  8 experts whenever llama.cpp's 8th/9th logit margin exceeds 1e-3.
- Hard gate, end to end: teacher-forced top-1 agreement at least llama.cpp's own batch-vs-token-by-token
  agreement on the same prompts (measured, not assumed); greedy continuation from 3 prompts matches for 64
  tokens or the first divergence is shown to be a near-tie.
- Reported, not gated: full-chain per-slot rel L2, per-slot expert-set agreement, KL. Numbers and any gap
  explained in `docs/MODEL_INKLING2.md` and WORK_LOG.

### Phase 2: device path
- Trunk on the GPU through CubeCL, one source for wgpu and CUDA: existing Q8_0 matvec/GEMM for attention and
  the output head; small BF16/F32 matrices (sink, conv_proj, loop control, router) converted to F32 at
  upload; new kernels for the attention variant (relative-bias table, sink, SWA window, tau, clip), the
  4-tap convs with per-slot state (reuse lfm2's conv kernels where the shapes fit), attention-residual mix,
  loop control and SITU.
- Experts: a shared expert-cache layer generalised out of lb-lfm2/lb-q4-gpu (`Placement`, `ExpertSlots`,
  CPU-miss pool) so lfm2 keeps working and Inkling uses it; a CubeCL NVFP4 routed matvec for resident
  experts; CPU misses with the AVX2 NVFP4 kernel. Q8_0 expert layers go through the same path.
- Runtimes: P1000 uses CUDA (pinned DMA available). M2200 uses wgpu/Vulkan by default, because no NVRTC is
  installed; CUDA on sm_52 is supported if NVRTC is present (CUDA 12.x only; CUDA 13 dropped Maxwell). Given
  wgpu's slow copies, the M2200 favours a slowly changing resident set plus CPU misses over per-token DMA.
- Card profiles: add `nvidia-maxwell-sm52.json`; measure and fill `nvidia-pascal-sm61.json` for the P1000.
  `Q4Math` and any FP16 path stay F32 on sm_52 (no fast FP16 there).
- Speed target and scope: decode first. The bar is mainline llama.cpp on the same card, same file, with
  `-ngl 99 --cpu-moe -fa on` (plus `--no-op-offload` / small `-ub` as issue #32910 requires). Phase 2 is
  done when our decode tok/s at 4K context meets or beats that bar on both cards, or the shortfall is
  measured and explained. Prefill: trunk GEMMs (Q8_0, existing) and batched attention are in scope;
  experts during prefill run on the CPU (batched NVFP4 x Q8_0 on AVX2), and a CubeCL NVFP4 GEMM is a
  follow-up, not this branch. Section-6 policy comparisons stop after SLRU, SLRU + pass hints and static
  have each been measured on both cards.
- VRAM budget at 4 GB (first cut, to be measured): trunk and head about 1.3 GB, KV and conv state up to
  0.3-0.5 GB, work buffers about 0.3 GB, leaving about 1.5-2 GB, i.e. 330-450 NVFP4 expert slots.

### Section 6: MoE placement tuned to Inkling (part of phase 2)
1. Cache key is the physical (layer, expert), never the slot, so passes 1-3 of a looped layer share one
   resident copy. This alone turns the measured pass reuse into hits.
2. Initial resident set from the scrape histogram with passes summed: rank (physical layer, expert) by
   `sum over the slots of that layer of 8 * share(slot, expert)` (expected uses per token) and take the
   top N that fit. The analysis scripts behind section 3's numbers are committed under `scripts/inkling2/`.
   Input is NautiBurn scrape files or the galaxy JSON; a small tool writes the existing placement JSON v1.
   The current galaxy data is a seed only: it may come from a different quant (the fleet ran root-layout
   UD-Q3_K_XL), though its slot numbering matches llama.cpp's cache slots (checked by pass pairing).
   Held-out traces for the policy measurements are captured fresh: run the T440's mainline scrape build
   (`20261124-mainline-scrape-*`, writes NautiBurn files) on the Mainline_Support UD-Q4_K_XL with a fixed
   prompt set (chat, code, tool calls, long context), split by request into train/held-out. This happens
   in phase 1 alongside the reference dumps, so section 6 does not wait for phase 3.
3. Dynamic replacement: SLRU per the LFM2 result, with pass-1 picks of a looped layer promoted as hints for
   that layer's passes 2-3 (a cheap partial Belady). Layer 17 keeps its own small hot set.
4. Measure, do not assume: hit rate, CPU-miss time and tok/s with each policy on held-out traces, on both
   cards, tagged [measured].

### Phase 3: serving and scrapes
- `lb-server` feature `inkling2`: `is_inkling2`/`load`, `Decoder` impl with checkpoint/rewind, SSE.
- Scrapes: same NautiBurn file format as lfm2/qwen35, `layer` = cache slot 0-47 (llama.cpp's numbering),
  plus `phys_layer` and `pass` per activation row, and `model_id = inkling-2-mini`. The scrape loader for
  placement understands both.

## 7. Decided vs left to the builder

Decided here: approach A; branch and base; Mainline_Support layout only; llama.cpp b12715+ on the T440 as the
reference; crate name `lb-inkling2`; cache key = physical (layer, expert); slot numbering = llama.cpp's;
M2200 on wgpu by default; non-goals above.

Left to the builder: internal module split of `lb-inkling2`; exact kernel tiling; how to split the SIB
cherry-picks; prompt set for parity (reuse `scripts/qwen` style prompts plus a code and a tool-call prompt);
how the expert-cache layer is generalised as long as lfm2's checks still pass; whether the M2200 also gets a
CUDA run if NVRTC is installed later.

## 8. Risks

- The attention variant has no existing kernel anywhere in the repo; it is the largest single piece.
- The 59-token replay is a thin base for the per-token reuse numbers; more raw scrapes would firm them up.
- Waking c2 through `fleet-power` affects the fleet; runs on c2 should be announced.
- llama.cpp's CPU NVFP4 path quantises activations to Q8_0, so exact-f32 CPU misses will differ slightly
  from llama.cpp by design; parity runs use the emulated path.
