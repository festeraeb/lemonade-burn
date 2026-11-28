# Inkling-2-Mini phase 0+1 (NVFP4 + CPU reference decoder) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A CPU reference decoder for Inkling-2-Mini (`crates/lb-inkling2`) plus NVFP4 support in `lb-gguf`, passing the two-tier parity gate against mainline llama.cpp.

**Architecture:** Merge the mimo-deepseek branch (MXFP4, `GgufSet`, `act.rs`, `ggml_ref_check`), add NVFP4 to `lb-gguf`, then build `lb-inkling2` in the SIB mimo2 shape (batched `forward(tokens, cache, taps)`, ggml activation rounding emulated, taps named like llama.cpp's callback tensors with the cache slot as layer). References (per-slot dumps, teacher-forced logits, tokenizer and chat fixtures, fresh routing scrapes) come from llama.cpp built from `/data/builds/llama-nautiburn-mainline` on the T440. Phases 2-3 of the spec get their own plans after this gate.

**Tech Stack:** Rust 1.98 workspace (lemonade-burn), `lb-gguf`, rayon, anyhow, clap, `tokenizers` 0.23; C/C++ against llama.cpp `0ce7f213b` for references; Python 3 + jinja2 on the T440 for chat fixtures.

**Spec:** `docs/superpowers/specs/2026-11-28-inkling2-engine-design.md`

## Global Constraints

- Branch `fable/engine-inkling2-2026-11-28`; commit style `<crate>: <what>`; commits end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Model file: Mainline_Support `Inkling-2-Mini-UD-Q4_K_XL.gguf` (renamed from `.gguf_file`). Laptop copy `C:\AI\models\Inkling-2-Mini\Inkling-2-Mini-UD-Q4_K_XL.gguf`; T440 copy `/mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf`.
- Reference llama.cpp: tree `/data/builds/llama-nautiburn-mainline` (commit 65d36db0e = upstream 0ce7f213b + scrape v7), CPU only (`-ngl 0`), `-fa off`.
- Fleet rule: before any job on a fleet node (T440 CPU/GPU runs longer than a few minutes, c2, c4) post a claim on Buzz `#ops` (`POST http://127.0.0.1:5560/board/message` on the T440, `{"sender":"claude-laptop-inkling","channel":"ops","kind":"claim","body":...}` with node, job, duration), wait 10 minutes for objections, post again when done.
- Numerics knobs: `LB_INK_ACT_EMU` (default 1: round matmul inputs to the weight's ggml `vec_dot_type` via `lb_gguf::act::act_round`), `LB_INK_KV_F16` (default 1: K/V rounded to f16 as ggml stores them).
- Parity gate (spec §5): isolated op rel L2 <= 1e-3 at every slot with emulation on; router picks the same 8 experts whenever llama.cpp's 8th-vs-9th biased-score margin > 1e-3; teacher-forced top-1 agreement >= llama.cpp's own batch-vs-token-by-token agreement on the same prompts; greedy 64 tokens on 3 prompts match or first divergence is a near-tie (ref margin < 1e-2). Full-chain rel L2, expert-set agreement, KL are reported, not gated.
- Results go in `docs/MODEL_INKLING2.md` and a `docs/WORK_LOG.md` section `## 2026-11-DD: Inkling-2-Mini CPU reference (fable/engine-inkling2-2026-11-28)`, every number tagged [measured]/[estimate]/[read].
- Do not change behaviour of existing crates (qwen35, lfm2, model, mimo2, deepseek4); their unit tests must stay green.

## Review Focus

- CPU without AVX2 (c2 is Ivy Bridge: AVX, no AVX2/FMA): NVFP4 dots must take the scalar path and give the same result — Task 3 test `nvfp4_dot_all_levels_match_scalar`.
- Prompts longer than the 1024-token SWA window: SWA slots must drop keys at distance >= 1024 while global slots keep them — Task 7 test `swa_masks_beyond_window` (synthetic config with `n_swa = 4`).
- Incremental decode: prompt in one call then single tokens must equal one batched call (per-slot KV and conv state carried) — Task 8 test `chunked_forward_matches_batched` (real file, skips if absent).
- Router selection vs weights: `exp_probs_b` changes which experts are picked but never their weights — Task 8 test `route_bias_selects_but_does_not_weight`.
- Bad input: empty token list or ids >= 200058 must return an error, not panic or index padding rows — Task 8 test `forward_rejects_bad_tokens`.

---

### Task 1: Merge the mimo-deepseek branch

**Files:**
- Modify (by merge): `Cargo.toml`, `crates/lb-gguf/**`, adds `crates/lb-mimo2/**`, `crates/lb-deepseek4/**`, `docs/**`

**Interfaces:**
- Produces: `lb_gguf::GgufSet` (`open(&Path)`, `tensor(name)`, `tensor_bytes(name)`, `tensor_f32(name) -> Option<Vec<f32>>`, `meta_u64/f64/str/u64_array`), `lb_gguf::act::act_round(ty: GgmlType, x: &mut [f32], cols: usize)`, `GgmlType::MXFP4`, example `ggml_ref_check`.

- [ ] **Step 1: Merge**

Run: `git merge --no-ff origin/fable/engine-mimo-deepseek-2026-11-21 -m "Merge fable/engine-mimo-deepseek-2026-11-21 (MXFP4, GgufSet, act rounding) into the Inkling branch"`
Expected: merge completes; resolve any conflict in `docs/WORK_LOG.md` by keeping both sections in date order, and in `Cargo.toml` by keeping the union of `members`/`default-members`.

- [ ] **Step 2: Build and test the CPU workspace**

Run: `cargo test --release -p lb-gguf -p lb-mimo2 -p lb-deepseek4 -p lb-model`
Expected: all pass (real-file tests print "skipped" when their files are absent).

- [ ] **Step 3: Commit the merge (if Step 1 needed conflict fixes, amend nothing: commit the resolution as the merge commit).**

### Task 2: NVFP4 block type and dequant

**Files:**
- Modify: `crates/lb-gguf/src/types.rs`
- Test: `crates/lb-gguf/src/types.rs` (`#[cfg(test)] mod tests`, next to the MXFP4 tests)

**Interfaces:**
- Produces: `GgmlType::NVFP4` (id 40, `block() == Some((64, 36))`, `name() == "NVFP4"`), `pub const NVFP4_LEVELS: [i8; 16] = [0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12]`, `pub fn ue4m3_half(x: u8) -> f32` (ggml's `ue4m3_to_fp32`, which includes the 0.5 factor), `pub fn dequant_nvfp4_block(b: &[u8], out: &mut [f32])` (writes 64 values), and the `dequant_row` arm.

- [ ] **Step 1: Write the failing tests**

```rust
#[test]
fn ue4m3_half_values() {
    assert_eq!(ue4m3_half(0x00), 0.0);
    assert_eq!(ue4m3_half(0x7F), 0.0);            // NaN code decodes to 0 in ggml
    assert_eq!(ue4m3_half(0x38), 0.5);            // e=7, m=0 -> 1.0, times 0.5
    assert_eq!(ue4m3_half(0xB8), 0.5);            // sign bit ignored
    assert_eq!(ue4m3_half(0x01), 2f32.powi(-9) * 0.5); // subnormal m * 2^-9
    assert_eq!(ue4m3_half(0x3C), 1.5 * 0.5);      // e=7, m=4
}

#[test]
fn nvfp4_block_layout() {
    // block: d[4] then qs[32]; sub-block s, byte j: low nibble -> elem 16s+j, high -> 16s+j+8
    let mut b = [0u8; 36];
    b[0..4].copy_from_slice(&[0x38, 0x40, 0x38, 0x38]); // scales 0.5, 1.0, 0.5, 0.5
    b[4 + 0] = 0x91;      // s=0 j=0: low=1 (level 1), high=9 (level -1)
    b[4 + 8 + 7] = 0x7F;  // s=1 j=7: low=0xF (-12), high=7 (12)
    let mut out = [0f32; 64];
    dequant_nvfp4_block(&b, &mut out);
    assert_eq!(out[0], 1.0 * 0.5);
    assert_eq!(out[8], -1.0 * 0.5);
    assert_eq!(out[16 + 7], -12.0 * 1.0);
    assert_eq!(out[16 + 15], 12.0 * 1.0);
    assert_eq!(out.iter().filter(|v| **v != 0.0).count(), 4);
    assert_eq!(GgmlType::from_id(40), GgmlType::NVFP4);
    assert_eq!(GgmlType::NVFP4.block(), Some((64, 36)));
}
```

- [ ] **Step 2: Run to verify failure**

Run: `cargo test -p lb-gguf ue4m3_half_values nvfp4_block_layout`
Expected: FAIL (unresolved `ue4m3_half`, `dequant_nvfp4_block`, `GgmlType::NVFP4`).

- [ ] **Step 3: Implement** the variant, `from_id` arm (40), `name`, `block`, `ue4m3_half`, `NVFP4_LEVELS`, `dequant_nvfp4_block`, `dequant_row` arm in `types.rs`. `ue4m3_half`: `if x & 0x7F == 0 || x & 0x7F == 0x7F { 0 } else { e = (x>>3)&15; m = x&7; (if e>0 {(1+m/8)*2^(e-7)} else {m*2^-9}) * 0.5 }`.

- [ ] **Step 4: Run to verify pass**

Run: `cargo test -p lb-gguf`
Expected: PASS, including the existing MXFP4 tests.

- [ ] **Step 5: Commit** `lb-gguf: NVFP4 (type 40) block type and dequant`

### Task 3: NVFP4 dots, activation rounding, and the libggml bit gate

**Files:**
- Modify: `crates/lb-gguf/src/kernels.rs` (`dot_nvfp4`, `QuantMat::dot` arm), `crates/lb-gguf/src/kernels_f32x.rs` (`dot_nvfp4_at`), `crates/lb-gguf/src/act.rs` (NVFP4 -> Q8_0 rounding)
- Test: `crates/lb-gguf/tests/kernels_f32x_nvfp4.rs`

**Interfaces:**
- Consumes: Task 2 (`dequant_nvfp4_block`, `NVFP4_LEVELS`, `ue4m3_half`).
- Produces: `pub fn dot_nvfp4(row: &[u8], x: &[f32]) -> f32` (scalar, exact f32), `pub fn dot_nvfp4_at(level: SimdLevel, row: &[u8], x: &[f32]) -> f32` (AVX2+FMA path, scalar fallback for any other level), `QuantMat::dot` uses `dot_nvfp4_at(simd_level(), ..)` for NVFP4; `act_round(GgmlType::NVFP4, ..)` == Q8_0 round trip.

- [ ] **Step 1: Write the failing tests**

```rust
// tests/kernels_f32x_nvfp4.rs
#[test] fn nvfp4_dot_matches_dequantized_f32() {
    // random 4-block row (seeded), x random; |dot_nvfp4 - sum(dequant*x)| <= 1e-5 * sum(|dequant*x|)
}
#[test] fn nvfp4_dot_all_levels_match_scalar() {
    // for level in [SimdLevel::Scalar, SimdLevel::Avx2 (if detected), SimdLevel::Avx512 (if detected)]:
    //   dot_nvfp4_at(level, row, x) within 1e-5 relative of dot_nvfp4(row, x); rows of 1, 3 and 36 blocks
}
#[test] fn act_round_nvfp4_is_q8_0() {
    // let mut a = x.clone(); act_round(GgmlType::NVFP4, &mut a, 64); let mut b = x.clone(); q8_0_roundtrip(&mut b); assert_eq!(a, b);
}
```

- [ ] **Step 2: Run to verify failure**

Run: `cargo test -p lb-gguf --test kernels_f32x_nvfp4`
Expected: FAIL (unresolved `dot_nvfp4`, `dot_nvfp4_at`).

- [ ] **Step 3: Implement** `dot_nvfp4` (per 16-value sub-block: integer levels dotted with x, times `ue4m3_half(d)`), `dot_nvfp4_at` with `#[target_feature(enable = "avx2,fma")]` following `kernels_f32x.rs`'s Q4_0 dispatch style, the `QuantMat::dot` arm, and the `act.rs` mapping.

- [ ] **Step 4: Run to verify pass**

Run: `cargo test --release -p lb-gguf`
Expected: PASS.

- [ ] **Step 5: Bit gate against libggml on the T440** (Buzz claim not needed: < 5 min, one core). Copy the branch to the T440 with `git bundle create /tmp/ink.bundle fable/engine-inkling2-2026-11-28` + `scp`, check out in `/data/builds/lb-inkling2-wt` (`git clone /tmp/ink.bundle`), then:

Run: `cargo run --release -p lb-gguf --example ggml_ref_check -- /mnt/raid0/engines/llama.cpp/20261124-mainline-scrape-65d36db0e-cuda12.8-sm60_61_75-avx/bin/libggml-base.so /mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf 64 12`
Expected: one JSON line per type (NVFP4, Q8_0, BF16, F32) with 0 mismatches, exit 0. Save the output to `docs/models-facts/parity-inkling2-q4kxl.jsonl`. (This needs the T440 model copy from Task 4 Step 1; run Task 4 Step 1 first if it is missing.)

- [ ] **Step 6: Re-check the merged families' dequant** with the same tool on the MiMo and DeepSeek files the SIB used (`/mnt/raid0/models/mimo-v26-flash/MiMo-V2.6-Flash-RL-Q2_K-00001-of-00002.gguf` and the deepseek41 file named in SIB `docs/WORK_LOG.md`); expected 0 mismatches. This is the spec's "re-run their checks" for lb-gguf changes.

- [ ] **Step 7: Commit** `lb-gguf: NVFP4 row dot (scalar + AVX2), act rounding to Q8_0, libggml bit gate on Inkling Q4_K_XL`

### Task 4: Reference tooling on the T440

**Files:**
- Create: `scripts/inkling2/evalcb.cpp`, `scripts/inkling2/build_ref.sh`, `scripts/inkling2/run_ref.sh`, `scripts/inkling2/prompts.txt`, `scripts/inkling2/tap_names.txt`, `scripts/inkling2/chat_fixtures.py`
- Reuse: `scripts/qwen/ref_logits.c`

**Interfaces:**
- Produces (on the T440, copied to the laptop under `C:\AI\models\Inkling-2-Mini\ref\`): `ref/<prompt-id>/dump/<name>-<slot>.bin` (raw f32, llama.cpp callback names, slot = llama.cpp cache slot 0-47), `ref/ids.txt` (one prompt per line, space-separated ids, no BOS), `ref/logits.f32` and `ref/logits1.f32` (`[n_tokens][200058]` LE f32, batch and token-by-token), `ref/greedy.jsonl` (64 greedy ids per prompt), `tap_names.txt` (the callback names Inkling's graph emits, one per line), `crates/lb-inkling2/tests/fixtures/tok.jsonl` (`{"text","ids"}`) and `chat_*.txt` (jinja2 renders).

- [ ] **Step 1: Put the model on the T440.** Buzz claim (`#ops`: "t440 disk + network: download Inkling Mainline_Support UD-Q4_K_XL 17.6 GB to /mnt/raid0/models, ~30 min"). Then `hf download unsloth/Inkling-2-Mini-GGUF --include "Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf_file" --local-dir /mnt/raid0/models/inkling-2-mini` and rename to `.gguf`. Verify: `scripts/inkling2/gguf_types.ps1`-equivalent census (or `gguf_facts` example) shows 744 tensors, 20 NVFP4 expert pairs.

- [ ] **Step 2: Write `evalcb.cpp`** from `/mnt/fast/deepseek41-port/evalcb.cpp`: same `REF_DUMP_DIR` writer, but the keep-list is read from `REF_DUMP_KEEP` (comma list) and `REF_DUMP_ALL=1` keeps every named tensor. `build_ref.sh` builds `eval-callback` and `ref_logits` against `/data/builds/llama-nautiburn-mainline` (CPU, `-DGGML_CUDA=OFF`, shared libs from that tree).

Run: `bash scripts/inkling2/build_ref.sh /data/builds/inkling2-ref`
Expected: `/data/builds/inkling2-ref/eval-callback` and `ref_logits` exist; `ref_logits tok <model> "Hello"` prints ids.

- [ ] **Step 3: Discover tap names.** Run `REF_DUMP_ALL=1 REF_DUMP_DIR=/tmp/ink-names eval-callback -m <model> -p "Hi" -ngl 0 -c 64 -fa off` and write the distinct `<name>` parts (without `-<slot>`) to `scripts/inkling2/tap_names.txt`. Expected: names include `ffn_moe_topk`, `ffn_moe_weights`, `ffn_moe_logits`, `l_out`, `result_output`, with slot suffixes up to 47.

- [ ] **Step 4: Prompts.** `prompts.txt`: 5 lines (prose; Rust code request; tool-call JSON request; arithmetic reasoning; one ~1200-token passage so SWA slots exceed the 1024 window). Rendered through the chat template (Step 6 script) before tokenising.

- [ ] **Step 5: Run references.** Buzz claim (`#ops`: "t440 CPU, 16 threads nice 10: llama.cpp reference dumps for Inkling, ~2 h"). `run_ref.sh <outdir>` runs, per prompt, eval-callback with `REF_DUMP_KEEP=$(paste -sd, tap_names.txt)`, then `ref_logits logits`, `ref_logits logits1`, `ref_logits greedy 64`. Expected: files listed under Produces; `logits.f32` size = 4 * 200058 * total tokens. Post "done" on Buzz.

- [ ] **Step 6: Tokenizer and chat fixtures.** `chat_fixtures.py` renders HF `chat_template.jinja` (download from `thinkingmachines/Inkling-2-Mini`) with jinja2 for 4 conversations (system+user; user only with `reasoning_effort` default; assistant turn with thinking; tool declare + tool call) into `chat_1..4.txt`; `ref_logits tok` on 12 strings (ASCII, digits "1234567", CJK, emoji, contractions "I'm they'll", newlines, every special token string) into `tok.jsonl`.

- [ ] **Step 7: Copy references to the laptop** (`scp -r` to `C:\AI\models\Inkling-2-Mini\ref\`), commit scripts and fixtures: `scripts/inkling2: llama.cpp reference tooling for Inkling (eval-callback dumps, logits, tokenizer and chat fixtures)`.

### Task 5: `lb-inkling2` crate, config and slot mapping

**Files:**
- Create: `crates/lb-inkling2/Cargo.toml`, `crates/lb-inkling2/src/lib.rs`, `crates/lb-inkling2/src/config.rs`, `crates/lb-inkling2/tests/slots.rs`
- Modify: root `Cargo.toml` (`members` and `default-members`), `crates/lb-addmodel/src/probe.rs` (record `inkling2_loop.*` keys)

**Interfaces:**
- Consumes: `lb_gguf::GgufSet`.
- Produces:
  ```rust
  pub struct Config { pub n_embd: usize, pub n_layer: usize, pub n_head: usize, pub n_head_kv: usize, pub head_dim: usize,
      pub n_expert: usize, pub n_expert_used: usize, pub n_ff_exp: usize, pub loop_start: usize, pub loop_end: usize,
      pub loop_count: usize, pub loop_rank: usize, pub swa: Vec<bool>, pub n_swa: usize, pub rel_len: usize,
      pub rel_extent: usize, pub qk_clip: f32, pub rel_clip: f32, pub log_scale_floor: f32, pub log_scale_alpha: f32,
      pub situ_beta: f32, pub situ_linear_beta: f32, pub expert_weights_scale: f32, pub attn_res_block: usize,
      pub softcap: f32, pub eps: f32, pub n_vocab: usize, pub n_vocab_unpadded: usize, pub conv_len: usize }
  impl Config {
      pub fn from_gguf(g: &GgufSet) -> anyhow::Result<Self>;   // bails unless general.architecture == "inkling2_loop"
      pub fn n_slots(&self) -> usize;                           // 24 + (loop_count-1)*12 = 48
      pub fn phys(&self, slot: usize) -> usize;                 // slot<24 ? slot : 6 + (slot-24)%12
      pub fn pass_of(&self, slot: usize) -> usize;              // 0 for slot<24, else 1 + (slot-24)/12
      pub fn slot_of(&self, pass: usize, ip: usize) -> usize;   // pass 0: ip; else 24 + (pass-1)*12 + (ip-6)
      pub fn is_swa_slot(&self, slot: usize) -> bool;           // swa[phys(slot)]
      pub fn exec_order(&self) -> Vec<usize>;                   // 0..6, 6..18, 24..36, 36..48, 18..24
  }
  ```

- [ ] **Step 1: Write the failing tests** (`tests/slots.rs`, using a `Config` built by a test helper with the GGUF values: E 2304, 24 layers, loop 6..18 x3, global layers 5,11,17,23)

```rust
assert_eq!(c.n_slots(), 48);
assert_eq!(c.slot_of(1, 6), 24); assert_eq!(c.slot_of(2, 17), 47); assert_eq!(c.slot_of(0, 20), 20);
assert_eq!(c.phys(29), 11); assert_eq!(c.pass_of(29), 1); assert_eq!(c.phys(47), 17); assert_eq!(c.pass_of(47), 2);
assert_eq!((0..48).filter(|&s| !c.is_swa_slot(s)).collect::<Vec<_>>(), vec![5,11,17,23,29,35,41,47]);
let o = c.exec_order(); assert_eq!(o.len(), 48); assert_eq!(&o[..7], &[0,1,2,3,4,5,6]); assert_eq!(o[18], 24); assert_eq!(o[42], 18);
// real file (skip if LB_INK_GGUF unset): from_gguf gives n_embd 2304, n_vocab_unpadded 200058, qk_clip 22.62742, softcap 30
```

- [ ] **Step 2: Run to verify failure** — `cargo test -p lb-inkling2 --test slots` → FAIL (crate missing).
- [ ] **Step 3: Implement** the crate skeleton, `Config` (keys as printed in the spec §3 header dump: `inkling2_loop.embedding_length`, `.loop.start`, `.attention.sliding_window_pattern`, ...), and the `lb-addmodel` probe entries.
- [ ] **Step 4: Run to verify pass** — `cargo test -p lb-inkling2 --test slots` (and with `LB_INK_GGUF` set) → PASS; `cargo run -p lb-addmodel -- probe --gguf <model>` shows no MISSING `inkling2_loop.*` fields.
- [ ] **Step 5: Commit** `lb-inkling2: crate, Config from GGUF, 48-slot loop mapping`

### Task 6: Primitive ops

**Files:**
- Create: `crates/lb-inkling2/src/math.rs`, `crates/lb-inkling2/tests/math.rs`

**Interfaces:**
- Produces (all per token row; callers loop over tokens):
  ```rust
  pub fn rms_row(x: &mut [f32], eps: f32);
  pub fn norm_row(x: &mut [f32], w: &[f32], eps: f32);
  pub fn clip_heads(x: &mut [f32], dim: usize, scale: Option<&[f32]>, t: f32); // x = heads*dim; scale = [dim x heads] col-major as GGUF
  pub fn mix(states: &[&[f32]], query: &[f32], n_q: usize, e: usize, eps: f32) -> Vec<f32>; // n_q*e, uses sqrt(e)
  pub fn convolve_step(x: &[f32], w: &[f32], dyn_taps: Option<&[f32]>, hd: usize, state: &mut [f32]) -> Vec<f32>; // one token; state = 3*ch, oldest first
  pub fn control(cur: &[f32], msg: &[f32], down: &[f32], gain: &[f32], forget: &[f32], rank: usize, eps: f32) -> Vec<f32>;
  pub fn situ(g: f32, u: f32, beta: f32, lin_beta: f32) -> f32;
  pub fn softcap(x: &mut [f32], cap: f32);
  pub fn tau(pos: usize, floor: f32, alpha: f32) -> f32;
  pub fn rel_bin(d: isize, extent: usize) -> usize;
  ```

- [ ] **Step 1: Write the failing tests** (`tests/math.rs`)

```rust
assert_eq!(tau(0, 8192.0, 0.1), 1.0);
assert!((tau(16383, 8192.0, 0.1) - (1.0 + 0.1 * 2f32.ln())).abs() < 1e-6);
assert_eq!(rel_bin(0, 1024), 0); assert_eq!(rel_bin(1023, 1024), 1023); assert_eq!(rel_bin(1024, 1024), 1024); assert_eq!(rel_bin(-1, 1024), 1024);
let mut v = [30.0f32, 40.0]; clip_heads(&mut v, 2, None, 22.627417); // norm 50 -> 22.627417
assert!((v[0] - 13.576450).abs() < 1e-4 && (v[1] - 18.101934).abs() < 1e-4);
let mut w = [3.0f32, 4.0]; clip_heads(&mut w, 2, None, 22.627417); assert_eq!(w, [3.0, 4.0]);
assert_eq!(situ(0.0, 0.0, 4.0, 25.0), 0.0);
assert!((situ(100.0, 1.0, 4.0, 25.0) - 4.0 * 25.0 * (0.04f32).tanh()).abs() < 1e-3);
// mix with one state returns rms(state) for any query
// control with all-zero down/gain/forget returns cur unchanged
// convolve_step, zero state, w = [0,0,0,1] per channel, no dyn: out = (x + x) / 5f32.sqrt()
// convolve_step with dyn: denominator is 9f32.sqrt(); dyn lag 0 multiplies the current x
let mut l = [60.0f32, -60.0, 0.0]; softcap(&mut l, 30.0); assert!((l[0] - 30.0 * 2f32.tanh()).abs() < 1e-5 && l[2] == 0.0);
```

- [ ] **Step 2: Run to verify failure** — `cargo test -p lb-inkling2 --test math` → FAIL.
- [ ] **Step 3: Implement** per spec §3 and the llama.cpp formulas (`clip` = `x * min(1, t/|x|)` after optional per-channel scale; `mix` softmax over states of `dot(rms(s), q)/sqrt(e)`; `control` = `cur - tanh(forget@g)*cur + tanh(gain@g)*msg`, `g = down @ [rms(cur); rms(msg)]`; `situ` = `beta*tanh(g/beta) * sigmoid(g) * lin_beta*tanh(u/lin_beta)`). Conv tap orientation: `w[3]` multiplies the current token (to be confirmed by Task 9's isolated parity; if it fails, flip and note it).
- [ ] **Step 4: Run to verify pass** — PASS.
- [ ] **Step 5: Commit** `lb-inkling2: primitive ops (rms, clip, depth mix, short conv, loop control, SITU, softcap, tau, rel bins)`

### Task 7: Weights and the attention block

**Files:**
- Create: `crates/lb-inkling2/src/weights.rs`, `crates/lb-inkling2/src/attn.rs`, `crates/lb-inkling2/tests/attn.rs`

**Interfaces:**
- Consumes: Tasks 5-6; `lb_gguf::{GgufSet, QuantMat, act::act_round}`.
- Produces:
  ```rust
  pub struct Model<'a> { pub cfg: Config, /* per-physical-layer weights, loop ctrl for ip 6..18, globals */ }
  impl<'a> Model<'a> { pub fn load(g: &'a GgufSet) -> anyhow::Result<Self>; }
  pub fn mm(w: QuantMat<'_>, x: &[f32], m: usize) -> Vec<f32>;   // act rounding per LB_INK_ACT_EMU, rayon over rows
  pub struct SlotKv { pub k: Vec<f32>, pub v: Vec<f32>, pub pos: Vec<usize> } // [n][n_head_kv*head_dim]
  pub struct AttnInputs<'x> { pub q: &'x [f32], pub k: &'x [f32], pub v: &'x [f32] } // m rows each, already normed
  impl Model<'_> {
      pub fn attention(&self, slot: usize, inp: AttnInputs<'_>, m: usize, p0: usize, kv: &mut SlotKv, conv: &mut [f32], taps: Option<&mut Taps>) -> Vec<f32>; // returns post-conv attention output, m*E
  }
  pub fn attend(q: &[f32], kv: &SlotKv, bias: &dyn Fn(usize /*head*/, usize /*key idx*/) -> f32, sink: &[f32], n_head: usize, n_head_kv: usize, hd: usize, window: Option<usize>, q_pos: usize) -> Vec<f32>; // one query token, softmax with sink
  ```
  BF16 tensors (`attn_sink_proj`, `attn_*_conv_proj`) are dequantised to `Vec<f32>` at load; F32 tensors via `tensor_f32`; Q8_0/NVFP4 stay `QuantMat` views; `ffn_*_exps.scale` loaded as `Vec<f32>` of 128.

- [ ] **Step 1: Write the failing tests** (`tests/attn.rs`, synthetic tensors)

```rust
#[test] fn sink_one_key() { // one key, score a, sink s: weight = e^a/(e^s+e^a); output = weight * v
}
#[test] fn swa_masks_beyond_window() { // window Some(4): query at pos 10 attends keys with pos 7..=10 only; window None attends all 11
}
#[test] fn rel_bias_uses_bin_and_zero_row() { // bias(d) taken from table row rel_bin(d); d >= extent gives only -sink
}
#[test] fn gqa_maps_three_q_heads_per_kv_head() { // q heads 0,1,2 read kv head 0; head 3 reads kv head 1
}
```

- [ ] **Step 2: Run to verify failure** — `cargo test -p lb-inkling2 --test attn` → FAIL.
- [ ] **Step 3: Implement** `Model::load` (tensor names as in the spec §3 / GGUF census; `attn_norm` only on SWA layers, `attn_{q,k,v}_inp_norm` and `attn_{k,v}_conv_proj` only on global layers, `attn_res_query` absent at layer 0 and `[E,3]` on globals) and `attention` exactly as the spec's §2 pseudo-code: Q/K/V/R projections, K and V `convolve_step` with channel offsets 0 and 1024 in the slot's conv state (dyn taps only on global layers), clips (22.627417 on Q with `attn_q_clip`, on K without scale; 8.0 on R with `attn_rel_clip`), RMS on V, `tau` on Q and R for global slots, bias table `pad_zero_row(attn_rel_bias)^T @ R - sink`, `kq_scale = 1/sqrt(128)` not applied to the bias, sigmoid gate, `attn_output`, post-conv at offset 2048. K/V appended to `SlotKv` f16-rounded when `LB_INK_KV_F16`.
- [ ] **Step 4: Run to verify pass** — PASS.
- [ ] **Step 5: Commit** `lb-inkling2: weights and attention (relative bias, sinks, SWA, convs, clips)`

### Task 8: MoE, layers, loop, output and the forward pass

**Files:**
- Create: `crates/lb-inkling2/src/moe.rs`, `crates/lb-inkling2/src/model.rs`, `crates/lb-inkling2/tests/moe.rs`, `crates/lb-inkling2/tests/real_file.rs`

**Interfaces:**
- Consumes: Tasks 5-7, `scripts/inkling2/tap_names.txt` (Task 4).
- Produces:
  ```rust
  pub type Taps = std::collections::HashMap<String, Vec<f32>>;          // key "<llama.cpp name>-<slot>"
  pub struct Cache { pub kv: Vec<SlotKv>, pub conv: Vec<Vec<f32>>, pub len: usize } // 48 slots; conv = 6656*3 per slot
  impl Cache { pub fn new(cfg: &Config) -> Self; }
  pub fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> (Vec<usize>, Vec<f32>); // sigmoid, select by p+bias (ties: lower id), weights p/sum(p)*scale
  impl Model<'_> {
      pub fn moe(&self, ip: usize, x: &[f32], m: usize, taps: Option<&mut Taps>, slot: usize) -> (Vec<f32>, Vec<Vec<usize>>); // output m*E, experts per token
      pub fn forward(&self, tokens: &[u32], cache: &mut Cache, taps: Option<&mut Taps>) -> anyhow::Result<Vec<f32>>;     // last token logits, 200058
      pub fn forward_all(&self, tokens: &[u32], cache: &mut Cache, taps: Option<&mut Taps>) -> anyhow::Result<Vec<f32>>; // every token, T*200058
  }
  ```

- [ ] **Step 1: Write the failing tests**

```rust
// tests/moe.rs
#[test] fn route_bias_selects_but_does_not_weight() {
    // logits with sigmoid p; bias pushes expert 5 into top-2 over expert 1; chosen = {0,5}; weights = [p0,p5]/(p0+p5)*8; sum == 8
}
#[test] fn route_tie_prefers_lower_id() { /* equal p+bias for ids 3 and 7 at the cut: 3 chosen */ }
#[test] fn gate_up_first_half_is_gate() { /* synthetic 1-expert fused matrix: h = situ(g,u) with g from rows 0..ff */ }

// tests/real_file.rs (skip unless LB_INK_GGUF is set)
#[test] fn forward_rejects_bad_tokens() { /* forward(&[]) is Err; forward(&[200058]) is Err; cache.len unchanged */ }
#[test] fn logits_are_finite_and_capped() { /* forward("Hello" ids): len 200058, all finite, max |x| <= 30 */ }
#[test] fn chunked_forward_matches_batched() {
    // ids = first 24 tokens of prompt 1; A = forward_all(ids) on fresh cache;
    // B = forward_all(ids[..16]) then forward(&[t]) for each remaining token on one cache;
    // last-row logits of A and B: max abs diff <= 1e-3, same argmax
}
```

- [ ] **Step 2: Run to verify failure** — `cargo test -p lb-inkling2 --test moe` and `--test real_file` (with `LB_INK_GGUF`) → FAIL.
- [ ] **Step 3: Implement** `route`, `moe` (router in F32, `ffn_gate_up_exps[e]` rows `[0..1152)` gate, `[1152..2304)` up; per-expert `.scale` multiplies each projection's output; SITU; `ffn_down_exps`; weighted sum in slot order; post-conv at offset 4352), the layer (spec §2-3: block-start rule `ip % 6 == 0` pushes `inpSA` and skips the residual; `mix` inputs; loop `control` on passes 2-3 with `msg = mix(bank, bank_out, loop_msg_query)` columns Q,K,V,FFN), the loop (every pass restarts from the prelude output and prelude blocks; bank = blocks after the prelude's plus one), output (mix, `output_norm`, Q8_0 head, softcap 30, cut to 200058), and taps under the names in `tap_names.txt`.
- [ ] **Step 4: Run to verify pass** — all PASS. Laptop note: `LB_INK_GGUF=C:\AI\models\Inkling-2-Mini\Inkling-2-Mini-UD-Q4_K_XL.gguf`, `LB_THREADS=8`.
- [ ] **Step 5: Commit** `lb-inkling2: MoE (sigmoid router, SITU, per-expert scales), loop passes, output head, forward`

### Task 9: `inkling2-check` and the parity gate

**Files:**
- Create: `crates/lb-inkling2/src/bin/inkling2-check.rs`, `docs/MODEL_INKLING2.md`
- Modify: `docs/WORK_LOG.md`

**Interfaces:**
- Consumes: Task 4 references, Task 8 `Model`, `Cache`, `Taps`.
- Produces: CLI `inkling2-check --model P --ids FILE --line N [--ref-dir DIR] [--isolate all|s1,s2] [--ref-logits F --ref-logits1 F] [--gen 64 --expect FILE] --out OUT.jsonl`, writing JSON lines: `{"kind":"slot","slot","name","rel_l2","max_rel"}`, `{"kind":"iso","slot","op","rel_l2"}`, `{"kind":"experts","slot","agree_frac","agree_frac_margin"}` (agreement restricted to tokens with ref 8th-9th margin > 1e-3), `{"kind":"pos","pos","top1_ours","top1_ref","agree","kl","ref_margin"}`, `{"kind":"gen","i","ours","ref"}`, and a final `{"kind":"gate", ...booleans per gate item}`.

- [ ] **Step 1: Write the failing test**: `cargo test -p lb-inkling2 --bin inkling2-check` unit tests for the metric helpers: `rel_l2(&[1.,0.], &[1.,0.]) == 0`, `rel_l2(&[1.1,0.], &[1.,0.]) ≈ 0.1`, `kl(p, p) == 0`, `margin_8_9` on a hand vector.
- [ ] **Step 2: Run to verify failure** → FAIL.
- [ ] **Step 3: Implement** the binary. `--isolate` feeds each op the reference input dump of the same slot (attention block, depth mix, loop control, router+top-8, experts, output head) and compares its output dump; the per-op input/output tap pairs come from `tap_names.txt`.
- [ ] **Step 4: Run to verify pass** → PASS.
- [ ] **Step 5: Run the gate on the laptop** for all 5 prompts: `cargo run --release -p lb-inkling2 --bin inkling2-check -- --model <laptop model> --ids C:\AI\models\Inkling-2-Mini\ref\ids.txt --line N --ref-dir ...\ref\pN\dump --isolate all --ref-logits ...\ref\logits.f32 --ref-logits1 ...\ref\logits1.f32 --gen 64 --expect ...\ref\greedy.jsonl --out docs\models-facts\inkling2-parity-pN.jsonl`. Expected: every `gate` boolean true. If an isolated op fails, fix that op (first suspect: conv tap orientation, then `mix` normalisation, then rel-bias row/column order) and re-run before going on.
- [ ] **Step 6: Write `docs/MODEL_INKLING2.md`** (architecture as implemented, numerics knobs, gate table with every number tagged, known gaps) and the WORK_LOG section.
- [ ] **Step 7: Commit** `lb-inkling2: inkling2-check (isolated + end-to-end parity) and gate results`

### Task 10: Tokenizer and chat template

**Files:**
- Create: `crates/lb-inkling2/src/tokenizer.rs`, `crates/lb-inkling2/src/chat.rs`, `crates/lb-inkling2/tests/text.rs`
- Not in this plan: `ChatStyle::Inkling2` in `lb-model`/`lb-server` (phase 3 wires `chat::render` into the server).

**Interfaces:**
- Consumes: Task 4 fixtures (`tok.jsonl`, `chat_1..4.txt`).
- Produces: `pub const INKLING2_PRE: &str` (the o200k regex from the spec, verified against `tok.jsonl`), `pub fn from_gguf(g: &GgufSet) -> anyhow::Result<tokenizers::Tokenizer>` (byte-level BPE, `ignore_merges`, vocab cut to 200058, token types 3 special / 4 user-defined), `pub struct Msg { pub role: Role, pub content: String, pub thinking: Option<String>, pub tool_calls: Vec<ToolCall>, pub name: Option<String> }`, `pub fn render(msgs: &[Msg], tools: Option<&serde_json::Value>, effort: Effort, add_generation_prompt: bool) -> String`, `pub enum Effort { None, Minimal, Low, Medium, High, XHigh, Max }` (0, 0.1, 0.2, 0.7, 0.9 default, 0.99, 0.99).

- [ ] **Step 1: Write the failing tests**: for each `tok.jsonl` line `encode(text) == ids` and `decode(ids) == text`; for each chat fixture `render(...) == chat_N.txt` byte for byte; `EOS == 200006`, no BOS added.
- [ ] **Step 2: Run to verify failure** → FAIL.
- [ ] **Step 3: Implement.** Generation prompt: append `<|message_model|>` when `add_generation_prompt` (the template has no explicit branch; confirm against llama.cpp's `--jinja` render of a user-only conversation captured in Task 4 Step 6 and record the answer in `MODEL_INKLING2.md`).
- [ ] **Step 4: Run to verify pass** → PASS.
- [ ] **Step 5: Commit** `lb-inkling2: tokenizer (o200k pre-tokenizer) and hand-ported chat template`

### Task 11: Fresh routing scrapes for phase 2

**Files:**
- Create: `scripts/inkling2/scrape_prompts.jsonl` (200 requests: 60 chat, 60 code, 40 tool calls, 40 long-context), `scripts/inkling2/run_scrapes.sh`, `scripts/inkling2/split_scrapes.py`
- Modify: `docs/MODEL_INKLING2.md` (scrape section)

**Interfaces:**
- Produces: NautiBurn scrape files (`run-<epoch>-<n>.json` and `-decode.json`, schema 2, `layer` = cache slot) under `/mnt/raid0/nautiburn-scrapes/inkling2-q4kxl-2026-11/`, split by request into `train/` (80%) and `heldout/` (20%) with a fixed seed; a summary JSON of the section-3 statistics recomputed on `train/` (pass reuse, window reuse, static-placement coverage at 128/256/450/512 experts).

- [ ] **Step 1: Buzz claim** (`#ops`: "t440 one P100 (or CPU only if none free): llama-server from 20261124-mainline-scrape on Inkling Q4_K_XL with NAUTIBURN_SCRAPE_DIR, 200 requests, ~3 h"), wait for objections.
- [ ] **Step 2: Run** `run_scrapes.sh` (llama-server `-ngl 99 --cpu-moe -fa on --no-op-offload -c 16384 --jinja`, env `NAUTIBURN_SCRAPE_DIR`, `NAUTIBURN_MODEL_ID=inkling-2-mini-q4kxl`; client sends the 200 requests sequentially). Expected: 200 request pairs of files; post "done, card released" on Buzz.
- [ ] **Step 3: Split and summarise** with `split_scrapes.py` (reuses `scripts/inkling2/galaxy_*.py` logic on per-token rows). Expected: summary JSON; numbers added to `MODEL_INKLING2.md` as [measured], next to the galaxy-seed numbers.
- [ ] **Step 4: Commit** `scripts/inkling2: fresh Q4_K_XL routing scrapes (train/held-out) and their statistics`
