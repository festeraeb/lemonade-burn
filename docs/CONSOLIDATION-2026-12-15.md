# Consolidation 2026-12-15

Integration branch `integrate/2026-12-15`, started from `fable/qwen4-two-card-2026-12-15` (7ff1dc4).
Builds: `cargo build` and `cargo test --no-fail-fast` on default members, offline, `CARGO_TARGET_DIR=/data/builds/lb-integrate`.
GPU crates cannot run tests here; they were checked with `cargo check --workspace --all-targets` and `-p lb-qwen4 --features gpu|cuda`, `-p lb-server --features qwen4-gpu,inkling2`.

## Baseline (fable/qwen4-two-card-2026-12-15, before any merge)
258 passed, 1 failed. The failure is pre-existing and stays in every later run:
`lb-gguf types::kquant_tests::e8m0_half_scale` (left 2.938736e-39, right 0.0). Not touched.

## Per branch (test counts are default members: pass / fail)

| # | branch | result | tests |
|---|--------|--------|-------|
| 1 | fable/engine-inkling2-gpu-2026-12-14 | merged, 3 conflicted files | 262 / 1 |
| 2 | fable/diffusion-2026-12-12 | merged, no conflicts | 270 / 1 |
| 3 | fable/engine-qwen4-batch-2026-12-12 | already in HEAD (ancestor of #1), nothing to do | - |
| 4 | fable/engine-qwen4-handoff-2026-12-10 | already in HEAD, nothing to do | - |
| 5 | kimi-tests-2026-12-08 | merged, no conflicts (Cargo.lock auto) | 287 / 1 |
| 6 | fable/engine-kimi-linear-2026-12-08 | already in HEAD, nothing to do | - |
| 7 | fable/engine-qwen4-expert-stream-2026-12-07 | already in HEAD, nothing to do | - |
| 8 | fable/engine-capture-2026-12-05 | merged, no conflicts | 287 / 1 |
| 9 | capture-u6-mimo-deepseek | merged, no conflicts | 287 / 1 |
| 10 | capture-u5-qwen35-cpu | merged, no conflicts | 287 / 1 |
| 11 | fable/engine-123-k1-2026-11-14 | merged, 1 conflict + 1 compile fix | 287 / 1 |
| 12 | prfix/lfm2-cubecl | merged, 2 conflicted files | 299 / 1 |
| 13 | opus/scrape-v2-2026-11-11 | merged, Cargo.toml + moe.rs conflicts, v2 ported | 305 / 1 |
| 14 | fable/work-to-weights-2026-11-11 | merged, docs conflict | 305 / 1 |
| 15 | fable/engine-e1b-gemma4-2026-11-08 | merged, Cargo.toml conflict | 305 / 1 (+11 gemma4 tests pass with -p) |
| 16 | tuner/fleet-layout-2026-11-07 | merged, no conflicts | 323 / 1 |

Not merged: none. Merges 1, 2 and 5 were done while a second helper also worked in the worktree: the helper committed merge 5 (message "lb-q4-gpu example transcode_gguf ...", adding Q5_0=6, MXFP4=39, NVFP4=40 ids to examples/transcode_gguf.rs because `cargo check --all-targets` failed there) and merge 8 (no conflicts). On resume HEAD was ddb2ce9 with merges 1, 2, 5, 8 present; baseline was re-run there: 287 / 1. Branches 3, 4, 6, 7 were already ancestors of HEAD at that point.

## Conflict decisions (double-check these)

1. **inkling2-gpu, crates/lb-qwen4/src/dev.rs** (7 hunks). HEAD had the two-card layer ranges (`new_range`, `l0..l1`, `head/output: Option`, `set_res`); the branch had grouped batch kernels, pinned experts (`LB_Q4_EXPERT_MB`), argmax/Check passes, MTP/spec, QSA on device. Kept the branch's code and ported the ranges onto it: loops run `l0..l1` with `li = il - l0` indexing `layers`, `res`, `keep.lin`; the pinned-expert profile, `pins` and route counts stay indexed by global layer; the pinned-expert budget uses this card's strides. Dropped HEAD's `cap > 2048` bail because the branch made the device path handle long context (QSA). `batch_cap` compares with this card's layer count. The MTP block is built only on a one-card model (as HEAD). Not run on a card.
2. **inkling2-gpu, crates/lb-server/src/qwen4.rs**. Kept HEAD's `Pipe` as the device handle and the branch's `Ahead` (MTP/spec). Added to `Pipe` (crates/lb-qwen4/src/pipe.rs): `has_mtp`, `single_card`, `mtp_catchup`, `spec_step`, `take_back`, `check_fits`; spec/MTP work only with one card. Saved reads: one `DevCheckpoint` per card written/read in stage order (a one-card file is unchanged).
3. **inkling2-gpu, docs/QWEN4.md**: kept both sides (two-card section and the branch's sections).
4. **engine-123-k1, crates/lb-q4-gpu/src/store.rs**: kept HEAD's `pick_from` (card-profile setting), added the branch's `LB_DD_I8` override and "i8" in the message. Added an `I8` arm (shared with `Dp4a`, same quantisation and exact integer sum) to the match in `tests/math_variants_match_reference.rs` so it compiles; that GPU test was only compiled, not run.
5. **prfix/lfm2-cubecl, lb-lfm2/src/moe.rs and lb-server/src/main.rs**: kept HEAD in all hunks; the Scraper (with `flush_request`) already lives in lb-capture, and main.rs already had the generalised `guarded`/`discard_request`/`after_request(generated)`. The branch's tests (`flush_request...`, `request_state_is_discarded_on_every_exit`) pass.
6. **scrape-v2, Cargo.toml**: union of member lists (lb-cofire added to members and default-members). **moe.rs**: kept HEAD (re-export from lb-capture), then ported schema v2 into `crates/lb-capture/src/scrape.rs`: `Route.logits/near`, v2 fields on `Activation`/`Scrape`, `set_schema`, `NAUTIBURN_SCRAPE_SCHEMA=1`. Default output is now v2, so the existing pinned-bytes test sets schema 1 (same expected bytes, not weakened) and a new v2 pinned-bytes test was added. Struct literals in tests (lb-calibrate trace.rs, moe.rs, lb-server qwen.rs) got the new fields.
7. **work-to-weights, docs/WORK_TO_WEIGHTS.md**: both sides appended sections; kept both.
8. **gemma4, Cargo.toml**: members and workspace.dependencies unioned; `lb-gemma4` is not a default member (as on its branch). One `Route` literal got `..Default::default()`.
