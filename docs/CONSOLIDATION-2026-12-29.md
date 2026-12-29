# Consolidation 2026-12-29

`master` is the engine line of 2026-12-27 (`cesarops/engine-2026-12-27`, 1fdca14): a fast-forward of 121 commits from the master of
2026-12-15. It was not pushed to the public origin. All local branches and two snapshots of open work were pushed to the private
backup repository with `cesaropsserver/scripts/save_all_work.py` (157 branches).

What docs/CONSOLIDATION-2026-12-27.md brought together is not repeated here. This file records what was looked at again on 12-29,
with the check that decided each case.

## Tests of the merged line

`cargo test --offline --no-fail-fast`, default members: 451 passed, 1 failed, 1 ignored.
The failure is `lb-gguf types::kquant_tests::e8m0_half_scale`, the same one as on 12-15; it is not touched here.
`cargo check -p lb-server --features qwen4-gpu,inkling2` and `cargo check --workspace --all-targets`: both finish.
Card tests were not run. `lb-q4-gpu --test fp4_routed` fails on t440 without a CUDA card (default wgpu adapter, NVFP4 with
subnormals, worst 1.4e-2); it fails the same way at 1fdca14 with and without the open work below, so it is the adapter, not a change.

## Branches that stay outside master, and why

| branch | what was checked | result |
|---|---|---|
| `cesarops/q3k-iq3xxs-wgpu-2026-12-17` (8 commits on a base of 11-07) | trial merge: 6 files, 23 conflict hunks (types.rs, dense.rs, model.rs, moe.rs, lib.rs, store.rs). Its kernels are for Q3_K, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS on wgpu; master's `lb-q4-gpu/src/iq.rs` is CubeCL code for both back ends and covers these types and more (IQ2_XXS, IQ2_XS, IQ1_S, IQ1_M) | not merged: a second copy of the same kernels and an older LFM2.5 path. The speed of the two paths was never compared |
| `forge/*` (106) and `lanes/*` (26): 40 different tips | each tip against master: 15 are the same task (NVFP4 reference decoder in tools/shader-debug), 3 the NaN count in inkling2-check, 7 the Q4_0 int8 kernels and `cpu_i8` knob, 14 early Q6_K/Q8_0 card matvec attempts, 1 the SPM tokenizer of lb-embed | not merged: copies of automatic coding runs at the same tasks. Master has each of them: `quant_golden.rs` (NVFP4), `top1_ref1` and the NaN rows in inkling2-check, `kernels_i8.rs` and `cpu_i8`, Q6_K/Q8_0 in lb-q4-gpu, lb-embed's tokenizer |
| `rescue/2026-12-15/*`, `rescue/2026-12-19/*` (11) | every open file of the nine work copies compared by content with its snapshot: all equal | not merged: Cargo.lock lines from builds (4), a built binary `tools/kimi-linear-ref/kimi_ref`, the bake-off record of 10-24 (`lbg-*`, 51 files, never part of the engine), `tools/h2d-probe`, and `GpuExpertStack` (replaced by the routed `GpuExpertLayer`) |
| `rescue/2026-12-29/cesarops/f16-read-2026-12-26` | new snapshot of the open work in /data/builds/lb-f16-read-20261226 (7 files of 12-26) | not merged: the first form of the half-precision read; its later form is in master (`iqgemm_half.rs`) |
| `rescue/2026-12-29/cesarops/engine-2026-12-27` | new snapshot of the open work in /data/builds/lb-two-card-20261226 (8 files and `crates/lb-qwen4/src/seen.rs`, 12-27 07:53 to 08:18 UTC, after 1fdca14): the draft layer's record of the trunk's streams. It builds with `--features cuda` and in lb-server; the card-free tests of lb-qwen4 and lb-q4-gpu pass apart from `fp4_routed` above | not merged: it changes the card path (`dev.rs`, `draft.rs`) and was never run on a card. Run the server tests on a card, then merge it |
| `worktree-agent-adfe745a464a8aa36` (11-01) | `GpuExpertStack` | not merged: replaced, as above |
| 5 branches on origin with one extra commit each ("scrub internal addresses...") | master's docs searched for 192.168., 10.44.0., GPU UUIDs, home paths, node names | nothing to merge; one address is left in the public master: docs/capture-results/c1-2026-12-05/c1_lemond.sh line 17 |

## Open files in work copies

Ten work copies had changed or new files. Seven are equal to an earlier snapshot. /data/builds/lb-inkling2-wt (detached, 11-30) holds
files that are equal to master's. The other two got the snapshots of 12-29 above. Nothing was changed in any work copy.

## Added the same day: two model families

Merged into master after the record above: `cesarops/glimmer-2026-12-29` (crate `lb-glimmer`, Muse Glimmer, docs/GLIMMER.md) and
`cesarops/nanochonk-2026-12-29` (crate `lb-nanochonk`, NemoChonk Nano 95B-A7B, docs/NANOCHONK.md). One conflict: the workspace
member list, both kept. Both are processor reference decoders with a check tool against llama.cpp; neither has a card path or a
server feature yet. The second branch also fixes a NaN in `lb-gguf/src/act.rs` (a block of activations too small for a
half-precision scale).

Tests with both crates in, `cargo test --offline --no-fail-fast`, default members: 482 passed, 1 failed, 1 ignored.
The failure is again `lb-gguf types::kquant_tests::e8m0_half_scale`. `cargo check -p lb-server --features qwen4-gpu,inkling2`
and `cargo check --workspace --all-targets` finish.
