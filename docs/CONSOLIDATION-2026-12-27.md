# Consolidation 2026-12-27

One branch with all engine work: `cesarops/engine-2026-12-27` (local, never pushed to the public origin). It starts from
`cesarops/two-card-2026-12-26` (6be940e), which already held everything of docs/CONSOLIDATION-2026-12-15.md plus the work since.

## Added now
| branch | result |
|---|---|
| fable/lb-embed-2026-12-15 | merged (d553726): crate `lb-embed`, `/v1/embeddings`; one conflict, the member list in Cargo.toml |
| recipe picker | new: `lb-pack pick`, docs/PACKING.md |
| warm-up on a card | 700 tokens instead of 4, docs/QWEN4.md round 28 |

## Left out, and why
| branch | why |
|---|---|
| cesarops/q3k-iq3xxs-wgpu-2026-12-17 (8 commits, from a base of 11-07) | a second, older LFM2.5 path: 23 conflicts in types.rs, dense.rs, model.rs, moe.rs, lib.rs, store.rs. The low-bit kernels it adds exist here for the same types (`iq.rs`), and whole layers decode on the card here. The branch stays. Speed of the two paths was not compared |
| origin/feat/expert-stack-alt (11-01) and a rescue copy of the same idea (`GpuExpertStack`) | replaced by the routed `GpuExpertLayer` |
| 5 origin branches whose only extra commit removes internal addresses from docs | matter only if one of them is ever pushed to a public place |
| forge/* and lanes/* | copies from automatic coding runs, not looked at one by one here |

## Work that was not committed
Nine worktrees had changed or new files. Every source file in them was compared by content (`git hash-object`) with the repo: all are stored in a
commit or a rescue branch. No stashes. Source folders on c1 and c4: nothing lost (c1 has one older member list in a Cargo.toml). c2 and c3 hold
no source.

## Tests after the merge
Default members: 447 tests: 446 passed in the full run, the one failure was the picker's own test waiting for its data file, which passes since. With the card features: server 65 of 65, layer split 4 of 4.
Kernel tests on the cards were not run again: the merge touches no kernel.
