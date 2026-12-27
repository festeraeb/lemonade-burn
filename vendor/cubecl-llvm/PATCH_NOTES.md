# Vendored cubecl-llvm 0.11.2 (one patch, always on)

`src/shared/to_llvm/math.rs` (`no_wrap`, used by the sums and products of integers) differs from the crates.io source; `neighbours_kernel` in
`src/shared/offline_kernels.rs` and the test `neighbours_share_one_address` in `src/nvptx/offline_tests.rs` are new, and `[patch.crates-io]` in Cargo.toml.

**A sum or product of indices is marked as one that does not wrap (`nuw`).** `IndexOp` already says so of the address (its comment: LLVM cannot fold constant
offsets otherwise), but the index is worked out in 32 bits and widened, and LLVM may not take `+ 1` out of `zext(i + 1)` unless the sum is known not to wrap.
So every `a[i + k]` of an unrolled loop had an add, a shift or multiply and a 64-bit add of its own, and `ptxas` could not join neighbouring loads. In Rust a
`usize` that goes over the end is an error, so nothing correct changes; `u32` arithmetic keeps wrapping, and differences are not marked.
The matrix product of `lb-q4-gpu/src/spans.rs` for a P100 (Q8_0, 32 units a row): 764 -> 608 instructions, 64 shared loads -> 32 of two words.
Needs `vendor/pliron-llvm` (the flag was lost there). To upstream: tracel-ai/cubecl, after pliron.

Tests: `cargo test --features nvptx`.
