# Vendored pliron-llvm 0.19.0 (one patch, always on)

`src/to_llvm_ir.rs` (Add, Sub, Mul, Shl), `src/llvm_sys/core.rs` (`llvm_set_nuw`, `llvm_set_nsw`) and two expected lines of `tests/metadata.rs` differ
from the crates.io source; `tests/overflow_flags.rs` is new (and its entry in Cargo.toml).

**`nuw` and `nsw` of an integer operation reach LLVM.** They were read when LLVM-IR became pliron IR and stored on the operation, but not written on the way
back. The expected output of `metadata_to_llvm_ir` had recorded the loss: `add nsw i32` in, `add i32` out. Needed by `vendor/cubecl-llvm`. To upstream:
pliron, as it is.

Tests: `LLVM_SYS_231_PREFIX=~/.local/share/tracel/tracel-llvm-23.1.0-4 cargo test`.
