# cubecl-ir 0.11.2, patched for lemonade-burn

One change, `src/amd.rs`, `AMDArchitecture::parse`: the Vega architectures (`gfx900`, `gfx902`, `gfx904`, `gfx906`) are read as
the `GFX908` family instead of `Other`.

Why: the HIP runtime (`cubecl-hip`) refuses a card whose wavefront width the table does not know ("the driver reports a
wavefront of 64 for gfx900, but the architecture table generates code for None"), so our Instinct MI25 cards (gfx900) could
not be opened at all. Vega runs wave64 like gfx908.

What it does not make true: gfx900 has no MFMA matrix instructions. The family answers `is_mfma_capable` with yes, so a kernel
that used matrix fragments would be built with instructions the card lacks. lemonade-burn's kernels use them only on cards
with a plane size of 32 (`store.rs`, `tensor_cores`), never here.

To upstream: a family of its own for gfx90x (wave64, no MFMA, no WMMA) in `AMDArchitecture`, with `rocwmma_compiler.rs` in
cubecl-cpp giving it no fragments.
