# Vendored pliron-spirv 0.16.1+sdk-1.4.357.0 (one patch, always on)

`src/lib.rs` (`PlironBuilder::define_value`) and two calls of it in `src/ops.rs` differ from the crates.io source; `tests/reserved_constant.rs` is new.
0.17.0 has the same code, but nothing is left to upstream: cubecl fixed the same bug on its side (tracel-ai/cubecl#1874, merged 2026-10-20: constants move to the
start of the entry block). That is in cubecl 0.12.0-pre.4 and not in 0.11.2 to 0.11.4. **Drop this folder when we move to cubecl 0.12.**

**An ID that was reserved for a constant is defined.** The phis of a loop header take values from the end of the loop, which is converted later, so
`value_id` reserves an ID for each of them. When such a value is a `builtin.constant` (or an address of a module variable), `to_spirv` put the constant's own
ID into the map in place of the reserved one, and the phi kept an ID that nothing defines. Any cube function that sets a variable to a constant inside a loop
and reads it in the next round is hit:

    let mut first = true;
    while step < k { if first || ... { .. } first = false; step += 1; }

`spirv-val`: "The following forward referenced IDs have not been defined". RADV (Mesa 26.3.3) writes to a null pointer in `vkCreateComputePipelines`
(`weighted_sum_kernel` of lb-q4-gpu; found through the crash of `decode_kernels_match_host` on an MI25 and an RX 6700 XT). Now the reserved ID is a copy of
the constant (`OpCopyObject`).
