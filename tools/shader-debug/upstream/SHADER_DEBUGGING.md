# Shader debugging tools

All tools live in `src/shader_synth/` and the `shader_debug` binary. They do not
depend on the shader language: a kernel is judged by its output, so the same
golden data and tolerances apply to WGSL, SPIR-V (naga or a prebuilt `.spv`),
and the engine's CPU decoders. Use lavapipe for GPU checks when the real cards
are busy:

```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
cargo build --release --bin shader_debug
B=target/release/shader_debug   # or $CARGO_TARGET_DIR/release/shader_debug
```

## 1. Quant golden suite (`golden`)

What it is for: catching decode bugs (wrong nibble order, wrong scale packing,
missing `-32`, signed/unsigned mix-ups) on real weights. It decodes N real
blocks from a GGUF tensor with a line-for-line port of ggml's
`dequantize_row_*` (`quant_golden.rs`, kept apart from engine code) and
compares each backend. It reports max abs and max rel error, the first
mismatch as (block, sub-block, index), and the bad count per sub-block, which
usually names the bug (for example, every odd index wrong means a nibble-order
bug).

```bash
$B golden --gguf /mnt/raid0/models/Gemma-4-26B-MoE-IQ4_XS-celeste.gguf --blocks 2048
$B golden --gguf X.gguf --tensor output.weight --backend wgsl --backend spirv
$B golden --gguf X.gguf --backend spirv --spv Q6_K=out/my_q6k.spv   # judge a prebuilt SPIR-V
```

Backends: `engine-cpu` (bridge::dequantize_tensor), `engine-cpu-safe`
(tensor_loader_safe), `wgsl`, `spirv` (the WGSL compiled by naga, or `--spv`).
CUDA is not wired in yet; it would be one more `DecodeBackend` impl.

The reference itself is pinned by unit tests (`cargo test --lib quant_golden`)
and was cross-checked against gguf-py's numpy `dequantize`.

## 2. Logit diff (`logit-diff`)

What it is for: deciding whether the forward pass is right, at the level that
matters (next-token log-probs). The reference is llama.cpp on the same GGUF.
Tokens come from the reference's `/tokenize`, so tokenizer bugs and
forward-pass bugs are reported separately.

```bash
CUDA_VISIBLE_DEVICES= llama-server -m X.gguf -ngl 0 --port 18977 -c 4096 &   # CPU reference
$B logit-diff --gguf X.gguf --ref http://127.0.0.1:18977 --prompt "3+3=" --k 10 --gpu 0
$B logit-diff --gguf X.gguf --ref http://127.0.0.1:18977 --prompt "3+3=" --ref-only
```

Normal noise between the two is under about 0.1 nat with the same argmax
(llama.cpp quantises activations to Q8 for K-quant dots, the engine does not).
A different argmax, or differences of whole nats, is a bug. Try three lengths
(5 tokens, past the 1024-token sliding window, about 2000 tokens): divergence
at 5 tokens but not at position 0 still points at RoPE, because the
highest-frequency RoPE pair turns 1 radian per position.

## 3. Layer bisect: not built yet

The engine already logs per-layer slices (`MOE_SLICE=1 MOE_SLICE_LAYER=..`).
Missing: a reference-side dump (llama.cpp `llama-eval-callback` is not built on
this host) and a comparer that reports the first layer whose hidden-state norm
differs by more than a tolerance.

## 4. Fix ledger (`ledger`)

What it is for: making sure an old fix stays fixed, and spotting fixes that only
worked because another bug compensated. `docs/fix_ledger.toml` lists each fix
(source commit or DEBUG_LOG section, claim, verdict, test, needs).

```bash
$B ledger --file docs/fix_ledger.toml          # skips entries whose needs are missing
LEDGER_GPU_VRAM_OK=1 $B ledger --all            # on a host with room for the model
```

A NO-TEST line is a fix with no automated proof yet. Write one.

## 5. Shader validation (`validate`, `wgsl2spv`)

`$B validate --dir shaders` parses and validates every `.wgsl` / `.spv` with naga
(the front end wgpu uses). `$B wgsl2spv in.wgsl out.spv` produces a validated
SPIR-V. Today 4 shaders fail (`requires f16` / `enable f16` is not supported
by naga 24): dequant_iq4xs, matmul_half2, silu_mul, weighted_accum.

## Adding a quant type

1. `quant_golden.rs`: add a `GgmlType` variant, and fill in `id()`,
   `block_bytes()`, `block_elems()` and `sub_block()`.
2. Add `ref_<type>(block, out)`, transliterated from `dequantize_row_<type>` in
   llama.cpp `ggml/src/ggml-quants.c`. Add a hand-checked unit test.
3. Add the arm in `reference_decode`.
4. Optional: register the GPU kernel in `default_gpu_kernels` (binding 0 raw
   u32 blocks, 1 output, 2 a 16-byte uniform holding the block or element count;
   one invocation per element; workgroup 256).
5. Add a `[[fix]]` or extend `tests/quant_golden_real.rs` with a file that has
   that type.
