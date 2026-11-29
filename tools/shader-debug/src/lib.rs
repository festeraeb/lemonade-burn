//! lb-shader-debug: correctness tools for lemonade-burn kernels, ported from festeraeb shader_debug
//! (see ../README.md and ../upstream/). `quant_golden` judges decoders against a line-for-line port of
//! ggml's `dequantize_row_*` on real GGUF blocks.
pub mod quant_golden;
