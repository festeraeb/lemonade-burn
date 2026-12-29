//! Pictures for the language models of this workspace.
//!
//! [`pic`] turns the bytes of a PNG or JPEG file into the pixels a tower takes, with the sizes and the resampling llama.cpp uses for
//! `qwen3vl` (`tools/mtmd/mtmd-image.cpp`), bit for bit. [`tower`] is the picture part of a GGUF `mmproj` file (projector
//! `qwen3vl_merger`: Qwen3-VL, Qwen 4 and their fine-tunes) in Burn, on the processors or a card: `[tokens, width of the language model]`.
//! Neither knows anything of a language model.

pub mod pic;
pub mod tower;

pub use pic::{Limits, Picture, Prepared, SizeRule};
pub use tower::{Tower, TowerOpts};
