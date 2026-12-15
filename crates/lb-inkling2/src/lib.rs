//! Inkling-2-Mini (`inkling2_loop`) engine.

pub mod attn;
pub mod chat;
pub mod config;
#[cfg(feature = "gpu")]
pub mod dev;
pub mod math;
pub mod model;
pub mod moe;
pub mod tap;
pub mod tokenizer;
pub mod weights;

pub use attn::{attend, AttnInputs, SlotKv};
pub use config::Config;
pub use model::{depth_mix, Cache};
pub use moe::route;
pub use weights::{mm, Ctrl, DenseMat, Layer, LoopCtrl, Model};

/// Named intermediate tensors, `"<name>-<slot>"` -> `[token][dim]` (names in [`tap`]).
pub type Taps = std::collections::HashMap<String, Vec<f32>>;
