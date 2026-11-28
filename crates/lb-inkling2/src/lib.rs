//! Inkling-2-Mini (`inkling2_loop`) engine.

pub mod attn;
pub mod config;
pub mod math;
pub mod weights;

pub use attn::{attend, AttnInputs, SlotKv};
pub use config::Config;
pub use weights::{mm, Ctrl, DenseMat, Layer, LoopCtrl, Model};

/// Named intermediate tensors, `"<name>-<slot>"` -> `[token][dim]`.
pub type Taps = std::collections::HashMap<String, Vec<f32>>;
