//! Muse Glimmer (`muse-glimmer`) engine: the CPU reference decoder.
//!
//! The forward pass follows llama.cpp's `src/models/muse-glimmer.cpp` step by step; every step has a tap with llama.cpp's own
//! `cb()` name ([`tap`]), and `glimmer-check` compares each one with llama.cpp's dumps (docs/GLIMMER.md).

pub mod config;
#[cfg(feature = "cuda")]
pub mod dev;
pub mod flash;
#[cfg(feature = "cuda")]
pub mod flash_dev;
pub mod math;
pub mod model;
pub mod tap;
pub mod text;
pub mod weights;

pub use config::Config;
pub use model::Cache;
pub use weights::{Layer, Model};

/// Named intermediate tensors: `"<name>-<layer>"`, or the bare name for whole-model ones, each `[token][dim]`.
pub type Taps = std::collections::HashMap<String, Vec<f32>>;
