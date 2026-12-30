//! `nemochonk` CPU reference decoder (NemoChonk-Nano-95B-A7B-Preview), written from llama.cpp's
//! `src/models/nemochonk.cpp`, `delta-net-base.cpp`, `llama-graph.cpp` and the ggml CPU ops they use (MIT, tree of
//! 2026-12-22); the code is this engine's own. How it was checked against llama.cpp: `docs/NANOCHONK.md`.
//!
//! The pass (per token, 40 layers, hidden 3072):
//! * the residual is 3 hyper-connection streams, all starting as the token embedding. A sub-layer READS one weighted sum
//!   of the streams (RMS norm with its own weight) and WRITES back: `streams = mix @ streams + write (x) output`
//!   (a 3x3 mix and 3 write weights per sub-layer); there is no plain residual add;
//! * mixer, most layers: a gated delta-net with 24 heads (key 128, value 64). q, 3 keys and 3 values per head come from
//!   one causal convolution over the last 4 tokens; the state takes 3 delta updates a token (decay on the first, read
//!   after the last), then a SiLU output gate and an RMS norm per head. It keeps the order of tokens: nothing else does;
//! * mixer, the other layers: multi-query attention, 16 heads x 256 over ONE key/value head, no position encoding. An
//!   indexer (4 heads x 128) limits a token to the 2048 best cells once the sequence is longer than that;
//! * feed-forward: none (some layers), a plain one (the first two layers), or routed experts: a sigmoid router with a
//!   bias picks 10 of 512, their weights are normalised and scaled by 3.16; the experts work in a 768-wide latent
//!   (`latent_down`, expert `up` 768 -> 4096, squared ReLU clamped through tanh at 16, `down`, RMS norm, `latent_up`)
//!   beside one shared full-width expert. The router and the latent read the streams as they were BEFORE the mixer wrote;
//! * head: one more read with `output_norm`, then `output.weight`.

pub mod cells;
pub mod config;
#[cfg(feature = "gpu")]
pub mod dev;
pub mod engine;
#[cfg(feature = "gpu")]
pub use lb_expert_host::far;
pub mod fast;
#[cfg(feature = "gpu")]
pub mod few;
pub mod math;
pub mod model;
pub mod prof;
pub mod tap;
pub mod tiers;
pub mod tokenizer;
pub mod weights;

pub use config::{Config, FfnKind, Mixer};
pub use model::{deinterleave, interleave, Feed, Model, State};
pub use tap::Taps;
