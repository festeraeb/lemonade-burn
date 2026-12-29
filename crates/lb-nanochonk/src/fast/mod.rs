//! The faster processor path: products of quantised rows and element-wise functions as vector code ([`kern`]), and on top of them
//! the steps of a pass that stay on the processor when cards do the big products ([`host`]): stream reads and writes, the
//! delta-net between its products, the small products of the router and the latent, an expert no card holds.
//! Exact f32 throughout (no rounding to 8 bits as ggml does); sums are taken in another order than in `math.rs`.

pub mod host;
/// The vector products and element-wise functions: they live in `lb-gguf` (the expert host uses them too).
pub use lb_gguf::kern;
