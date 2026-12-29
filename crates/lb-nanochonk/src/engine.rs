//! The hook through which the big matrix products leave the processor. The forward pass, its state and all the small steps
//! between the products stay in `model.rs`, one copy for every way of running; an [`Engine`] (the cards, `dev.rs`) only
//! takes the products it holds. With no engine, or with llama.cpp's rounding on, everything runs on the processor as before.

use crate::weights::Moe;
use lb_gguf::QuantMat;

pub trait Engine: Send {
    /// `out[i] = ws[i] . x`, all on the same input. `cpu` does one product on the processor: the engine calls it for every
    /// matrix it does not hold (while its own products run).
    fn group(&mut self, ws: &[&QuantMat<'_>], x: &[f32], cpu: &dyn Fn(&QuantMat<'_>, &[f32]) -> Vec<f32>) -> Result<Vec<Vec<f32>>, String>;

    /// The feed-forward of expert layer `il` up to the sums: the routed experts `ids` on `narrow` (each `down(act(up(narrow)))`
    /// in the latent, in the order of `ids`), and the shared expert on `x` (`down_shexp(act(up_shexp(x)))`). `act` is the
    /// family's activation with `clamp`.
    fn moe(&mut self, il: usize, m: &Moe<'_>, x: &[f32], narrow: &[f32], ids: &[usize], clamp: f32) -> Result<(Vec<Vec<f32>>, Vec<f32>), String>;

    /// The end of a token: hand back what the token borrowed.
    fn token_done(&mut self) -> Result<(), String> {
        Ok(())
    }
}
