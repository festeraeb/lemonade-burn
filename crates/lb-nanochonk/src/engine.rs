//! The hook through which the big matrix products leave the processor. The forward pass, its state and all the small steps
//! between the products stay in `model.rs`, one copy for every way of running; an [`Engine`] (the cards, `dev.rs`) only
//! takes the products it holds. With no engine, or with llama.cpp's rounding on, everything runs on the processor as before.

use crate::model::{Model, State};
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

    /// A whole token on the engine when it can run the layers itself (a layer in one trip to its card, see `dev.rs`): the
    /// logits when asked for. `None`: the engine only takes products, `Model::forward` runs the pass through [`Engine::group`]
    /// and [`Engine::moe`]. The engine advances everything in `st` but the position.
    fn token(&mut self, _m: &Model<'_>, _st: &mut State, _tok: u32, _want_logits: bool) -> Option<Result<Option<Vec<f32>>, String>> {
        None
    }

    /// Several tokens of one sequence in order (a prompt), the logits after the last one when asked for: an engine that runs
    /// whole layers may have them on their way at the same time. `None` as for [`Engine::token`].
    fn tokens(&mut self, _m: &Model<'_>, _st: &mut State, _toks: &[u32], _want_logits: bool) -> Option<Result<Option<Vec<f32>>, String>> {
        None
    }

    /// Most tokens [`Engine::check`] takes; 0: it cannot.
    fn check_most(&self) -> usize {
        0
    }

    /// Several tokens with the logits after each (`[token][vocabulary]`), so that [`Engine::take_back`] can undo all but the first.
    /// `None` as for [`Engine::token`].
    fn check(&mut self, _m: &Model<'_>, _st: &mut State, _toks: &[u32]) -> Option<Result<Vec<f32>, String>> {
        None
    }

    /// Bring what the engine holds of the sequence, and `State::seen`, back to its first `keep` tokens (the caller cuts the rest of `st`).
    fn take_back(&mut self, _m: &Model<'_>, _st: &mut State, _keep: usize) -> Result<(), String> {
        Err("this engine cannot take tokens back".into())
    }

    /// One pass of the draft block on `streams` ([`Model::draft`]): the logits and the streams behind it. It adds a cell to the block's
    /// attention in `st`. `None`: the engine has no such block.
    #[allow(clippy::type_complexity)]
    fn draft(&mut self, _m: &Model<'_>, _st: &mut State, _streams: &[f32]) -> Option<Result<(Vec<f32>, Vec<f32>), String>> {
        None
    }

    /// Copy into `st` what the engine holds of its sequence beyond `st` itself (the delta-net layers' state when it lives on
    /// the cards), so that `st` can be copied and used again later.
    fn save_state(&mut self, _st: &mut State) -> Result<(), String> {
        Ok(())
    }

    /// The end of a token: hand back what the token borrowed.
    fn token_done(&mut self) -> Result<(), String> {
        Ok(())
    }
}
