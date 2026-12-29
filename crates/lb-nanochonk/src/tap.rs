//! Names of the values a pass can hand out, the same as llama.cpp's `cb()` names in `nemochonk.cpp` and `build_moe_ffn`, so
//! that a reference dump and ours are compared name by name. Layer values are keyed `"<name>-<layer>"`, the two of the
//! head carry the bare name. Every value is `[token][dim]`.

pub use lb_capture::Taps;

pub fn key(name: &str, il: usize) -> String {
    format!("{name}-{il}")
}

pub fn put(taps: &mut Option<&mut Taps>, name: &str, il: usize, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.entry(key(name, il)).or_default().extend_from_slice(v);
    }
}

pub fn put_bare(taps: &mut Option<&mut Taps>, name: &str, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.entry(name.to_string()).or_default().extend_from_slice(v);
    }
}

/// The mixer's input: the hyper-connection read with `attn_norm`. `n_embd` a token.
pub const ATTN_NORM: &str = "attn_norm";
/// The streams after the layer, in llama.cpp's layout: `n_stream` values for each of the `n_embd` positions
/// (`[e * n_stream + s]`), so `n_stream * n_embd` a token.
pub const L_OUT: &str = "l_out";
/// Sigmoid scores of all experts. `n_expert` a token.
pub const MOE_PROBS: &str = "ffn_moe_probs";
/// The chosen experts, best first, as f32 here (the reference file holds i32). `n_expert_used` a token.
pub const MOE_TOPK: &str = "ffn_moe_topk";
/// Their weights after the norm and the scale. `n_expert_used` a token.
pub const MOE_WEIGHTS: &str = "ffn_moe_weights_scaled";
/// The sum of the weighted expert outputs, in the latent. `moe_latent_size` a token.
pub const MOE_OUT: &str = "ffn_moe_out";
/// The head's input: the last hyper-connection read with `output_norm`.
pub const RESULT_NORM: &str = "result_norm";
pub const RESULT_OUTPUT: &str = "result_output";

/// Every layer value with its width, for the tools.
pub const LAYER_TAPS: [&str; 6] = [ATTN_NORM, L_OUT, MOE_PROBS, MOE_TOPK, MOE_WEIGHTS, MOE_OUT];
