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
/// The delta-net's projections of a token (q, the keys, the values) before the convolution. Ours is the channels of one
/// token; the reference holds the convolution's whole input: `[d_conv - 1 + tokens][channels]`, the state's columns first.
pub const QKV: &str = "conv_input";
/// What the delta-net reads from its state after the last update of a token, before the output gate. Ours is
/// `[head][value width]` a token; the reference keeps every update at the op's full width: `[key width][head][token * updates]`.
pub const DELTA_OUT: &str = "attn_output";
/// What attention hands to `attn_output.weight`. Ours is `[head][dim]` a token; the reference `[dim][token][head]`.
pub const KQV: &str = "kqv";
/// A plain or shared feed-forward after `up`, and after the clamped squared ReLU. Its width a token.
pub const FFN_UP: &str = "ffn_up";
pub const FFN_ACT: &str = "ffn_sqr(relu)";
/// The chosen experts, best first: after `up`, after the activation, after `down`. `n_expert_used` times the width a token.
pub const MOE_UP: &str = "ffn_moe_up";
pub const MOE_ACT: &str = "ffn_moe_relu_sqr";
pub const MOE_DOWN: &str = "ffn_moe_down";
/// The head's input: the last hyper-connection read with `output_norm`.
pub const RESULT_NORM: &str = "result_norm";
pub const RESULT_OUTPUT: &str = "result_output";

/// Layer values that ours and the reference hold in the same layout.
pub const SAME_LAYOUT: [&str; 9] = [ATTN_NORM, MOE_PROBS, MOE_WEIGHTS, MOE_UP, MOE_ACT, MOE_DOWN, MOE_OUT, FFN_UP, FFN_ACT];

/// Values that stand at most ONE product with a rounded input behind the layer's input (the read is exact, the delta-net
/// and attention work in f32 after their projections). The others stand behind two or more such products: the experts
/// behind `latent_down` and `up`, the shared feed-forward behind the mixer's output matrix and its own `up`.
pub const ONE_PRODUCT: [&str; 6] = [ATTN_NORM, QKV, DELTA_OUT, KQV, MOE_PROBS, MOE_WEIGHTS];
