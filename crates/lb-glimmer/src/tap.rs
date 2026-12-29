//! Tap names: llama.cpp's own `cb()` names in `muse-glimmer.cpp` and in the helpers it calls, so that a dump of llama.cpp can be
//! compared name by name. Layer taps are keyed `"<name>-<layer>"`, whole-model taps by the bare name. Every tap is `[token][dim]`.

use crate::Taps;

pub fn key(name: &str, il: usize) -> String {
    format!("{name}-{il}")
}

pub fn put(taps: &mut Option<&mut Taps>, name: &str, il: usize, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(key(name, il), v.to_vec());
    }
}

pub fn put_bare(taps: &mut Option<&mut Taps>, name: &str, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(name.to_string(), v.to_vec());
    }
}

/// The dequantised embedding rows.
pub const EMBD: &str = "embd";
/// After the weightless norm: the first layer's input.
pub const EMBD_NORM: &str = "embd_norm";
pub const ATTN_NORM: &str = "attn_norm";
/// The three projections of `attn_norm`, before the per-head norm and the rotation.
pub const QCUR: &str = "Qcur";
pub const KCUR: &str = "Kcur";
pub const VCUR: &str = "Vcur";
/// Query and key after the per-head norm and the position rotation.
pub const QCUR_ROPE: &str = "Qcur_rope";
pub const KCUR_ROPE: &str = "Kcur_rope";
/// What the heads read, `n_head * head_dim` a token.
pub const ATTN_OUT: &str = "attn_out";
pub const ATTN_GATE_PROJ: &str = "attn_gate_proj";
pub const ATTN_GATE_SIG: &str = "attn_gate_sig";
pub const ATTN_GATED: &str = "attn_gated";
pub const ATTN_O_PROJ: &str = "attn_o_proj";
pub const ATTN_POST_NORM: &str = "attn_post_norm";
pub const FFN_INP: &str = "ffn_inp";
pub const FFN_NORM: &str = "ffn_norm";
pub const FFN_UP: &str = "ffn_up";
/// The gate projection before SiLU.
pub const FFN_GATE: &str = "ffn_gate";
/// `silu(gate) * up`.
pub const FFN_SWIGLU: &str = "ffn_swiglu";
pub const FFN_OUT: &str = "ffn_out";
pub const FFN_POST_NORM: &str = "ffn_post_norm";
pub const L_OUT: &str = "l_out";
pub const RESULT_NORM: &str = "result_norm";
pub const RESULT_OUTPUT: &str = "result_output";

/// Every layer tap, in the order of the forward pass.
pub const LAYER: [&str; 20] = [
    ATTN_NORM, QCUR, KCUR, VCUR, QCUR_ROPE, KCUR_ROPE, ATTN_OUT, ATTN_GATE_PROJ, ATTN_GATE_SIG, ATTN_GATED, ATTN_O_PROJ, ATTN_POST_NORM, FFN_INP, FFN_NORM, FFN_UP, FFN_GATE,
    FFN_SWIGLU, FFN_OUT, FFN_POST_NORM, L_OUT,
];
