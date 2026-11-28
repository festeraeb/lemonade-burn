//! Tap names, all in one place so the parity task can rename them to match llama.cpp's dumps.
//!
//! Layer taps are keyed `"<name>-<slot>"` (see [`key`]); whole-model taps (embedding, output
//! head) use the bare name, as llama.cpp names tensors built with layer index -1. Every tap is
//! `[token][dim]`, row-major, one row per token of the call. Names follow llama.cpp's `cb()`
//! names where known (`ffn_moe_*`, `ffn_out`, `l_out`, `result_*`); the rest are provisional.

use crate::Taps;

/// `"<name>-<slot>"`.
pub fn key(name: &str, slot: usize) -> String {
    format!("{name}-{slot}")
}

/// Store layer tap `"<name>-<slot>"` when tapping is on.
pub fn put(taps: &mut Option<&mut Taps>, name: &str, slot: usize, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(key(name, slot), v.to_vec());
    }
}

/// Store whole-model tap `name` (bare key) when tapping is on.
pub fn put_bare(taps: &mut Option<&mut Taps>, name: &str, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(name.to_string(), v.to_vec());
    }
}

// ---- inputs (bare names) ----
/// Dequantised embedding row (before `token_embd_norm`), E per token.
pub const INP_EMBD: &str = "inp_embd";
/// Embedding after `token_embd_norm`: the first layer's input and the first depth block.
pub const INP_NORM: &str = "inp_embd_norm";

// ---- layer (per slot) ----
/// Layer input `inpSA`, E per token. Together with `INP_NORM` this reconstructs every block.
pub const LAYER_INP: &str = "layer_inp";
/// Attention depth-mix output (before loop control), `n_q*E` per token, column q at `[q*E..]`;
/// n_q = 1 on SWA layers, 3 (Q, K, V) on global layers. Absent at physical layer 0.
pub const ATTN_MIX: &str = "attn_mix";
/// Loop messages `mix(bank, bank_out, loop_msg_query)`, `4*E` per token, columns Q, K, V, FFN.
/// Passes 2-3 only.
pub const LOOP_MSG: &str = "loop_msg";
/// Attention inputs after loop control (passes 2-3 only), E per token: Q, K, V.
pub const ATTN_CTRL: [&str; 3] = ["attn_ctrl_q", "attn_ctrl_k", "attn_ctrl_v"];
/// Normalised attention inputs (what `Model::attention` takes), E per token: Q, K, V.
pub const ATTN_NORM: [&str; 3] = ["attn_norm_q", "attn_norm_k", "attn_norm_v"];
/// Q after clip and tau, `n_head*D`.
pub const ATTN_Q: &str = "attn_q";
/// K after conv and clip (before f16 rounding), `n_head_kv*D`.
pub const ATTN_K: &str = "attn_k";
/// V after conv and RMS (before f16 rounding), `n_head_kv*D`.
pub const ATTN_V: &str = "attn_v";
/// Relative query R after clip and tau, `n_head*rel_len`.
pub const ATTN_REL: &str = "attn_rel";
/// Sink logits `attn_sink_proj @ inputs[0]`, `n_head`.
pub const ATTN_SINK: &str = "attn_sink";
/// Softmax output times sigmoid gate (input of `attn_output`), `n_head*D`.
pub const ATTN_GATED: &str = "attn_gated";
/// Attention output after post-conv (before the residual), E.
pub const ATTN_OUT: &str = "attn_out";
/// Stream after the attention residual (or the attention output on block-start layers), E.
pub const FFN_INP: &str = "ffn_inp";
/// FFN depth-mix output, E.
pub const FFN_MIX: &str = "ffn_mix";
/// FFN input after loop control (passes 2-3 only), E.
pub const FFN_CTRL: &str = "ffn_ctrl";
/// Router and expert input (after `ffn_norm`), E. Input of `Model::moe`.
pub const FFN_NORM: &str = "ffn_norm";
/// Router logits (F32), `n_expert`.
pub const FFN_MOE_LOGITS: &str = "ffn_moe_logits";
/// Sigmoid of the router logits, `n_expert`.
pub const FFN_MOE_PROBS: &str = "ffn_moe_probs";
/// Selected expert ids as f32, in selection order, `n_expert_used`.
pub const FFN_MOE_TOPK: &str = "ffn_moe_topk";
/// Normalised, scaled expert weights in selection order, `n_expert_used`.
pub const FFN_MOE_WEIGHTS: &str = "ffn_moe_weights";
/// Weighted expert sum (before the FFN post-conv), E.
pub const FFN_MOE_OUT: &str = "ffn_moe_out";
/// FFN output after post-conv (before the residual), E.
pub const FFN_OUT: &str = "ffn_out";
/// Layer output, E.
pub const L_OUT: &str = "l_out";

// ---- output head (bare names; last token only in `forward`, every token in `forward_all`) ----
/// Output depth-mix result (input of `Model::output_head`), E.
pub const RESULT_MIX: &str = "result_mix";
/// After `output_norm`, E.
pub const RESULT_NORM: &str = "result_norm";
/// Logits after softcap, cut to `n_vocab_unpadded`.
pub const RESULT_OUTPUT: &str = "result_output";
