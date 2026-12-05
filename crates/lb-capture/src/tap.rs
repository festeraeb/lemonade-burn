//! The points a forward pass can be tapped at.
//!
//! Names follow llama.cpp's eval-callback names where it has one, so a capture can be laid
//! beside a llama.cpp dump. A model family whose graph uses other names for the same point
//! lists them in its own alias table (for example qwen35moe calls the residual after a layer
//! `post_moe-N` and the residual after the mixer `attn_residual-N`).

use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Values keyed by `"<name>-<layer>"`, rows `[token][dim]` flattened. The CPU references
/// already fill maps of this shape; [`TapSink`] is implemented for it.
pub type Taps = HashMap<String, Vec<f32>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Tap {
    /// Residual stream after the layer.
    #[serde(rename = "l_out")]
    LOut,
    /// Residual stream after the layer's mixer (attention, conv, delta-net), before the FFN.
    #[serde(rename = "ffn_inp")]
    FfnInp,
    /// What the mixer wrote into the residual stream.
    #[serde(rename = "attn_out")]
    AttnOut,
    /// What the FFN (or the MoE block) wrote into the residual stream.
    #[serde(rename = "ffn_out")]
    FfnOut,
    /// Router logits, `[token][n_expert]`.
    #[serde(rename = "ffn_moe_logits")]
    MoeLogits,
    /// Selected expert ids, `[token][k]`.
    #[serde(rename = "ffn_moe_topk")]
    MoeTopk,
    /// Weights of the selected experts, `[token][k]`.
    #[serde(rename = "ffn_moe_weights")]
    MoeWeights,
}

impl Tap {
    pub const ALL: [Tap; 7] = [Tap::LOut, Tap::FfnInp, Tap::AttnOut, Tap::FfnOut, Tap::MoeLogits, Tap::MoeTopk, Tap::MoeWeights];

    pub fn name(self) -> &'static str {
        match self {
            Tap::LOut => "l_out",
            Tap::FfnInp => "ffn_inp",
            Tap::AttnOut => "attn_out",
            Tap::FfnOut => "ffn_out",
            Tap::MoeLogits => "ffn_moe_logits",
            Tap::MoeTopk => "ffn_moe_topk",
            Tap::MoeWeights => "ffn_moe_weights",
        }
    }

    pub fn parse(s: &str) -> Option<Tap> {
        Tap::ALL.into_iter().find(|t| t.name() == s)
    }

    /// `"<name>-<layer>"`, the key in a capture file and in a [`Taps`] map.
    pub fn key(self, layer: u32) -> String {
        format!("{}-{layer}", self.name())
    }
}

/// Somewhere a forward pass can put tapped values. `want` is asked first so a pass does no
/// work (no copy, no device read) for a point nobody asked for.
pub trait TapSink {
    fn want(&self, layer: u32, tap: Tap) -> bool;
    /// `rows` holds `rows.len() / dim` consecutive tokens starting at position `pos0`.
    fn put(&mut self, layer: u32, tap: Tap, pos0: u32, dim: usize, rows: &[f32]);
}

/// A plain map keeps everything it is given, appended in the order it arrives.
impl TapSink for Taps {
    fn want(&self, _layer: u32, _tap: Tap) -> bool {
        true
    }

    fn put(&mut self, layer: u32, tap: Tap, _pos0: u32, _dim: usize, rows: &[f32]) {
        self.entry(tap.key(layer)).or_default().extend_from_slice(rows);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_round_trip() {
        for t in Tap::ALL {
            assert_eq!(Tap::parse(t.name()), Some(t));
        }
        assert_eq!(Tap::parse("kqv_out"), None);
        assert_eq!(Tap::LOut.key(11), "l_out-11");
    }

    #[test]
    fn a_map_is_a_sink() {
        let mut m = Taps::new();
        m.put(2, Tap::FfnOut, 0, 2, &[1.0, 2.0]);
        m.put(2, Tap::FfnOut, 1, 2, &[3.0, 4.0]);
        assert_eq!(m["ffn_out-2"], vec![1.0, 2.0, 3.0, 4.0]);
    }
}
