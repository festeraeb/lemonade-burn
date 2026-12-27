//! What fits on a card, and which layers go on which card. The sizes come from the model file and the free memory from the driver, so two cards of
//! different size, or a card something else is already using, each get what they can hold.

use crate::{Hc, Mixer, Model};
use lb_gguf::kernels::QuantMat;

/// Card bytes of the parts of a model.
#[derive(Clone, Debug, PartialEq)]
pub struct Need {
    /// Each trunk layer without its experts, its cache for the whole context included.
    pub dense: Vec<usize>,
    /// The experts of each trunk layer.
    pub experts: Vec<usize>,
    /// What the last card holds besides its layers: the output mixer and head, and the draft layer.
    pub tail: usize,
    /// Working memory every card needs: the buffers of a batch and what the kernels ask for while they run.
    pub work: usize,
}

fn q(m: &QuantMat<'_>) -> usize {
    m.bytes.len()
}
fn hc(h: &Hc<'_>) -> usize {
    q(&h.down) + q(&h.up) + h.inject.as_ref().map_or(0, q) + h.norm.len() * 4
}

impl Need {
    /// `drafts`: with the model's own draft layer, on the last card.
    pub fn of(m: &Model<'_>, cap: usize, kv_bytes: f64, work: usize, drafts: bool) -> Self {
        let c = &m.cfg;
        let layer = |l: &crate::Layer<'_>| {
            let mixer = match &l.mixer {
                Mixer::Attn(w) => q(&w.q) + q(&w.k) + q(&w.v) + q(&w.o) + w.idx.as_ref().map_or(0, |i| q(&i.q_proj) + q(&i.k_proj)) + (2.0 * (cap * c.n_head_kv * c.head_dim) as f64 * kv_bytes) as usize,
                Mixer::Lin(w) => q(&w.qkv_z) + q(&w.beta_alpha) + q(&w.out) + (w.conv.len() + w.a.len()) * 4 + c.n_v_heads * c.head_k * c.head_k * 4,
            };
            let ple = l.ple.as_ref().map_or(0, |p| q(&p.key) + q(&p.value));
            // the shared expert's gate and up are kept twice (alone, and as one matrix), the router too
            mixer + ple + hc(&l.hc_attn) + hc(&l.hc_ffn) + 2 * (q(&l.sh_gate) + q(&l.sh_up)) + q(&l.sh_down) + l.router.len() * 8
        };
        let part = |m: &QuantMat<'_>| (m.row_bytes() * m.rows / c.n_expert).div_ceil(4) * 4 * c.n_expert;
        let experts = |l: &crate::Layer<'_>| part(&l.gate_exps) + part(&l.up_exps) + part(&l.down_exps);
        Need {
            dense: m.layers.iter().map(layer).collect(),
            experts: m.layers.iter().map(experts).collect(),
            tail: hc(&m.head) + q(&m.output) + m.mtp.as_ref().filter(|_| drafts).map_or(0, |d| layer(&d.layer) + experts(&d.layer) + q(&d.eh) + hc(&d.head)),
            work,
        }
    }

    /// Bytes of a card that holds `layers`, experts included or not.
    pub fn card(&self, layers: std::ops::Range<usize>, experts: bool) -> usize {
        let last = layers.end == self.dense.len();
        self.dense[layers.clone()].iter().sum::<usize>() + if experts { self.experts[layers].iter().sum() } else { 0 } + if last { self.tail } else { 0 } + self.work
    }

    /// Layers for each card, in order, so that the card with the least memory left over has as much as it can, and what is left on it (less than
    /// nothing: that much of the experts has to stay in RAM). `None` with more cards than layers.
    pub fn split(&self, free: &[usize]) -> Option<(Vec<usize>, i64)> {
        let n = self.dense.len();
        if free.is_empty() || free.len() > n {
            return None;
        }
        let left = |k: usize, a: usize, e: usize| free[k] as i64 - self.card(a..e, true) as i64;
        // best[a]: the cards from k on hold the layers from a on: (least left over, layers of card k)
        let last = free.len() - 1;
        let mut best: Vec<Option<(i64, Vec<usize>)>> = (0..n).map(|a| Some((left(last, a, n), vec![n - a]))).collect();
        for k in (0..last).rev() {
            best = (0..n)
                .map(|a| {
                    let ways = (a + 1..n).filter_map(|e| best[e].as_ref().map(|(l, v)| (left(k, a, e).min(*l), e - a, v)));
                    ways.max_by_key(|w| w.0).map(|(l, cnt, v)| (l, std::iter::once(cnt).chain(v.iter().copied()).collect()))
                })
                .collect();
        }
        best.swap_remove(0).map(|(l, v)| (v, l))
    }
}

/// Bytes of experts a card takes: what was asked for (0 = as much as there is), at most what is free after `spare` is set aside.
pub fn room(free: usize, spare: usize, asked: usize) -> usize {
    let most = free.saturating_sub(spare);
    if asked == 0 { most } else { asked.min(most) }
}

#[cfg(test)]
mod tests {
    use super::*;
    const MB: usize = 1 << 20;

    fn even(n: usize) -> Need {
        Need { dense: vec![50 * MB; n], experts: vec![550 * MB; n], tail: 500 * MB, work: 1500 * MB }
    }

    #[test]
    fn like_cards_share_and_the_head_counts() {
        let (s, left) = even(40).split(&[16_000 * MB, 16_000 * MB]).unwrap();
        assert_eq!((s, left), (vec![20, 20], (16_000 - 20 * 600 - 1500 - 500) * MB as i64));
    }

    #[test]
    fn the_smaller_card_gets_fewer_layers() {
        let n = even(40);
        for free in [[8_000 * MB, 24_000 * MB], [24_000 * MB, 8_000 * MB]] {
            let (s, left) = n.split(&free).unwrap();
            assert_eq!(s.iter().sum::<usize>(), 40);
            assert!(left > 0, "{s:?} leaves {left}");
            assert!(s[(free[0] > free[1]) as usize] <= 10, "{s:?}");
            // no other cut leaves the tighter card more
            for a in 1..40 {
                let l = (free[0] as i64 - n.card(0..a, true) as i64).min(free[1] as i64 - n.card(a..40, true) as i64);
                assert!(l <= left, "{a} layers on the first card leave {l}, {s:?} leaves {left}");
            }
        }
    }

    #[test]
    fn three_cards_and_too_little_memory() {
        let (s, left) = even(40).split(&[12_000 * MB, 12_000 * MB, 12_000 * MB]).unwrap();
        assert_eq!((s.len(), s.iter().sum::<usize>()), (3, 40));
        assert!(left > 0);
        assert!(even(40).split(&[8_000 * MB, 8_000 * MB]).unwrap().1 < 0);
        assert_eq!(even(2).split(&[MB; 3]), None);
    }

    #[test]
    fn a_budget_never_exceeds_the_card() {
        assert_eq!(room(10_000, 1_000, 0), 9_000);
        assert_eq!(room(10_000, 1_000, 5_000), 5_000);
        assert_eq!(room(10_000, 1_000, 14_600), 9_000);
        assert_eq!(room(500, 1_000, 0), 0);
    }
}
