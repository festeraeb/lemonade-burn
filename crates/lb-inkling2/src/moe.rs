//! The MoE feed-forward (forward spec section 3): sigmoid router with a selection-only bias,
//! fused gate/up experts with per-expert output scales, SITU, down projection, weighted sum.
//! The FFN post-conv and the residual belong to the layer driver (`model.rs`).

use crate::math::situ;
use crate::tap::{self, key};
use crate::weights::{mm, Model};
use crate::Taps;
use lb_gguf::QuantMat;

/// Added to the sum of the selected probabilities before normalising (spec: `w / (sum + 1e-20)`).
pub const ROUTE_SUM_EPS: f32 = 1e-20;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Router for one token. `p = sigmoid(logits)`; the `k` experts with the largest `p + bias`
/// are selected (ties to the lower id), in descending order of `p + bias`; their weights are
/// `p / (sum(p_sel) + 1e-20) * scale` (the bias does not enter the weights).
pub fn route(logits: &[f32], bias: &[f32], k: usize, scale: f32) -> (Vec<usize>, Vec<f32>) {
    assert_eq!(logits.len(), bias.len());
    assert!(k <= logits.len());
    let p: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let key: Vec<f32> = p.iter().zip(bias).map(|(a, b)| a + b).collect();
    let mut idx: Vec<usize> = (0..p.len()).collect();
    // Stable sort, descending key: equal keys keep ascending id order.
    idx.sort_by(|&a, &b| key[b].total_cmp(&key[a]));
    idx.truncate(k);
    let sum: f32 = idx.iter().map(|&e| p[e]).sum();
    let w = idx.iter().map(|&e| p[e] / (sum + ROUTE_SUM_EPS) * scale).collect();
    (idx, w)
}

/// Rows `e*rows .. (e+1)*rows` of a stacked 3-D expert tensor, as one expert's matrix.
pub fn expert_slice<'a>(w: QuantMat<'a>, e: usize, rows: usize) -> QuantMat<'a> {
    let rb = w.row_bytes();
    QuantMat::new(w.ty, rows, w.cols, &w.bytes[e * rows * rb..(e + 1) * rows * rb])
}

/// One expert's fused gate/up projection and SITU for `m` rows of `x`: `gu = (gate_up @ x) *
/// scale`; rows `0..n_ff` of `gate_up` are the gate, `n_ff..2*n_ff` the up projection;
/// `h = situ(g, u)`. Returns `m * n_ff`.
pub fn gate_up_situ(gate_up: QuantMat<'_>, scale: f32, x: &[f32], m: usize, n_ff: usize, beta: f32, lin_beta: f32) -> Vec<f32> {
    assert_eq!(gate_up.rows, 2 * n_ff);
    let gu = mm(gate_up, x, m);
    let mut h = Vec::with_capacity(m * n_ff);
    for r in gu.chunks_exact(2 * n_ff) {
        let (g, u) = r.split_at(n_ff);
        h.extend(g.iter().zip(u).map(|(&g, &u)| situ(g * scale, u * scale, beta, lin_beta)));
    }
    h
}

fn put(taps: &mut Option<&mut Taps>, name: &str, slot: usize, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(key(name, slot), v.to_vec());
    }
}

impl Model<'_> {
    /// Router logits of physical layer `ip` for `m` rows of the normalised FFN input:
    /// `ffn_gate_inp @ x` in F32 (no activation rounding). Returns `m * n_expert`.
    pub fn router_logits(&self, ip: usize, x: &[f32], m: usize) -> Vec<f32> {
        self.layers[ip].ffn_gate_inp.mm(x, m)
    }

    /// Weighted expert sum of physical layer `ip` for `m` rows of the normalised FFN input `x`,
    /// given each token's selected experts and weights (selection order). Per token:
    /// `y = sum_j w_j * y_{sel_j}`, summed in selection order, with
    /// `y_e = (down_e @ situ(gate_up_e @ x)) * down_scale[e]`. Returns `m * n_embd` (before the
    /// FFN post-conv).
    pub fn experts(&self, ip: usize, x: &[f32], m: usize, sel: &[Vec<usize>], wts: &[Vec<f32>]) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[ip];
        let (e, nff, nx) = (c.n_embd, c.n_ff_exp, c.n_expert);
        assert_eq!(x.len(), m * e);
        assert_eq!(sel.len(), m);
        assert_eq!(wts.len(), m);
        let k = sel.first().map_or(0, |s| s.len());
        // Tokens (and their rank j) per expert, so each expert runs once on its gathered rows.
        let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nx];
        for (t, s) in sel.iter().enumerate() {
            assert_eq!(s.len(), k);
            for (j, &ex) in s.iter().enumerate() {
                users[ex].push((t, j));
            }
        }
        // ys[(t*k + j)*E ..] = y of token t's j-th expert.
        let mut ys = vec![0f32; m * k * e];
        for (ex, us) in users.iter().enumerate() {
            if us.is_empty() {
                continue;
            }
            let n = us.len();
            let mut xe = Vec::with_capacity(n * e);
            for &(t, _) in us {
                xe.extend_from_slice(&x[t * e..(t + 1) * e]);
            }
            let gus = l.ffn_gate_up_exps_scale.as_ref().map_or(1.0, |s| s[ex]);
            let dns = l.ffn_down_exps_scale.as_ref().map_or(1.0, |s| s[ex]);
            let h = gate_up_situ(expert_slice(l.ffn_gate_up_exps, ex, 2 * nff), gus, &xe, n, nff, c.situ_beta, c.situ_linear_beta);
            let y = mm(expert_slice(l.ffn_down_exps, ex, e), &h, n);
            for (i, &(t, j)) in us.iter().enumerate() {
                let dst = &mut ys[(t * k + j) * e..(t * k + j + 1) * e];
                for (d, &v) in dst.iter_mut().zip(&y[i * e..(i + 1) * e]) {
                    *d = v * dns;
                }
            }
        }
        let mut out = vec![0f32; m * e];
        for t in 0..m {
            let o = &mut out[t * e..(t + 1) * e];
            for j in 0..k {
                let w = wts[t][j];
                let yj = &ys[(t * k + j) * e..(t * k + j + 1) * e];
                if j == 0 {
                    o.iter_mut().zip(yj).for_each(|(ov, &v)| *ov = w * v);
                } else {
                    o.iter_mut().zip(yj).for_each(|(ov, &v)| *ov += w * v);
                }
            }
        }
        out
    }

    /// MoE of physical layer `ip` (tapped as cache slot `slot`) for `m` rows of the normalised
    /// FFN input `x` (after depth mix, loop control and `ffn_norm`). Returns the weighted expert
    /// sum (`m * n_embd`, before the FFN post-conv) and each token's experts in selection order.
    ///
    /// Taps: `FFN_NORM` (the input), `FFN_MOE_LOGITS`, `FFN_MOE_PROBS`, `FFN_MOE_TOPK`,
    /// `FFN_MOE_WEIGHTS`, `FFN_MOE_OUT`.
    pub fn moe(&self, ip: usize, x: &[f32], m: usize, mut taps: Option<&mut Taps>, slot: usize) -> (Vec<f32>, Vec<Vec<usize>>) {
        let c = &self.cfg;
        let l = &self.layers[ip];
        let (nx, k) = (c.n_expert, c.n_expert_used);
        put(&mut taps, tap::FFN_NORM, slot, x);
        let logits = self.router_logits(ip, x, m);
        let (mut sel, mut wts) = (Vec::with_capacity(m), Vec::with_capacity(m));
        for lt in logits.chunks_exact(nx) {
            let (s, w) = route(lt, &l.exp_probs_b, k, c.expert_weights_scale);
            sel.push(s);
            wts.push(w);
        }
        if taps.is_some() {
            put(&mut taps, tap::FFN_MOE_LOGITS, slot, &logits);
            let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
            put(&mut taps, tap::FFN_MOE_PROBS, slot, &probs);
            let ids: Vec<f32> = sel.iter().flatten().map(|&e| e as f32).collect();
            put(&mut taps, tap::FFN_MOE_TOPK, slot, &ids);
            let w: Vec<f32> = wts.iter().flatten().copied().collect();
            put(&mut taps, tap::FFN_MOE_WEIGHTS, slot, &w);
        }
        let y = self.experts(ip, x, m, &sel, &wts);
        put(&mut taps, tap::FFN_MOE_OUT, slot, &y);
        (y, sel)
    }
}
