//! The forward pass of muse-glimmer, a step a function, in the order of llama.cpp's graph (`muse-glimmer.cpp`). Each function
//! takes rows `[token][dim]` and gives rows back, so that `glimmer-check` can feed any one of them llama.cpp's own input.
//!
//!   x  = rms(embedding)                                     (no weight, the file's eps)
//!   per layer:
//!     a  = rms(x) * attn_norm
//!     q, k, v = Wq a, Wk a, Wv a
//!     q, k = rms_per_head(q) * q_norm, rms_per_head(k) * k_norm; on a local layer both are then turned by their position
//!     h  = heads read the stored keys and values             (causal; on a local layer only the last n_swa positions)
//!     o  = Wo (h * sigmoid(Wgate a))
//!     y  = x + rms(o, 1e-8) * attn_post_norm
//!     f  = rms(y) * ffn_norm
//!     d  = Wdown (silu(Wffn_gate f) * (Wup f))
//!     x  = y + rms(d, 1e-8) * ffn_post_norm
//!   logits = softcap(logit_scale * Wout (rms(x) * output_norm))

use crate::config::POST_NORM_EPS;
use crate::math::{attend, f16r, norm_heads, norm_row, rms_row, rope, rope_table, sigmoid, silu, softcap};
use crate::{tap, Model, Taps};
use lb_inkling2::mm;
use rayon::prelude::*;

/// The keys and values of every token so far, a layer a list: row `i` belongs to position `pos[i]`.
#[derive(Clone, Debug, Default)]
pub struct Cache {
    pub pos: Vec<usize>,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl Cache {
    pub fn new(n_layer: usize) -> Self {
        Cache { pos: Vec::new(), k: vec![Vec::new(); n_layer], v: vec![Vec::new(); n_layer] }
    }
    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
    /// Forget everything from token `n` on (`kv_dim` values a row).
    pub fn truncate(&mut self, n: usize, kv_dim: usize) {
        self.pos.truncate(n);
        for l in self.k.iter_mut().chain(self.v.iter_mut()) {
            l.truncate(n * kv_dim);
        }
    }
}

/// `rms(row) * w` on every row of `w.len()`.
pub fn norm_rows(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut y = x.to_vec();
    y.chunks_exact_mut(w.len()).for_each(|r| norm_row(r, w, eps));
    y
}

impl Model<'_> {
    /// The dequantised embedding rows of `ids` (llama.cpp: `build_inp_embd`, tap `embd`).
    pub fn embed(&self, ids: &[u32]) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let mut out = vec![0f32; ids.len() * e];
        for (row, &id) in out.chunks_exact_mut(e).zip(ids) {
            self.token_embd.dequant_row(id as usize, row);
        }
        out
    }

    /// The weightless norm over the embedding (`embd_norm`).
    pub fn embd_norm(&self, embd: &[f32]) -> Vec<f32> {
        let mut y = embd.to_vec();
        y.chunks_exact_mut(self.cfg.n_embd).for_each(|r| rms_row(r, self.cfg.eps));
        y
    }

    pub fn attn_norm(&self, il: usize, x: &[f32]) -> Vec<f32> {
        norm_rows(x, &self.layers[il].attn_norm, self.cfg.eps)
    }

    /// `Qcur`, `Kcur`, `Vcur`: the three projections of `a` (`m` rows).
    pub fn qkv(&self, il: usize, a: &[f32], m: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let l = &self.layers[il];
        (mm(l.q, a, m), mm(l.k, a, m), mm(l.v, a, m))
    }

    /// The per-head norm on queries (`weight = q_norm`) or keys (`k_norm`), and on a sliding-window layer the position rotation
    /// (a global layer has none, see [`crate::Config::rotates`]): rows of `heads * head_dim`, row `t` at position `pos[t]`.
    /// Taps `Qcur_rope`, `Kcur_rope` (llama.cpp gives them these names on every layer).
    pub fn norm_rotate(&self, il: usize, x: &mut [f32], weight: &[f32], pos: &[usize]) {
        let c = &self.cfg;
        let hd = c.head_dim;
        let width = x.len() / pos.len();
        let turn = c.rotates(il);
        x.par_chunks_exact_mut(width).zip(pos.par_iter()).for_each(|(row, &p)| {
            norm_heads(row, weight, c.eps);
            if turn {
                rope(row, hd, &rope_table(p, hd, c.rope_base_of(il)));
            }
        });
    }

    /// `attn_out`: every query row (at `pos[t]`) reads the cache of layer `il`.
    pub fn attention(&self, il: usize, q: &[f32], pos: &[usize], cache: &Cache) -> Vec<f32> {
        let c = &self.cfg;
        let qd = c.q_dim();
        let window = c.swa[il].then_some(c.n_swa);
        let rows: Vec<Vec<f32>> =
            q.par_chunks_exact(qd).zip(pos.par_iter()).map(|(qt, &p)| attend(qt, &cache.k[il], &cache.v[il], &cache.pos, p, window, c.n_head, c.n_head_kv, c.head_dim)).collect();
        rows.concat()
    }

    /// Put keys (after norm and rotation) and values of layer `il` into the cache, as llama.cpp's cache keeps them.
    pub fn store(&self, il: usize, k: &[f32], v: &[f32], cache: &mut Cache) {
        if self.kv_f16 {
            cache.k[il].extend(k.iter().map(|&x| f16r(x)));
            cache.v[il].extend(v.iter().map(|&x| f16r(x)));
        } else {
            cache.k[il].extend_from_slice(k);
            cache.v[il].extend_from_slice(v);
        }
    }

    /// `attn_gate_proj`: the gate's projection of `a`, before the sigmoid.
    pub fn gate_proj(&self, il: usize, a: &[f32], m: usize) -> Vec<f32> {
        mm(self.layers[il].gate, a, m)
    }

    /// `attn_o_proj`.
    pub fn o_proj(&self, il: usize, gated: &[f32], m: usize) -> Vec<f32> {
        mm(self.layers[il].o, gated, m)
    }

    /// `attn_post_norm` (`ffn = false`) or `ffn_post_norm`: the norm with the literal eps of 1e-8.
    pub fn post_norm(&self, il: usize, x: &[f32], ffn: bool) -> Vec<f32> {
        let l = &self.layers[il];
        norm_rows(x, if ffn { &l.ffn_post_norm } else { &l.attn_post_norm }, POST_NORM_EPS)
    }

    pub fn ffn_norm(&self, il: usize, y: &[f32]) -> Vec<f32> {
        norm_rows(y, &self.layers[il].ffn_norm, self.cfg.eps)
    }

    /// `ffn_up` and `ffn_gate` (before SiLU).
    pub fn ffn_up_gate(&self, il: usize, f: &[f32], m: usize) -> (Vec<f32>, Vec<f32>) {
        let l = &self.layers[il];
        (mm(l.ffn_up, f, m), mm(l.ffn_gate, f, m))
    }

    /// `ffn_out`.
    pub fn ffn_down(&self, il: usize, h: &[f32], m: usize) -> Vec<f32> {
        mm(self.layers[il].ffn_down, h, m)
    }

    /// One layer on `m` new tokens at the positions `pos`; `x` is the layer's input, the return its output (`l_out`).
    /// The tokens' keys and values are added to the cache. `cache.pos` must already hold `pos` at its end.
    pub fn layer(&self, il: usize, x: &[f32], pos: &[usize], cache: &mut Cache, taps: &mut Option<&mut Taps>) -> Vec<f32> {
        let m = pos.len();
        let l = &self.layers[il];
        let a = self.attn_norm(il, x);
        tap::put(taps, tap::ATTN_NORM, il, &a);
        let (mut q, mut k, v) = self.qkv(il, &a, m);
        tap::put(taps, tap::QCUR, il, &q);
        tap::put(taps, tap::KCUR, il, &k);
        tap::put(taps, tap::VCUR, il, &v);
        self.norm_rotate(il, &mut q, &l.q_norm, pos);
        self.norm_rotate(il, &mut k, &l.k_norm, pos);
        tap::put(taps, tap::QCUR_ROPE, il, &q);
        tap::put(taps, tap::KCUR_ROPE, il, &k);
        self.store(il, &k, &v, cache);
        let h = self.attention(il, &q, pos, cache);
        tap::put(taps, tap::ATTN_OUT, il, &h);
        let mut g = self.gate_proj(il, &a, m);
        tap::put(taps, tap::ATTN_GATE_PROJ, il, &g);
        g.iter_mut().for_each(|v| *v = sigmoid(*v));
        tap::put(taps, tap::ATTN_GATE_SIG, il, &g);
        g.iter_mut().zip(&h).for_each(|(g, h)| *g *= h);
        tap::put(taps, tap::ATTN_GATED, il, &g);
        let o = self.o_proj(il, &g, m);
        tap::put(taps, tap::ATTN_O_PROJ, il, &o);
        let o = self.post_norm(il, &o, false);
        tap::put(taps, tap::ATTN_POST_NORM, il, &o);
        let y: Vec<f32> = o.iter().zip(x).map(|(a, b)| a + b).collect();
        tap::put(taps, tap::FFN_INP, il, &y);
        let f = self.ffn_norm(il, &y);
        tap::put(taps, tap::FFN_NORM, il, &f);
        let (up, gate) = self.ffn_up_gate(il, &f, m);
        tap::put(taps, tap::FFN_UP, il, &up);
        tap::put(taps, tap::FFN_GATE, il, &gate);
        let h: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
        tap::put(taps, tap::FFN_SWIGLU, il, &h);
        let d = self.ffn_down(il, &h, m);
        tap::put(taps, tap::FFN_OUT, il, &d);
        let d = self.post_norm(il, &d, true);
        tap::put(taps, tap::FFN_POST_NORM, il, &d);
        let out: Vec<f32> = d.iter().zip(&y).map(|(a, b)| a + b).collect();
        tap::put(taps, tap::L_OUT, il, &out);
        out
    }

    /// The output head on rows `x` of the last layer: (`result_norm`, logits `[rows][n_vocab]`).
    pub fn head(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let c = &self.cfg;
        let n = norm_rows(x, &self.output_norm, c.eps);
        let mut logits = mm(self.output, &n, x.len() / c.n_embd);
        logits.iter_mut().for_each(|v| *v *= c.logit_scale);
        if c.softcap > 0.0 {
            softcap(&mut logits, c.softcap);
        }
        (n, logits)
    }

    /// Run `ids` as the next tokens after what `cache` holds. Returns the logits of every token (`all = true`, `[m][n_vocab]`)
    /// or of the last one only.
    pub fn forward(&self, ids: &[u32], cache: &mut Cache, mut taps: Option<&mut Taps>, all: bool) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let m = ids.len();
        if m == 0 {
            return Vec::new();
        }
        let p0 = cache.len();
        let pos: Vec<usize> = (p0..p0 + m).collect();
        cache.pos.extend_from_slice(&pos);
        let embd = self.embed(ids);
        tap::put_bare(&mut taps, tap::EMBD, &embd);
        let mut x = self.embd_norm(&embd);
        tap::put_bare(&mut taps, tap::EMBD_NORM, &x);
        for il in 0..self.cfg.n_layer {
            x = self.layer(il, &x, &pos, cache, &mut taps);
        }
        let rows = if all { &x[..] } else { &x[(m - 1) * e..] };
        let (n, logits) = self.head(rows);
        tap::put_bare(&mut taps, tap::RESULT_NORM, &n);
        tap::put_bare(&mut taps, tap::RESULT_OUTPUT, &logits);
        logits
    }
}

/// The index of the largest value (the first one on a tie).
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cache_forgets_from_a_token_on() {
        let mut c = Cache::new(2);
        c.pos = vec![0, 1, 2];
        c.k = vec![vec![1.0; 6], vec![2.0; 6]];
        c.v = c.k.clone();
        c.truncate(1, 2);
        assert_eq!((c.len(), c.k[0].len(), c.v[1].len()), (1, 2, 2));
        assert!(!c.is_empty());
    }

    #[test]
    fn norm_rows_norms_each_row_by_itself() {
        let y = norm_rows(&[3.0, 4.0, 30.0, 40.0], &[1.0, 2.0], 0.0);
        // rms of (3, 4) is sqrt(12.5)
        let r = 12.5f32.sqrt();
        assert!((y[0] - 3.0 / r).abs() < 1e-6 && (y[1] - 8.0 / r).abs() < 1e-6);
        assert!((y[2] - y[0]).abs() < 1e-5 && (y[3] - y[1]).abs() < 1e-5);
    }

    #[test]
    fn argmax_takes_the_first_of_equal_values() {
        assert_eq!(argmax(&[0.1, 0.7, 0.7, -1.0]), 1);
        assert_eq!(argmax(&[-3.0]), 0);
    }
}
