//! The attention block of one layer (forward spec section 2, from the normalised inputs to the
//! post-conv output), per-slot K/V cache, and the per-slot conv state layout.
//!
//! Conv state of a slot: `conv_state_len(cfg)` floats. A channel range starting at channel
//! `off` with `ch` channels occupies `conv[3*off .. 3*(off+ch)]`, laid out as `math::convolve_step`
//! wants it (3 rows of `ch` past pre-conv inputs, oldest first). Channel offsets as in the spec:
//! K 0, V `n_head_kv*D` (1024), attention post-conv `2*n_head_kv*D` (2048), FFN post-conv
//! `2*n_head_kv*D + E` (4352).

use crate::math::{clip_heads, convolve_step, rel_bin, rms_row, sigmoid, tau};
use crate::tap::{self, key};
use crate::weights::{mm, Model};
use crate::{Config, Taps};
use rayon::prelude::*;

/// Cached K/V of one slot: `[n][n_head_kv*head_dim]` each, `pos[i]` = absolute position of row i.
/// K is stored after conv and clip, V after its RMS norm (f16-rounded when `Model::kv_f16`).
#[derive(Clone, Debug, Default)]
pub struct SlotKv {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub pos: Vec<usize>,
}

impl SlotKv {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.pos.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }
}

/// The three normalised attention inputs, `m` rows of `n_embd` each (Q/R/sink/gate read `q`).
pub struct AttnInputs<'x> {
    pub q: &'x [f32],
    pub k: &'x [f32],
    pub v: &'x [f32],
}

pub fn conv_off_k(_c: &Config) -> usize {
    0
}
pub fn conv_off_v(c: &Config) -> usize {
    c.n_head_kv * c.head_dim
}
pub fn conv_off_attn(c: &Config) -> usize {
    2 * c.n_head_kv * c.head_dim
}
pub fn conv_off_ffn(c: &Config) -> usize {
    2 * c.n_head_kv * c.head_dim + c.n_embd
}
/// Floats of one slot's conv state (3 past inputs x 6656 channels for this model).
pub fn conv_state_len(c: &Config) -> usize {
    3 * (2 * c.n_head_kv * c.head_dim + 2 * c.n_embd)
}
/// The `convolve_step` state of channels `off .. off+ch`.
pub fn conv_region(conv: &mut [f32], off: usize, ch: usize) -> &mut [f32] {
    &mut conv[3 * off..3 * (off + ch)]
}

/// Relative-position bias of one head for distance `d` (without the `-sink` term):
/// `pad_zero_row(table)[rel_bin(d, extent)] . r_head`, where `table` has at least `extent` rows
/// (bins) of `rel_len`; bin `extent` (distance outside `0..extent`) selects the zero row.
pub fn rel_bias(table: &[f32], r_head: &[f32], d: isize, extent: usize) -> f32 {
    let rl = r_head.len();
    debug_assert!(table.len() >= extent * rl, "bias table has fewer than extent rows");
    let b = rel_bin(d, extent);
    if b >= extent {
        return 0.0;
    }
    table[b * rl..(b + 1) * rl].iter().zip(r_head).map(|(a, r)| a * r).sum()
}

/// One query token (`q` = `n_head*hd`) against the keys of `kv`. Head h reads kv head
/// `h / (n_head/n_head_kv)`. Key i is masked if `kv.pos[i] > q_pos` (causal) or, with
/// `window = Some(w)`, if `q_pos - kv.pos[i] >= w`. Logits:
/// `dot(q_h, k_i)/sqrt(hd) + (bias(h, i) - sink[h])`; softmax over the unmasked keys plus one
/// extra logit of exactly 0. Returns `n_head*hd`.
#[allow(clippy::too_many_arguments)]
pub fn attend(
    q: &[f32],
    kv: &SlotKv,
    bias: &dyn Fn(usize, usize) -> f32,
    sink: &[f32],
    n_head: usize,
    n_head_kv: usize,
    hd: usize,
    window: Option<usize>,
    q_pos: usize,
) -> Vec<f32> {
    let kvd = n_head_kv * hd;
    let group = n_head / n_head_kv;
    let scale = 1.0 / (hd as f32).sqrt();
    let keys: Vec<usize> = (0..kv.pos.len())
        .filter(|&i| {
            let p = kv.pos[i];
            p <= q_pos && window.is_none_or(|w| q_pos - p < w)
        })
        .collect();
    let mut out = vec![0f32; n_head * hd];
    for h in 0..n_head {
        let kvh = h / group;
        let qh = &q[h * hd..(h + 1) * hd];
        let logits: Vec<f32> = keys
            .iter()
            .map(|&i| {
                let ki = &kv.k[i * kvd + kvh * hd..i * kvd + (kvh + 1) * hd];
                let qk: f32 = qh.iter().zip(ki).map(|(a, b)| a * b).sum();
                scale * qk + (bias(h, i) - sink[h])
            })
            .collect();
        let ws = sink_softmax(&logits);
        let o = &mut out[h * hd..(h + 1) * hd];
        for (&i, &w) in keys.iter().zip(&ws) {
            let vi = &kv.v[i * kvd + kvh * hd..i * kvd + (kvh + 1) * hd];
            for (ov, vv) in o.iter_mut().zip(vi) {
                *ov += w * vv;
            }
        }
    }
    out
}

/// Softmax over `logits` plus one extra logit of exactly 0 (the sink), which takes part in the
/// max and the denominator but gets no output weight.
pub fn sink_softmax(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().cloned().fold(0f32, f32::max);
    let ex: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
    let sum = (-mx).exp() as f64 + ex.iter().map(|&v| v as f64).sum::<f64>();
    let inv = (1.0 / sum) as f32;
    ex.iter().map(|&p| p * inv).collect()
}

/// f32 -> f16 -> f32, as the K/V cache stores values.
pub fn f16r(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

impl Model<'_> {
    /// Norm selection of spec section 2 for the inputs `x` (Q, K, V rows, `m * n_embd` each,
    /// after depth mix and loop control). SWA with messages: `attn_norm` on each; SWA without:
    /// `attn_norm` on `x[0]`, copied to all three; global: `attn_{q,k,v}_inp_norm`.
    pub fn norm_attn_inputs(&self, slot: usize, x: [&[f32]; 3], messages: bool) -> [Vec<f32>; 3] {
        let c = &self.cfg;
        let l = &self.layers[c.phys(slot)];
        let norm = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let mut y = x.to_vec();
            y.chunks_exact_mut(c.n_embd).for_each(|r| crate::math::norm_row(r, w, c.eps));
            y
        };
        if c.is_swa_slot(slot) {
            let w = l.attn_norm.as_deref().expect("SWA layer has attn_norm");
            if messages {
                [norm(x[0], w), norm(x[1], w), norm(x[2], w)]
            } else {
                let y = norm(x[0], w);
                [y.clone(), y.clone(), y]
            }
        } else {
            let (qn, kn, vn) = (
                l.attn_q_inp_norm.as_deref().expect("global layer has attn_q_inp_norm"),
                l.attn_k_inp_norm.as_deref().expect("global layer has attn_k_inp_norm"),
                l.attn_v_inp_norm.as_deref().expect("global layer has attn_v_inp_norm"),
            );
            [norm(x[0], qn), norm(x[1], kn), norm(x[2], vn)]
        }
    }

    /// Attention block of cache slot `slot` for `m` tokens at positions `p0 .. p0+m` (each sees
    /// keys up to and including itself). Appends the tokens' K/V to `kv`, advances `conv` (this
    /// slot's conv state, `conv_state_len` floats), and returns the post-conv attention output,
    /// `m * n_embd` (before the residual).
    ///
    /// Taps (`<name>-<slot>`, `m` rows each; names and contents in `crate::tap`): `ATTN_Q`,
    /// `ATTN_K`, `ATTN_V`, `ATTN_REL`, `ATTN_SINK`, `ATTN_GATED`, `ATTN_OUT`.
    #[allow(clippy::too_many_arguments)]
    pub fn attention(
        &self,
        slot: usize,
        inp: AttnInputs<'_>,
        m: usize,
        p0: usize,
        kv: &mut SlotKv,
        conv: &mut [f32],
        taps: Option<&mut Taps>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let l = &self.layers[c.phys(slot)];
        let swa = c.is_swa_slot(slot);
        let (e, nh, nkv, hd, rl) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.rel_len);
        let (qd, kvd) = (nh * hd, nkv * hd);
        assert_eq!(inp.q.len(), m * e);
        assert_eq!(inp.k.len(), m * e);
        assert_eq!(inp.v.len(), m * e);
        assert_eq!(conv.len(), conv_state_len(c));

        let mut q = mm(l.attn_q, inp.q, m);
        let k_pre = mm(l.attn_k, inp.k, m);
        let v_pre = mm(l.attn_v, inp.v, m);
        let mut r = mm(l.attn_rel, inp.q, m);
        let sink = l.attn_sink_proj.mm(inp.q, m);
        let gate = mm(l.attn_gate, inp.q, m);
        // Dynamic conv taps (global layers only): [m][4*n_head_kv], index lag + 4*h.
        let (k_dyn, v_dyn) = if swa {
            (None, None)
        } else {
            let kp = l.attn_k_conv_proj.as_ref().expect("global layer has attn_k_conv_proj");
            let vp = l.attn_v_conv_proj.as_ref().expect("global layer has attn_v_conv_proj");
            (Some(kp.mm(inp.k, m)), Some(vp.mm(inp.v, m)))
        };
        let nd = 4 * nkv;

        let mut k_tap = Vec::with_capacity(m * kvd);
        let mut v_tap = Vec::with_capacity(m * kvd);
        for t in 0..m {
            let pos = p0 + t;
            let mut k = convolve_step(
                &k_pre[t * kvd..(t + 1) * kvd],
                &l.attn_k_conv,
                k_dyn.as_ref().map(|d| &d[t * nd..(t + 1) * nd]),
                hd,
                conv_region(conv, conv_off_k(c), kvd),
            );
            clip_heads(&mut k, hd, None, c.qk_clip);
            let mut v = convolve_step(
                &v_pre[t * kvd..(t + 1) * kvd],
                &l.attn_v_conv,
                v_dyn.as_ref().map(|d| &d[t * nd..(t + 1) * nd]),
                hd,
                conv_region(conv, conv_off_v(c), kvd),
            );
            v.chunks_exact_mut(hd).for_each(|h| rms_row(h, c.eps));
            let qt = &mut q[t * qd..(t + 1) * qd];
            clip_heads(qt, hd, Some(&l.attn_q_clip), c.qk_clip);
            let rt = &mut r[t * rl * nh..(t + 1) * rl * nh];
            clip_heads(rt, rl, Some(&l.attn_rel_clip), c.rel_clip);
            if !swa {
                let ta = tau(pos, c.log_scale_floor, c.log_scale_alpha);
                qt.iter_mut().for_each(|x| *x *= ta);
                rt.iter_mut().for_each(|x| *x *= ta);
            }
            if taps.is_some() {
                k_tap.extend_from_slice(&k);
                v_tap.extend_from_slice(&v);
            }
            if self.kv_f16 {
                k.iter_mut().for_each(|x| *x = f16r(*x));
                v.iter_mut().for_each(|x| *x = f16r(*x));
            }
            kv.k.extend_from_slice(&k);
            kv.v.extend_from_slice(&v);
            kv.pos.push(pos);
        }

        // Every token's K/V is in the cache now; causality comes from the positions.
        let extent = if swa { c.n_swa } else { c.rel_extent };
        let window = swa.then_some(c.n_swa);
        let kv_ro: &SlotKv = kv;
        let mut o = vec![0f32; m * qd];
        o.par_chunks_mut(qd).enumerate().for_each(|(t, ot)| {
            let pos = p0 + t;
            let rt = &r[t * rl * nh..(t + 1) * rl * nh];
            let bias = |h: usize, i: usize| {
                rel_bias(&l.attn_rel_bias, &rt[h * rl..(h + 1) * rl], pos as isize - kv_ro.pos[i] as isize, extent)
            };
            let a = attend(&q[t * qd..(t + 1) * qd], kv_ro, &bias, &sink[t * nh..(t + 1) * nh], nh, nkv, hd, window, pos);
            let gt = &gate[t * qd..(t + 1) * qd];
            for ((ov, av), gv) in ot.iter_mut().zip(&a).zip(gt) {
                *ov = av * sigmoid(*gv);
            }
        });

        let a = mm(l.attn_output, &o, m);
        let mut out = Vec::with_capacity(m * e);
        for t in 0..m {
            out.extend(convolve_step(&a[t * e..(t + 1) * e], &l.attn_post_conv, None, hd, conv_region(conv, conv_off_attn(c), e)));
        }

        if let Some(tp) = taps {
            tp.insert(key(tap::ATTN_Q, slot), q);
            tp.insert(key(tap::ATTN_K, slot), k_tap);
            tp.insert(key(tap::ATTN_V, slot), v_tap);
            tp.insert(key(tap::ATTN_REL, slot), r);
            tp.insert(key(tap::ATTN_SINK, slot), sink);
            tp.insert(key(tap::ATTN_GATED, slot), o);
            tp.insert(key(tap::ATTN_OUT, slot), out.clone());
        }
        out
    }
}
