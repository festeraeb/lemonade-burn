//! The draft model that comes with Muse Glimmer 1.5 (`dflash` with a selector): five layers that fill in a block of masked tokens at once. What
//! they know of the text is, for every token before the block, the input of five layers of the big model. The big model then checks the tokens in one
//! pass: a wrong one costs time and does not get into the reply.
//!
//! This file is the CPU reference and the selector; the card side is `flash_dev.rs`. Steps, names and order follow llama.cpp (MIT):
//! `src/models/dflash.cpp`, `src/models/dflash2.cpp`, and the walk in `common/speculative.cpp`.

use crate::math::{norm_heads, norm_row, rope, rope_table, silu, softmax};
use crate::Model;
use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgmlType, GgufSet, QuantMat};
use lb_inkling2::mm;
use lb_inkling2::weights::{qmat, vecf};
use rayon::prelude::*;

const ARCH: &str = "dflash";
/// Tokens a value of the convolution reaches back, itself counted; the kernels are written for it.
pub const TAPS: usize = 2;
/// Channels that share a convolution weight made from the text; the kernels are written for it.
pub const CHANNELS: usize = 16;

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_base: f32,
    /// positions a token looks back, itself counted
    pub window: usize,
    /// the longest block it was trained on, the known token included
    pub block: usize,
    /// width of the selector, and how many tokens a place it looks at
    pub rank: usize,
    pub top_k: usize,
    /// the layers of the big model whose inputs it reads, in this order
    pub layers: Vec<usize>,
    /// the token that stands for "not known yet"
    pub mask: u32,
}

impl Config {
    pub fn from_gguf(g: &GgufSet) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != ARCH {
            bail!("architecture {arch:?}, a draft model has {ARCH}");
        }
        let u = |k: &str| g.meta_u64(&format!("{ARCH}.{k}")).map(|v| v as usize).ok_or_else(|| anyhow!("missing {ARCH}.{k}"));
        let f = |k: &str| g.meta_f64(&format!("{ARCH}.{k}")).map(|v| v as f32).ok_or_else(|| anyhow!("missing {ARCH}.{k}"));
        let c = Config {
            n_layer: u("block_count")?,
            n_embd: u("embedding_length")?,
            n_ff: u("feed_forward_length")?,
            n_head: u("attention.head_count")?,
            n_head_kv: u("attention.head_count_kv")?,
            head_dim: u("attention.key_length")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            rope_base: f("rope.freq_base")?,
            window: u("attention.sliding_window")?,
            block: u("block_size")?,
            rank: u("selector_rank")?,
            top_k: u("selector_top_k")?,
            layers: g.meta_u64_array(&format!("{ARCH}.target_layers")).ok_or_else(|| anyhow!("missing {ARCH}.target_layers"))?.iter().map(|&v| v as usize).collect(),
            mask: g.meta_u64("tokenizer.ggml.mask_token_id").ok_or_else(|| anyhow!("missing tokenizer.ggml.mask_token_id"))? as u32,
        };
        if (u("conv_kernel_size")?, u("conv_group_size")?) != (TAPS, CHANNELS) {
            bail!("convolutions over {} tokens and {} channels, this decoder has {TAPS} and {CHANNELS}", u("conv_kernel_size")?, u("conv_group_size")?);
        }
        if c.layers.is_empty() || c.layers.windows(2).any(|w| w[0] >= w[1]) || c.block < 2 || c.top_k == 0 || c.n_head % c.n_head_kv != 0 || c.n_embd % CHANNELS != 0 {
            bail!("this decoder does not run such a draft model: {c:?}");
        }
        Ok(c)
    }

    /// Values a token of the big model gives: one row a layer read.
    pub fn width(&self) -> usize {
        self.layers.len() * self.n_embd
    }

    /// Convolution weights a token: two sides (before and after a block of the layer), two tokens, a weight for 16 channels.
    pub fn dyn_width(&self) -> usize {
        2 * TAPS * self.n_embd / CHANNELS
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

pub struct Layer<'a> {
    pub attn_norm: Vec<f32>,
    /// `[side][tap][n_embd]`
    pub attn_base: Vec<f32>,
    pub attn_conv: QuantMat<'a>,
    /// Queries and keys with their rows, and the weights of their norms, in the order [`paired`] gives them.
    pub q: Paired,
    pub k: Paired,
    pub v: QuantMat<'a>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub o: QuantMat<'a>,
    pub ffn_norm: Vec<f32>,
    pub ffn_base: Vec<f32>,
    pub ffn_conv: QuantMat<'a>,
    pub ffn_gate: QuantMat<'a>,
    pub ffn_up: QuantMat<'a>,
    pub ffn_down: QuantMat<'a>,
}

/// This model turns the halves of a head against each other, value `i` with `i + head_dim / 2` (ggml's `GGML_ROPE_TYPE_NEOX`), the big one
/// neighbours. With the rows of the queries and keys, `w` values each, in this order the pairs are neighbours here too; a product of the two does
/// not notice, as both are in the same order.
pub fn paired<T: Copy>(x: &[T], head_dim: usize, w: usize) -> Vec<T> {
    let mut y = Vec::with_capacity(x.len());
    for head in x.chunks_exact(head_dim * w) {
        let (a, b) = head.split_at(head_dim / 2 * w);
        for (a, b) in a.chunks_exact(w).zip(b.chunks_exact(w)) {
            y.extend_from_slice(a);
            y.extend_from_slice(b);
        }
    }
    y
}

/// A matrix with its rows in the order [`paired`] gives them.
pub struct Paired {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    bytes: Vec<u8>,
}

impl Paired {
    fn new(m: &QuantMat<'_>, head_dim: usize) -> Self {
        Paired { ty: m.ty, rows: m.rows, cols: m.cols, bytes: paired(m.bytes, head_dim, m.row_bytes()) }
    }
    pub fn mat(&self) -> QuantMat<'_> {
        QuantMat::new(self.ty, self.rows, self.cols, &self.bytes)
    }
}

pub struct Flash<'a> {
    pub cfg: Config,
    /// `[n_embd][layers read * n_embd]`
    pub fc: QuantMat<'a>,
    pub enc_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<Layer<'a>>,
    /// `[rank][n_embd]`
    hidden: Vec<f32>,
    /// `[n_vocab][rank]`: a token as the one before, and as the one after
    before: QuantMat<'a>,
    after: QuantMat<'a>,
}

/// Keys and values of the tokens before the block, `[token][kv_dim]` a layer.
pub struct Cache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    kvd: usize,
}

impl Cache {
    pub fn new(c: &Config) -> Self {
        Cache { k: vec![Vec::new(); c.n_layer], v: vec![Vec::new(); c.n_layer], kvd: c.kv_dim() }
    }
    pub fn len(&self) -> usize {
        self.k[0].len() / self.kvd
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn truncate(&mut self, n: usize) {
        self.k.iter_mut().chain(&mut self.v).for_each(|r| r.truncate(n * self.kvd));
    }
}

/// `y[t][c] = sum over tap of (base[side][tap][c] + dy[t][side][tap][c / 16]) * x[t - tap][c]`; before the block there is nothing.
pub fn conv(x: &[f32], dy: &[f32], base: &[f32], side: usize, e: usize) -> Vec<f32> {
    let groups = e / CHANNELS;
    let mut y = vec![0f32; x.len()];
    for (t, row) in y.chunks_exact_mut(e).enumerate() {
        for tap in 0..TAPS.min(t + 1) {
            let b = &base[(side * TAPS + tap) * e..][..e];
            let d = &dy[(t * 2 * TAPS + side * TAPS + tap) * groups..][..groups];
            let from = &x[(t - tap) * e..][..e];
            for c in 0..e {
                row[c] += (b[c] + d[c / CHANNELS]) * from[c];
            }
        }
    }
    y
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(p, q)| p * q).sum();
    for (p, q) in x.zip(y) {
        for i in 0..8 {
            s[i] += p[i] * q[i];
        }
    }
    s.iter().sum::<f32>() + rest
}

/// The `k` largest of `x`: `(index, value)`, in no order.
pub fn top(x: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut best: Vec<(u32, f32)> = x.iter().take(k).enumerate().map(|(i, &v)| (i as u32, v)).collect();
    let least = |b: &[(u32, f32)]| b.iter().enumerate().fold(0, |m, (i, v)| if v.1 < b[m].1 { i } else { m });
    let mut at = least(&best);
    for (i, &v) in x.iter().enumerate().skip(k) {
        if v > best[at].1 {
            best[at] = (i as u32, v);
            at = least(&best);
        }
    }
    best
}

impl<'a> Flash<'a> {
    /// `target`: the model it was made for, whose word lists it shares.
    pub fn load(g: &'a GgufSet, target: &crate::Config) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let (e, ff, hd) = (cfg.n_embd, cfg.n_ff, cfg.head_dim);
        let (qd, kvd, dw) = (cfg.n_head * hd, cfg.kv_dim(), cfg.dyn_width());
        if e != target.n_embd || cfg.layers.iter().any(|&l| l >= target.n_layer) || cfg.mask as usize >= target.n_vocab {
            bail!("a draft model of width {e} for layers {:?} does not belong to a model of width {} with {} layers", cfg.layers, target.n_embd, target.n_layer);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}.weight");
            let b = |s: &str| vecf(g, &format!("blk.{il}.{s}"), &[e, TAPS, 2]);
            layers.push(Layer {
                attn_norm: vecf(g, &p("attn_norm"), &[e])?,
                attn_base: b("attn_conv_base")?,
                attn_conv: qmat(g, &p("attn_conv_proj"), &[e, dw])?,
                q: Paired::new(&qmat(g, &p("attn_q"), &[e, qd])?, hd),
                k: Paired::new(&qmat(g, &p("attn_k"), &[e, kvd])?, hd),
                v: qmat(g, &p("attn_v"), &[e, kvd])?,
                q_norm: paired(&vecf(g, &p("attn_q_norm"), &[hd])?, hd, 1),
                k_norm: paired(&vecf(g, &p("attn_k_norm"), &[hd])?, hd, 1),
                o: qmat(g, &p("attn_output"), &[qd, e])?,
                ffn_norm: vecf(g, &p("ffn_norm"), &[e])?,
                ffn_base: b("ffn_conv_base")?,
                ffn_conv: qmat(g, &p("ffn_conv_proj"), &[e, dw])?,
                ffn_gate: qmat(g, &p("ffn_gate"), &[e, ff])?,
                ffn_up: qmat(g, &p("ffn_up"), &[e, ff])?,
                ffn_down: qmat(g, &p("ffn_down"), &[ff, e])?,
            });
        }
        Ok(Flash {
            fc: qmat(g, "fc.weight", &[cfg.width(), e])?,
            enc_norm: vecf(g, "enc.output_norm.weight", &[e])?,
            output_norm: vecf(g, "output_norm.weight", &[e])?,
            layers,
            hidden: vecf(g, "selector_hidden.weight", &[e, cfg.rank])?,
            before: qmat(g, "selector_predecessor.weight", &[cfg.rank, target.n_vocab])?,
            after: qmat(g, "selector_successor.weight", &[cfg.rank, target.n_vocab])?,
            cfg,
        })
    }

    /// The rows of a block: the token that is known, then `n` masks; the big model's embedding as the file has it, without a norm.
    pub fn block_rows(&self, target: &Model<'_>, known: u32, n: usize) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let mut x = vec![0f32; (n + 1) * e];
        target.token_embd.dequant_row(known as usize, &mut x[..e]);
        if n > 0 {
            target.token_embd.dequant_row(self.cfg.mask as usize, &mut x[e..2 * e]);
            for t in 2..=n {
                x.copy_within(e..2 * e, t * e);
            }
        }
        x
    }

    /// What the big model's layers say of `m` tokens, `feats[m][width]`, as one row each.
    pub fn context(&self, feats: &[f32], m: usize) -> Vec<f32> {
        let mut y = mm(self.fc, feats, m);
        y.chunks_exact_mut(self.cfg.n_embd).for_each(|r| norm_row(r, &self.enc_norm, self.cfg.eps));
        y
    }

    /// Norm and rotation of the heads of rows of `width`, the first at position `pos`.
    fn turn(&self, x: &mut [f32], w: &[f32], width: usize, pos: usize) {
        let hd = self.cfg.head_dim;
        x.par_chunks_exact_mut(width).enumerate().for_each(|(t, r)| {
            norm_heads(r, w, self.cfg.eps);
            rope(r, hd, &rope_table(pos + t, hd, self.cfg.rope_base));
        });
    }

    /// Keys and values of the tokens after those in `cache`, from their [`context`](Self::context) rows.
    pub fn inject(&self, ctx: &[f32], cache: &mut Cache) {
        let (m, pos, kvd) = (ctx.len() / self.cfg.n_embd, cache.len(), self.cfg.kv_dim());
        for (il, l) in self.layers.iter().enumerate() {
            let mut k = mm(l.k.mat(), ctx, m);
            self.turn(&mut k, &l.k_norm, kvd, pos);
            cache.k[il].extend(k);
            cache.v[il].extend(mm(l.v, ctx, m));
        }
    }

    /// One pass over the block `x` ([`block_rows`](Self::block_rows)), which stands right after the tokens in `cache`: the rows for the output
    /// matrix. `see(step, layer, rows)` is shown the steps.
    pub fn block(&self, mut x: Vec<f32>, cache: &Cache, see: &mut dyn FnMut(&'static str, usize, &[f32])) -> Vec<f32> {
        let c = &self.cfg;
        let (e, hd, kvd, qd) = (c.n_embd, c.head_dim, c.kv_dim(), c.n_head * c.head_dim);
        let (m, pos) = (x.len() / e, cache.len());
        let normed = |x: &[f32], w: &[f32]| {
            let mut y = x.to_vec();
            y.chunks_exact_mut(e).for_each(|r| norm_row(r, w, c.eps));
            y
        };
        let add = |x: &mut [f32], y: &[f32]| x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
        for (il, l) in self.layers.iter().enumerate() {
            let a = normed(&x, &l.attn_norm);
            let dy = mm(l.attn_conv, &a, m);
            let a = conv(&a, &dy, &l.attn_base, 0, e);
            see("attn_conv_in", il, &a);
            let (mut q, mut k, v) = (mm(l.q.mat(), &a, m), mm(l.k.mat(), &a, m), mm(l.v, &a, m));
            self.turn(&mut q, &l.q_norm, qd, pos);
            self.turn(&mut k, &l.k_norm, kvd, pos);
            let (keys, vals) = ([&cache.k[il][..], &k].concat(), [&cache.v[il][..], &v].concat());
            let read: Vec<f32> = (0..m).into_par_iter().flat_map_iter(|t| self.attend(&q[t * qd..(t + 1) * qd], &keys, &vals, pos + t, pos + m)).collect();
            debug_assert_eq!(read.len(), m * c.n_head * hd);
            see("attn_read", il, &read);
            add(&mut x, &conv(&mm(l.o, &read, m), &dy, &l.attn_base, 1, e));
            see("ffn_inp", il, &x);
            let a = normed(&x, &l.ffn_norm);
            let dy = mm(l.ffn_conv, &a, m);
            let a = conv(&a, &dy, &l.ffn_base, 0, e);
            let (g, u) = (mm(l.ffn_gate, &a, m), mm(l.ffn_up, &a, m));
            let h: Vec<f32> = g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect();
            add(&mut x, &conv(&mm(l.ffn_down, &h, m), &dy, &l.ffn_base, 1, e));
            see("l_out", il, &x);
        }
        normed(&x, &self.output_norm)
    }

    /// `math::attend` where a token also sees the ones after it: `q` stands at `at`, the keys at `0 .. end`.
    fn attend(&self, q: &[f32], k: &[f32], v: &[f32], at: usize, end: usize) -> Vec<f32> {
        let c = &self.cfg;
        let (hd, kvd, group) = (c.head_dim, c.kv_dim(), c.n_head / c.n_head_kv);
        let lo = (at + 1).saturating_sub(c.window);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut out = vec![0f32; c.n_head * hd];
        for (h, o) in out.chunks_exact_mut(hd).enumerate() {
            let (qh, kvh) = (&q[h * hd..(h + 1) * hd], h / group * hd);
            let mut p: Vec<f32> = (lo..end).map(|i| scale * dot(qh, &k[i * kvd + kvh..][..hd])).collect();
            softmax(&mut p);
            for (w, i) in p.iter().zip(lo..end) {
                o.iter_mut().zip(&v[i * kvd + kvh..][..hd]).for_each(|(o, v)| *o += w * v);
            }
        }
        out
    }

    /// The words for the masks of a block, and how sure of each the selector is. `rows[n][n_embd]` = the masks' rows for the output matrix,
    /// `logits[n][n_vocab]` = the output matrix times them, as it stands. For each place the 16 largest logits are taken; how well a word follows the
    /// one before it is added, and the best word is taken place by place.
    pub fn select(&self, known: u32, rows: &[f32], logits: &[f32]) -> Vec<(u32, f32)> {
        let (e, r, k) = (self.cfg.n_embd, self.cfg.rank, self.cfg.top_k);
        let n = rows.len() / e;
        let nv = logits.len() / n.max(1);
        let places: Vec<(Vec<(u32, f32)>, Vec<f32>)> = (0..n)
            .into_par_iter()
            .map(|t| {
                let h = &rows[t * e..(t + 1) * e];
                let gate: Vec<f32> = self.hidden.chunks_exact(e).map(|w| dot(w, h)).collect();
                let cand = top(&logits[t * nv..(t + 1) * nv], k);
                // each word's row times the gate, so that only the word before it is still missing
                let mut next = vec![0f32; cand.len() * r];
                for (row, c) in next.chunks_exact_mut(r).zip(&cand) {
                    self.after.dequant_row(c.0 as usize, row);
                    row.iter_mut().zip(&gate).for_each(|(a, g)| *a *= g);
                }
                (cand, next)
            })
            .collect();
        let (mut last, mut before) = (known, vec![0f32; r]);
        places
            .iter()
            .map(|(cand, next)| {
                self.before.dequant_row(last as usize, &mut before);
                let score: Vec<f32> = cand.iter().zip(next.chunks_exact(r)).map(|(c, w)| c.1 + dot(w, &before)).collect();
                let best = (0..score.len()).fold(0, |b, i| if score[i] > score[b] { i } else { b });
                let sum: f32 = score.iter().map(|s| (s - score[best]).exp()).sum();
                last = cand[best].0;
                (last, 1.0 / sum)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_are_found_wherever_they_stand() {
        let x: Vec<f32> = (0..1000).map(|i| ((i * 7919) % 1009) as f32).collect();
        let mut t = top(&x, 16);
        t.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut all: Vec<(u32, f32)> = x.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        assert_eq!(t, all[..16]);
    }

    #[test]
    fn halves_turned_against_each_other_are_neighbours_turned_after_the_change_of_order() {
        let (hd, pos) = (8, 5);
        let x: Vec<f32> = (0..2 * hd).map(|i| (i * i) as f32 - 7.0).collect();
        let table = rope_table(pos, hd, 10000.0);
        // the definition of the other kind of turn, value by value
        let mut want = x.clone();
        for h in 0..2 {
            for (i, (c, s)) in table.iter().enumerate() {
                let (a, b) = (h * hd + i, h * hd + i + hd / 2);
                (want[a], want[b]) = (x[a] * c - x[b] * s, x[a] * s + x[b] * c);
            }
        }
        let mut got = paired(&x, hd, 1);
        rope(&mut got, hd, &table);
        assert_eq!(got, paired(&want, hd, 1));
        assert_eq!(paired(&[0, 1, 2, 3, 4, 5, 6, 7], 4, 2), [0, 1, 4, 5, 2, 3, 6, 7]);
    }

    #[test]
    fn a_convolution_reads_the_token_before_and_nothing_before_the_first() {
        // 16 channels = one group, three tokens; tap 0 weighs 2 + dy, tap 1 weighs 10 + dy on side 1, and side 0 is all zero
        let e = 16;
        let x: Vec<f32> = (0..3 * e).map(|i| (i / e + 1) as f32).collect();
        let mut base = vec![0f32; 4 * e];
        base[2 * e..3 * e].fill(2.0);
        base[3 * e..].fill(10.0);
        // dy[t][side][tap]
        let dy = vec![0.0, 0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -10.0];
        let y = conv(&x, &dy, &base, 1, e);
        assert_eq!((y[0], y[e], y[2 * e]), (3.0, 2.0 * 2.0 + 10.0, 2.0 * 3.0));
        assert!(conv(&x, &dy, &base, 0, e).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn a_dot_product_counts_every_number() {
        let a: Vec<f32> = (0..19).map(|i| i as f32).collect();
        assert_eq!(dot(&a, &a), (0..19).map(|i| (i * i) as f32).sum::<f32>());
    }
}
