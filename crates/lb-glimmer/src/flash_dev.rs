//! The draft model on the card that has the output matrix. `flash.rs` is the yardstick (`glimmer-gpu flash`). Its keys and values are kept for
//! every position, like those of the big model: a conversation can be cut back anywhere.

use crate::dev::{column_blocks, stacked, Mul, DOWN, LONG, R};
use crate::flash::{Config, Flash, CHANNELS};
use crate::math::rope_table;
use crate::Model;
use lb_gguf::QuantMat;
use lb_q4_gpu::glimmer_ops::{list_bytes, part_len, Proj, HD};
use lb_q4_gpu::halves::{self, HalfMat};
use lb_q4_gpu::iq::IqMat;
use lb_q4_gpu::nibbles::Job;
use lb_q4_gpu::store::first_bytes;
use lb_q4_gpu::{Gpu, Handle};
use rayon::prelude::*;

/// Sees every step of a block: its name, the layer, the rows. For checks: each call reads the card back.
pub type See<'t> = &'t mut dyn FnMut(&'static str, usize, Vec<f32>);

/// The convolutions' weights are floats in the file.
enum Floats {
    Half(HalfMat),
    AsStored(IqMat),
}

impl Floats {
    fn upload(g: &Gpu, w: &QuantMat<'_>) -> R<Self> {
        if !halves::fits(g, w.cols) {
            return stacked(g, &[w]).map(Floats::AsStored);
        }
        let mut all = vec![0f32; w.rows * w.cols];
        all.par_chunks_exact_mut(w.cols).enumerate().for_each(|(r, row)| w.dequant_row(r, row));
        HalfMat::upload(g, w.rows, w.cols, &all).map(Floats::Half)
    }

    /// `m` rows, one after the other.
    fn mul(&self, by: &Mul<'_>, m: usize, x: &Handle, out: &Handle) {
        match self {
            Floats::Half(w) => halves::mul(by.gpu, w, &Job { x, x_len: m * w.cols, x_off: 0, x_stride: w.cols, out, out_len: m * w.rows, o_off: 0, o_stride: w.rows, toks: m, parts: 1, part_bytes: 0 }),
            Floats::AsStored(w) => by.mul(w, m, (x, m * w.cols, 0, w.cols), (out, m * w.rows, 0, w.rows)),
        }
    }
}

struct DevLayer {
    attn_norm: Handle,
    attn_base: Handle,
    attn_conv: Floats,
    /// `[q; k; v]`
    qkv: IqMat,
    /// `[q_norm | k_norm]`
    qk_norm: Handle,
    o: IqMat,
    ffn_norm: Handle,
    ffn_base: Handle,
    ffn_conv: Floats,
    /// `[gate; up]`
    gu: IqMat,
    /// the first of [`DOWN`] column blocks
    down: IqMat,
    k: Handle,
    v: Handle,
}

pub struct DevFlash<'m> {
    pub host: &'m Flash<'m>,
    layers: Vec<DevLayer>,
    /// the first of its blocks of columns, one for each layer read
    fc: IqMat,
    enc_norm: Handle,
    output_norm: Handle,
    /// `[n_ctx][64][cos, sin]`
    rope: Handle,
    n_ctx: usize,
    /// `[batch][layers read][n_embd]`, `[batch][n_embd]`, `[batch][keys and values]`
    c: Handle,
    ctx: Handle,
    kv: Handle,
    // of a block of up to [`LONG`] tokens
    x: Handle,
    a: Handle,
    b: Handle,
    dy: Handle,
    p: Handle,
    h: Handle,
    gu: Handle,
    /// work space of the attention, floats
    part: (Handle, usize),
    /// the feed-forward values are multiplied by this before the down projection, as in the big model
    shrink: f32,
}

/// Bytes the draft model takes on a card.
pub fn bytes(f: &Flash<'_>, batch: usize, n_ctx: usize) -> usize {
    let c = &f.cfg;
    let layers: usize = f.layers.iter().map(|l| [&l.attn_conv, &l.q.mat(), &l.k.mat(), &l.v, &l.o, &l.ffn_conv, &l.ffn_gate, &l.ffn_up, &l.ffn_down].iter().map(|w| w.bytes.len()).sum::<usize>() + 2 * list_bytes(c.n_head_kv, n_ctx)).sum();
    // every batch's rows twice more in half precision while they are multiplied
    let work = batch * (c.width() / 2 + c.width() + c.n_embd + 2 * c.kv_dim()) + LONG * (3 * c.n_embd + c.dyn_width() + 3 * c.n_ff + c.n_head * HD + 2 * c.kv_dim());
    layers + f.fc.bytes.len() + 4 * (work + part_floats(c, n_ctx)) + 4 * n_ctx * HD
}

/// Work space for the attention of a whole block at the same time.
fn part_floats(c: &Config, n_ctx: usize) -> usize {
    LONG * part_len(c.n_head_kv, c.n_head / c.n_head_kv, (c.window + LONG).min(n_ctx))
}

impl<'m> DevFlash<'m> {
    pub fn new(host: &'m Flash<'m>, g: &Gpu, n_ctx: usize, batch: usize) -> R<Self> {
        let c = &host.cfg;
        if c.head_dim != HD || c.n_embd % 512 != 0 || c.n_ff % (DOWN * 256) != 0 {
            return Err(format!("the card kernels do not run this draft model: {c:?}"));
        }
        let mut layers = Vec::with_capacity(c.n_layer);
        for l in &host.layers {
            let mut down = IqMat::upload(g, l.ffn_down.ty, DOWN * l.ffn_down.rows, l.ffn_down.cols / DOWN, &column_blocks(&l.ffn_down, DOWN)?)?;
            down.rows = l.ffn_down.rows;
            layers.push(DevLayer {
                attn_norm: g.upload_f32(&l.attn_norm),
                attn_base: g.upload_f32(&l.attn_base),
                attn_conv: Floats::upload(g, &l.attn_conv)?,
                qkv: stacked(g, &[&l.q.mat(), &l.k.mat(), &l.v])?,
                qk_norm: g.upload_f32(&[&l.q_norm[..], &l.k_norm[..]].concat()),
                o: stacked(g, &[&l.o])?,
                ffn_norm: g.upload_f32(&l.ffn_norm),
                ffn_base: g.upload_f32(&l.ffn_base),
                ffn_conv: Floats::upload(g, &l.ffn_conv)?,
                gu: stacked(g, &[&l.ffn_gate, &l.ffn_up])?,
                down,
                k: g.alloc(list_bytes(c.n_head_kv, n_ctx)),
                v: g.alloc(list_bytes(c.n_head_kv, n_ctx)),
            });
            g.sync()?;
        }
        let rope: Vec<f32> = (0..n_ctx).into_par_iter().flat_map_iter(|p| rope_table(p, HD, c.rope_base).into_iter().flat_map(|(c, s)| [c, s])).collect();
        let z = |n: usize| g.alloc(4 * n);
        let (e, q) = (c.n_embd, c.n_head * HD);
        let read = c.layers.len();
        let mut fc = IqMat::upload(g, host.fc.ty, read * e, e, &column_blocks(&host.fc, read)?)?;
        fc.rows = e;
        let d = DevFlash {
            fc,
            enc_norm: g.upload_f32(&host.enc_norm),
            output_norm: g.upload_f32(&host.output_norm),
            rope: g.upload_f32(&rope),
            n_ctx,
            c: z(batch * c.width()),
            ctx: z(batch * e),
            kv: z(batch * 2 * c.kv_dim()),
            x: z(LONG * e),
            a: z(LONG * e),
            b: z(LONG * e),
            dy: z(LONG * c.dyn_width()),
            p: z(LONG * (q + 2 * c.kv_dim())),
            h: z(LONG * c.n_ff.max(q)),
            gu: z(LONG * (2 * c.n_ff).max(DOWN * e)),
            part: (z(part_floats(c, n_ctx)), part_floats(c, n_ctx)),
            shrink: 1.0 / 16.0,
            layers,
            host,
        };
        g.sync()?;
        Ok(d)
    }

    /// Keys and values of the `m` tokens at the positions from `pos` on, from what the big model's layers had as input: `feats[m][width]`.
    pub(crate) fn inject(&self, mul: &Mul<'_>, feats: &Handle, pos: usize, m: usize) {
        let (g, c) = (mul.gpu, &self.host.cfg);
        let (e, w, kv) = (c.n_embd, c.width(), Proj { nh: 0, nkv: c.n_head_kv, gated: false });
        // a product a layer read, added up in the norm: rows of 33,280 are more than the product for few tokens is fast with
        let (fc, read) = (&self.fc, c.layers.len());
        for b in 0..read {
            let part = IqMat { w: fc.w.clone(), w_words: fc.w_words, kind: fc.kind, rows: e, cols: e, row_bytes: fc.row_bytes, w_off: b * e * fc.row_bytes };
            mul.mul(&part, m, (feats, m * w, b * e, w), (&self.c, m * w, b * e, w));
        }
        g.gl_norm(&self.c, read, &self.enc_norm, &self.ctx, m, e, c.eps);
        for l in &self.layers {
            let q = c.n_head * HD;
            let part = IqMat { w: l.qkv.w.clone(), w_words: l.qkv.w_words, kind: l.qkv.kind, rows: kv.width(), cols: e, row_bytes: l.qkv.row_bytes, w_off: q * l.qkv.row_bytes };
            mul.mul(&part, m, (&self.ctx, m * e, 0, e), (&self.kv, m * kv.width(), 0, kv.width()));
            g.gl_qk(&self.kv, kv, &l.qk_norm, &self.rope, self.n_ctx, &l.k, &l.v, (pos, m, self.n_ctx), c.eps, true);
        }
    }

    /// The rows of the context, for checks.
    pub fn context(&self, g: &Gpu, m: usize) -> R<Vec<f32>> {
        g.read_all(vec![(self.ctx.clone(), m * self.host.cfg.n_embd)]).map(|mut v| v.remove(0))
    }

    /// The words for `n` masks after the token `known`, which stands at `pos`, and how sure the selector is of each. `out`: the output matrix;
    /// `logits`: room for [`LONG`] rows of them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn draft(&self, mul: &Mul<'_>, target: &Model<'_>, out: &IqMat, logits: &Handle, known: u32, pos: usize, n: usize, see: Option<See<'_>>) -> R<Vec<(u32, f32)>> {
        let (g, c) = (mul.gpu, &self.host.cfg);
        let (e, m) = (c.n_embd, n + 1);
        if n == 0 || m > LONG.min(c.block) || pos + m > self.n_ctx {
            return Err(format!("{n} drafts at position {pos}: a block has at most {}, the context {}", LONG.min(c.block), self.n_ctx));
        }
        let nv = target.cfg.n_vocab;
        g.write_f32_owned(&self.x, self.host.block_rows(target, known, n));
        let rows = self.block(mul, m, pos, see)?;
        // the known token's own row predicts nothing
        mul.mul(out, n, (rows, m * e, e, e), (logits, LONG * nv, 0, nv));
        let mut v = g.read_all(vec![(rows.clone(), m * e), (first_bytes(logits.clone(), 4 * n * nv), n * nv)])?;
        let l = v.pop().unwrap_or_default();
        Ok(self.host.select(known, &v[0][e..], &l[..n * nv]))
    }

    /// The layers over the `m` rows in `x`; the rows for the output matrix.
    fn block(&self, mul: &Mul<'_>, m: usize, pos: usize, mut see: Option<See<'_>>) -> R<&Handle> {
        let (g, c) = (mul.gpu, &self.host.cfg);
        let (e, f, dw) = (c.n_embd, c.n_ff, c.dyn_width());
        debug_assert_eq!(dw, e * 4 / CHANNELS);
        let pj = Proj { nh: c.n_head, nkv: c.n_head_kv, gated: false };
        let at = (pos, m, self.n_ctx);
        let mut show = |name: &'static str, il: usize, h: &Handle, n: usize| -> R<()> {
            if let Some(s) = see.as_mut() {
                s(name, il, g.read_all(vec![(h.clone(), n)])?.remove(0));
            }
            Ok(())
        };
        for (il, l) in self.layers.iter().enumerate() {
            g.q4_rms_rows_b(&self.x, &l.attn_norm, &self.a, m, e, e, e, 1, c.eps);
            l.attn_conv.mul(mul, m, &self.a, &self.dy);
            g.gl_conv(&self.a, 1, &self.dy, &l.attn_base, 0, &self.b, false, m, e, 1.0);
            show("attn_conv_in", il, &self.b, m * e)?;
            mul.mul(&l.qkv, m, (&self.b, m * e, 0, e), (&self.p, m * pj.width(), 0, pj.width()));
            g.gl_qk(&self.p, pj, &l.qk_norm, &self.rope, self.n_ctx, &l.k, &l.v, at, c.eps, true);
            g.gl_attend_block(&self.p, pj, &l.k, &l.v, &self.part.0, self.part.1, &self.h, at, c.window);
            show("attn_read", il, &self.h, m * pj.q())?;
            mul.mul(&l.o, m, (&self.h, m * pj.q(), 0, pj.q()), (&self.gu, m * e, 0, e));
            g.gl_conv(&self.gu, 1, &self.dy, &l.attn_base, 1, &self.x, true, m, e, 1.0);
            show("ffn_inp", il, &self.x, m * e)?;
            g.q4_rms_rows_b(&self.x, &l.ffn_norm, &self.a, m, e, e, e, 1, c.eps);
            l.ffn_conv.mul(mul, m, &self.a, &self.dy);
            g.gl_conv(&self.a, 1, &self.dy, &l.ffn_base, 0, &self.b, false, m, e, 1.0);
            mul.mul(&l.gu, m, (&self.b, m * e, 0, e), (&self.gu, 2 * m * f, 0, 2 * f));
            g.gl_glu(&self.gu, &self.h, m, f, self.shrink);
            let parts = mul.down(&l.down, m, (&self.h, f), (&self.gu, e));
            g.gl_conv(&self.gu, parts, &self.dy, &l.ffn_base, 1, &self.x, true, m, e, 1.0 / self.shrink);
            show("l_out", il, &self.x, m * e)?;
        }
        g.q4_rms_rows_b(&self.x, &self.output_norm, &self.a, m, e, e, e, 1, c.eps);
        Ok(&self.a)
    }
}
