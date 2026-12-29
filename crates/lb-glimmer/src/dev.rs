//! The forward pass on CUDA cards. A [`Stage`] is a card with a range of layers; [`Pipe`] is the model over one or more of them. While a prompt is
//! read the cards work at the same time, each on its own batch; while writing they take turns. The hidden rows cross through the host.
//!
//! `model.rs` is the yardstick, step by step (`glimmer-gpu steps`). There is no ggml activation rounding here: compare with `LB_INK_ACT_EMU=0`.
//! Keys and values are stored as f16, as llama.cpp's cache has them (`LB_GLIMMER_KV_F16=1`, the CPU crate's default).
//!
//! Keys and values of ALL positions stay on the cards, also on the sliding-window layers: a conversation can be cut back to any earlier token
//! ([`Pipe::truncate`]), which costs nothing.

use crate::config::POST_NORM_EPS;
use crate::flash::Flash;
use crate::flash_dev::{self, DevFlash};
use crate::math::{rms_row, rope_table, softcap};
use crate::{tap, Model};
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::glimmer_ops::{list_bytes, part_len, score_bound, Proj, GROUP, HD, MAX_BOUND};
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::iqgemm::iq_gemm;
use lb_q4_gpu::store::first_bytes;
use lb_q4_gpu::{nibbles, Gpu, Handle, SideStream};
use rayon::prelude::*;
use std::ops::Range;
use std::time::Instant;

pub type R<T> = Result<T, String>;
/// What goes from a card to the next: the hidden rows, and what the draft model needs of the layers so far.
pub type Hidden = (Vec<f32>, Vec<f32>);

/// Tokens of a prompt that go through a card together, unless `LB_GLIMMER_BATCH` says otherwise.
pub const BATCH: usize = 512;
/// Column blocks the down projection is stored in. One row of it has 19,968 weights; the fast one-token kernels take 8,192.
pub(crate) const DOWN: usize = 3;
/// So many tokens go through the kernels for writing; a batch of more goes through those for reading a prompt.
pub const FEW: usize = 4;
/// The longest pass over drafts: the smallest tile of the products for a batch, so 5 tokens cost what 16 do.
pub const LONG: usize = 16;
/// Tokens whose attention over the whole context has its work space at the same time.
const PART_TOKENS: usize = 4;
/// Bytes a card keeps free beside what is counted: the CUDA context, compiled kernels, the pool's rounding.
const SLACK: usize = 450 << 20;

/// What the last card gives back after a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    /// nothing: more of the prompt follows
    Nothing,
    /// the greedy next token, as one number
    Best,
    /// the logits after the last token
    Last,
    /// the logits after every token
    All,
    /// the greedy next token after each of at most [`LONG`] tokens
    Each,
}

/// Sees every step of a pass: llama.cpp's name, the layer, the rows. For checks only: each call reads the card back.
pub type Tap<'t> = Option<&'t mut (dyn FnMut(&'static str, usize, Vec<f32>) + 't)>;

struct DevLayer {
    /// looks back `n_swa` positions, and rotates
    local: bool,
    attn_norm: Handle,
    /// `[q_norm | k_norm]`
    qk_norm: Handle,
    /// the four projections of the normed input under one another, [`Proj`]
    proj: IqMat,
    o: IqMat,
    attn_post: Handle,
    ffn_norm: Handle,
    /// `[ffn_gate; ffn_up]`
    gu: IqMat,
    /// the first of [`DOWN`] column blocks, each a matrix of its own, one behind the other
    down: IqMat,
    ffn_post: Handle,
    k: Handle,
    v: Handle,
}

/// The products of a card: `gpu` with the lookup tables `tab` of its kernels.
pub(crate) struct Mul<'g> {
    pub gpu: &'g Gpu,
    pub tab: &'g Handle,
    /// up to [`FEW`] tokens go through `lb_q4_gpu::nibbles`: half precision, twice as fast
    pub half_write: bool,
}

/// Where the rows of a product lie: buffer, its length, the first row, from one row to the next, in floats.
type Rows<'h> = (&'h Handle, usize, usize, usize);

impl Mul<'_> {
    /// `out[t] = w . x[t]` for `m` rows: the kernel for up to four tokens, or for a batch.
    pub fn mul(&self, w: &IqMat, m: usize, x: Rows<'_>, out: Rows<'_>) {
        let (g, tab) = (self.gpu, self.tab);
        if self.few(w, 1, 0, m, x, out) {
        } else if m <= FEW {
            iq::qmvn(g, tab, w, m, x.0, x.1, x.2, x.3, out.0, out.1, out.2, out.3);
        } else {
            iq_gemm(g, tab, w, m, x.0, x.1, x.2, x.3, out.0, out.1, out.2, out.3, 0, 1.0);
            g.tr("gemm", w.rows);
        }
    }

    /// The same for a matrix in `parts` blocks of columns, `block` bytes from one to the next, by `lb_q4_gpu::nibbles`. `false`: not its job.
    fn few(&self, w: &IqMat, parts: usize, block: usize, m: usize, (x, x_len, x_off, x_stride): Rows<'_>, (out, out_len, o_off, o_stride): Rows<'_>) -> bool {
        if !self.half_write || m > FEW {
            return false;
        }
        let j = nibbles::Job { x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, toks: m, parts, part_bytes: block };
        nibbles::pick(self.gpu, w, &j).map(|s| nibbles::launch(self.gpu, w, &j, s)).is_some()
    }

    /// The feed-forward's way down, `w` the first of [`DOWN`] blocks of columns, from `h[m][f]` to `out`: the sum of the blocks in one row of `e` a
    /// token (returns 1), or a row a block for the next step to add up (returns [`DOWN`]).
    pub fn down(&self, w: &IqMat, m: usize, (h, f): (&Handle, usize), (out, e): (&Handle, usize)) -> usize {
        let block = w.rows * w.row_bytes;
        let all = |t: usize, n: usize| self.few(w, DOWN, block, n, (h, m * f, t * f, f), (out, m * e, t * e, e));
        let whole = if m == 4 && nibbles::parts_at_once(self.gpu, 2) && !nibbles::parts_at_once(self.gpu, 3) {
            // twice two tokens: on a Tesla P100 2 x 223 us, four tokens in three launches 575
            all(0, 2) && all(2, 2)
        } else {
            nibbles::parts_at_once(self.gpu, m) && all(0, m)
        };
        if whole {
            return 1;
        }
        for b in 0..DOWN {
            let part = IqMat { w: w.w.clone(), w_words: w.w_words, kind: w.kind, rows: w.rows, cols: f / DOWN, row_bytes: w.row_bytes, w_off: b * block };
            self.mul(&part, m, (h, m * f, b * (f / DOWN), f), (out, m * DOWN * e, b * e, DOWN * e));
        }
        DOWN
    }
}

/// For the draft model: what some layers had as input, a row of `slots` pieces a token.
struct Feats {
    rows: Handle,
    slots: usize,
    /// the pieces of the cards before this one, and where they arrive
    before: usize,
    early: Handle,
    /// `(layer of this card, piece)`
    own: Vec<(usize, usize)>,
}

/// Work buffers for a batch.
struct Ws {
    x: Handle,
    /// the normed input of a block
    a: Handle,
    /// `[m][Proj::width]`
    p: Handle,
    /// what the heads read `[m][4096]`; later the gated feed-forward values `[m][n_ff]`
    h: Handle,
    /// `[m][gate | up]`, and once those are used up the outputs of `o` `[m][n_embd]` and of the down blocks `[m][DOWN][n_embd]`
    gu: Handle,
    part: Handle,
    /// `[0, 0, 1, 0, 2, 0]`: the down blocks as three "experts" of one launch
    blocks: Handle,
    logits: Handle,
}

pub struct Stage<'m, 'a> {
    host: &'m Model<'a>,
    gpu: Gpu,
    tab: Handle,
    pub range: Range<usize>,
    layers: Vec<DevLayer>,
    /// `[n_ctx][64][cos, sin]`
    rope: Handle,
    ws: Ws,
    /// the end norm and the output matrix: on the last card
    head: Option<(Handle, IqMat)>,
    n_ctx: usize,
    batch: usize,
    /// The feed-forward values are multiplied by this before the down projection (the norm after it takes it out again): f16 ends at 65,504.
    shrink: f32,
    half_write: bool,
    feats: Option<Feats>,
    /// on the last card
    flash: Option<DevFlash<'m>>,
}

/// `w` cut into `n` blocks of columns, each written out as a matrix of its own.
pub(crate) fn column_blocks(w: &QuantMat<'_>, n: usize) -> R<Vec<u8>> {
    if w.cols % (n * 256) != 0 {
        return Err(format!("{} columns do not cut into {n} blocks", w.cols));
    }
    let (rb, part) = (w.row_bytes(), w.row_bytes() / n);
    let mut out = Vec::with_capacity(w.bytes.len());
    for b in 0..n {
        for r in 0..w.rows {
            out.extend_from_slice(&w.bytes[r * rb + b * part..r * rb + (b + 1) * part]);
        }
    }
    Ok(out)
}

pub(crate) fn stacked(g: &Gpu, parts: &[&QuantMat<'_>]) -> R<IqMat> {
    let (ty, cols) = (parts[0].ty, parts[0].cols);
    if parts.iter().any(|w| w.ty != ty || w.cols != cols) {
        return Err("matrices of one launch differ in format or width".into());
    }
    let mut bytes = Vec::with_capacity(parts.iter().map(|w| w.bytes.len()).sum());
    parts.iter().for_each(|w| bytes.extend_from_slice(w.bytes));
    IqMat::upload(g, ty, parts.iter().map(|w| w.rows).sum(), cols, &bytes)
}

/// Bytes of a layer's weights.
pub fn layer_bytes(m: &Model<'_>, il: usize) -> usize {
    let l = &m.layers[il];
    [&l.q, &l.gate, &l.k, &l.v, &l.o, &l.ffn_gate, &l.ffn_up, &l.ffn_down].iter().map(|w| w.bytes.len()).sum()
}

/// Bytes of the work buffers for `batch` tokens and a context of `n_ctx`, without the output head.
fn work_bytes(m: &Model<'_>, batch: usize, n_ctx: usize) -> usize {
    let c = &m.cfg;
    let row = 2 * c.n_embd + 2 * (c.q_dim() + c.kv_dim()) + 3 * c.n_ff;
    // in half precision the activations of a product are copied once more as f16
    4 * batch * row + 2 * batch * c.n_ff + 4 * PART_TOKENS * part_len(c.n_head_kv, GROUP, n_ctx) + 4 * n_ctx * HD
}

/// Bytes card `last` or not needs for the layers `range`, with the draft model `flash` or not.
pub fn stage_bytes(m: &Model<'_>, range: Range<usize>, last: bool, batch: usize, n_ctx: usize, flash: Option<&Flash<'_>>) -> usize {
    let c = &m.cfg;
    let flash = flash.map_or(0, |f| 8 * batch * f.cfg.width() + if last { flash_dev::bytes(f, batch, n_ctx) } else { 0 });
    let layers: usize = range.map(|il| layer_bytes(m, il) + 2 * list_bytes(c.n_head_kv, n_ctx)).sum();
    flash + layers + work_bytes(m, batch, n_ctx) + if last { m.output.bytes.len() + 4 * LONG * c.n_vocab } else { 0 } + SLACK
}

impl<'m, 'a> Stage<'m, 'a> {
    /// Upload the layers `range`; with `last` the output head too, and the draft model `flash`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(host: &'m Model<'a>, gpu: Gpu, range: Range<usize>, last: bool, n_ctx: usize, batch: usize, half_write: bool, flash: Option<&'m Flash<'m>>) -> R<Self> {
        let c = &host.cfg;
        let g = &gpu;
        if c.head_dim != HD || c.n_head != c.n_head_kv * GROUP || c.n_embd % 512 != 0 || c.n_ff % (DOWN * 256) != 0 {
            return Err(format!("{} heads over {} of {}, width {}, feed-forward {}: the card kernels are written for {GROUP} heads of {HD} a key/value head", c.n_head, c.n_head_kv, c.head_dim, c.n_embd, c.n_ff));
        }
        if n_ctx == 0 || batch == 0 {
            return Err("a context or a batch of 0 tokens".into());
        }
        let mut layers = Vec::with_capacity(range.len());
        for il in range.clone() {
            let l = &host.layers[il];
            let bound = score_bound(&l.q_norm, &l.k_norm);
            if !(bound <= MAX_BOUND) {
                return Err(format!("blk.{il}: attention scores can reach {bound:.0}, the card kernels are right up to {MAX_BOUND}"));
            }
            let mut down = IqMat::upload(g, l.ffn_down.ty, DOWN * l.ffn_down.rows, l.ffn_down.cols / DOWN, &column_blocks(&l.ffn_down, DOWN)?)?;
            down.rows = l.ffn_down.rows;
            let z = || g.alloc(list_bytes(c.n_head_kv, n_ctx));
            layers.push(DevLayer {
                local: c.swa[il],
                attn_norm: g.upload_f32(&l.attn_norm),
                qk_norm: g.upload_f32(&[&l.q_norm[..], &l.k_norm[..]].concat()),
                proj: stacked(g, &[&l.q, &l.gate, &l.k, &l.v])?,
                o: stacked(g, &[&l.o])?,
                attn_post: g.upload_f32(&l.attn_post_norm),
                ffn_norm: g.upload_f32(&l.ffn_norm),
                gu: stacked(g, &[&l.ffn_gate, &l.ffn_up])?,
                down,
                ffn_post: g.upload_f32(&l.ffn_post_norm),
                k: z(),
                v: z(),
            });
            // one layer's upload under way at a time: the host copies are gone after it
            g.sync()?;
        }
        let bases: Vec<f32> = range.clone().filter(|&il| c.rotates(il)).map(|il| c.rope_base_of(il)).collect();
        let base = bases.first().copied().unwrap_or(c.rope_base);
        if bases.iter().any(|&b| b != base) {
            return Err("layers with different rotation bases on one card".into());
        }
        let rope: Vec<f32> = (0..n_ctx).into_par_iter().flat_map_iter(|p| rope_table(p, HD, base).into_iter().flat_map(|(c, s)| [c, s])).collect();
        let z = |n: usize| g.alloc(4 * n);
        let ws = Ws {
            x: z(batch * c.n_embd),
            a: z(batch * c.n_embd),
            p: z(batch * 2 * (c.q_dim() + c.kv_dim())),
            h: z(batch * c.n_ff.max(c.q_dim())),
            gu: z(batch * (2 * c.n_ff).max(DOWN * c.n_embd)),
            part: z(PART_TOKENS * part_len(c.n_head_kv, GROUP, n_ctx)),
            blocks: g.upload_u32((0..DOWN as u32).flat_map(|b| [b, 0]).collect()),
            logits: z(if last { LONG * c.n_vocab } else { 1 }),
        };
        let head = if last { Some((g.upload_f32(&host.output_norm), stacked(g, &[&host.output])?)) } else { None };
        let feats = flash.map(|f| {
            let before = f.cfg.layers.iter().filter(|&&l| l < range.start).count();
            let own: Vec<(usize, usize)> = f.cfg.layers.iter().enumerate().filter(|(_, l)| range.contains(l)).map(|(i, l)| (l - range.start, i)).collect();
            let slots = before + own.len();
            Feats { rows: z((batch * slots * c.n_embd).max(1)), slots, before, early: z((batch * before * c.n_embd).max(1)), own }
        });
        let dev_flash = match flash {
            Some(f) if last => Some(DevFlash::new(f, g, n_ctx, batch)?),
            _ => None,
        };
        let s = Stage { tab: iq::tables(g), rope: g.upload_f32(&rope), range, layers, ws, head, n_ctx, batch, shrink: if g.half_read() || half_write { 1.0 / 16.0 } else { 1.0 }, half_write, feats, flash: dev_flash, host, gpu };
        s.gpu.sync()?;
        Ok(s)
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The card again, for another stage; what this one held on it is given back.
    pub fn into_gpu(self) -> Gpu {
        let Stage { gpu, tab, layers, rope, ws, head, feats, flash, .. } = self;
        // the pool gives back only what nobody holds any more
        drop((tab, layers, rope, ws, head, feats, flash));
        gpu.free_spare();
        gpu
    }

    fn proj(&self) -> Proj {
        Proj { nh: self.host.cfg.n_head, nkv: self.host.cfg.n_head_kv, gated: true }
    }

    fn by(&self) -> Mul<'_> {
        Mul { gpu: &self.gpu, tab: &self.tab, half_write: self.half_write }
    }

    fn mul(&self, w: &IqMat, m: usize, x: Rows<'_>, out: Rows<'_>) {
        self.by().mul(w, m, x, out)
    }

    fn see(&self, tap: &mut Tap<'_>, name: &'static str, il: usize, h: &Handle, m: usize, width: usize, cols: Range<usize>) -> R<()> {
        if let Some(t) = tap.as_mut() {
            let all = self.gpu.read_all(vec![(h.clone(), m * width)])?.remove(0);
            t(name, il, all.chunks_exact(width).flat_map(|r| r[cols.clone()].iter().copied()).collect());
        }
        Ok(())
    }

    /// Layer `i` of this card on the `m` tokens in `ws.x` (their normed rows already in `ws.a`), at the positions from `pos` on. `next`: the
    /// weights of the norm the layer after it begins with, whose output is then in `ws.a`.
    fn layer(&self, i: usize, pos: usize, m: usize, next: Option<&Handle>, tap: &mut Tap<'_>) -> R<()> {
        let c = &self.host.cfg;
        let (g, w, l, il) = (&self.gpu, &self.ws, &self.layers[i], self.range.start + i);
        let (e, f, pj) = (c.n_embd, c.n_ff, self.proj());
        let at = (pos, m, self.n_ctx);
        self.see(tap, tap::ATTN_NORM, il, &w.a, m, e, 0..e)?;
        self.mul(&l.proj, m, (&w.a, m * e, 0, e), (&w.p, m * pj.width(), 0, pj.width()));
        self.see(tap, tap::QCUR, il, &w.p, m, pj.width(), 0..pj.q())?;
        self.see(tap, tap::KCUR, il, &w.p, m, pj.width(), pj.k()..pj.v())?;
        self.see(tap, tap::VCUR, il, &w.p, m, pj.width(), pj.v()..pj.width())?;
        self.see(tap, tap::ATTN_GATE_PROJ, il, &w.p, m, pj.width(), pj.gate()..pj.k())?;
        g.gl_qk(&w.p, pj, &l.qk_norm, &self.rope, self.n_ctx, &l.k, &l.v, at, c.eps, l.local);
        self.see(tap, tap::QCUR_ROPE, il, &w.p, m, pj.width(), 0..pj.q())?;
        g.gl_attend(&w.p, pj, &l.k, &l.v, &w.part, PART_TOKENS * part_len(c.n_head_kv, GROUP, self.n_ctx), &w.h, at, if l.local { c.n_swa } else { self.n_ctx + 1 });
        self.see(tap, tap::ATTN_GATED, il, &w.h, m, pj.q(), 0..pj.q())?;
        self.mul(&l.o, m, (&w.h, m * pj.q(), 0, pj.q()), (&w.gu, m * e, 0, e));
        self.see(tap, tap::ATTN_O_PROJ, il, &w.gu, m, e, 0..e)?;
        g.gl_post(&w.x, &w.gu, 1, &l.attn_post, Some((&l.ffn_norm, &w.a)), m, e, (POST_NORM_EPS, c.eps));
        self.see(tap, tap::FFN_INP, il, &w.x, m, e, 0..e)?;
        self.see(tap, tap::FFN_NORM, il, &w.a, m, e, 0..e)?;
        self.mul(&l.gu, m, (&w.a, m * e, 0, e), (&w.gu, 2 * m * f, 0, 2 * f));
        self.see(tap, tap::FFN_GATE, il, &w.gu, m, 2 * f, 0..f)?;
        self.see(tap, tap::FFN_UP, il, &w.gu, m, 2 * f, f..2 * f)?;
        g.gl_glu(&w.gu, &w.h, m, f, self.shrink);
        self.see(tap, tap::FFN_SWIGLU, il, &w.h, m, f, 0..f)?;
        let parts = if m == 1 && !self.half_write {
            let block = l.down.rows * l.down.row_bytes;
            iq::qmv_pairs(g, &self.tab, &l.down, &w.h, f, 0, &w.gu, DOWN * e, 0, DOWN, block, f / DOWN, 1, &w.blocks, 2 * DOWN, DOWN, 0);
            DOWN
        } else {
            self.by().down(&l.down, m, (&w.h, f), (&w.gu, e))
        };
        if tap.is_some() {
            let d = g.read_all(vec![(w.gu.clone(), m * parts * e)])?.remove(0);
            let sum: Vec<f32> = d.chunks_exact(parts * e).flat_map(|r| (0..e).map(|i| (0..parts).map(|b| r[b * e + i]).sum::<f32>() / self.shrink)).collect();
            if let Some(t) = tap.as_mut() {
                t(tap::FFN_OUT, il, sum);
            }
        }
        g.gl_post(&w.x, &w.gu, parts, &l.ffn_post, next.map(|n| (n, &w.a)), m, e, (POST_NORM_EPS * self.shrink * self.shrink, c.eps));
        self.see(tap, tap::L_OUT, il, &w.x, m, e, 0..e)
    }

    /// `m` rows `x` through this card's layers at the positions from `pos` on; `early`: what the cards before took down for the draft model. A card
    /// that is not the last returns both for the next one, the last one what `want` says (and nothing).
    pub fn run(&self, (x, early): Hidden, pos: usize, want: Want, tap: &mut Tap<'_>) -> R<Hidden> {
        let c = &self.host.cfg;
        let (g, w, e) = (&self.gpu, &self.ws, c.n_embd);
        let m = x.len() / e;
        if m == 0 || m * e != x.len() || m > self.batch || pos + m > self.n_ctx {
            return Err(format!("{m} tokens at position {pos}: a batch has at most {}, the context {}", self.batch, self.n_ctx));
        }
        g.write_f32_owned(&w.x, x);
        if let Some(f) = self.feats.as_ref().filter(|f| f.before > 0) {
            if early.len() != m * f.before * e {
                return Err(format!("{} values for the draft model from the cards before, {} expected", early.len(), m * f.before * e));
            }
            g.write_f32_owned(&f.early, early);
            g.gl_put(&f.early, f.before * e, &f.rows, f.slots * e, 0, m);
        }
        g.q4_rms_rows_b(&w.x, &self.layers[0].attn_norm, &w.a, m, e, e, e, 1, c.eps);
        for i in 0..self.layers.len() {
            if let Some((f, own)) = self.feats.as_ref().and_then(|f| f.own.iter().find(|o| o.0 == i).map(|o| (f, o.1))) {
                g.gl_put(&w.x, e, &f.rows, f.slots * e, own * e, m);
            }
            let next = self.layers.get(i + 1).map(|l| &l.attn_norm).or(self.head.as_ref().map(|h| &h.0));
            self.layer(i, pos, m, next, tap)?;
        }
        let Some((_, out)) = &self.head else {
            let mut v = vec![(w.x.clone(), m * e)];
            v.extend(self.feats.as_ref().filter(|f| f.slots > 0).map(|f| (f.rows.clone(), m * f.slots * e)));
            let mut v = g.read_all(v)?;
            let early = if v.len() > 1 { v.remove(1) } else { Vec::new() };
            return Ok((v.remove(0), early));
        };
        let nv = c.n_vocab;
        self.see(tap, tap::RESULT_NORM, c.n_layer, &w.a, m, e, 0..e)?;
        let rows = |t: usize, n: usize| self.mul(out, n, (&w.a, m * e, t * e, e), (&w.logits, LONG * nv, 0, nv));
        let row = |t: usize| rows(t, 1);
        let draft = || {
            if let (Some(d), Some(f)) = (&self.flash, &self.feats) {
                d.inject(&self.by(), &f.rows, pos, m);
            }
        };
        let r = match want {
            Want::Nothing => {
                draft();
                // the queue does not grow past a batch, and its scratch buffers come back
                g.sync()?;
                g.recycle();
                return Ok((Vec::new(), Vec::new()));
            }
            Want::Best => {
                row(m - 1);
                let b = g.qw_argmax(&w.logits, nv);
                // the card hands the index over as the bits of an f32; as a number it is exact up to 2^24
                g.read_all(vec![(b, 1)]).map(|v| vec![v[0][0].to_bits() as f32])
            }
            Want::Each if m > LONG => Err(format!("the token after each of {m}: at most {LONG}")),
            Want::Each => {
                rows(0, m);
                let b = g.qw_argmax_rows(&w.logits, m, nv);
                g.read_all(vec![(b, m)]).map(|v| v[0].iter().map(|x| x.to_bits() as f32).collect())
            }
            Want::Last => {
                row(m - 1);
                g.read_all(vec![(first_bytes(w.logits.clone(), 4 * nv), nv)]).map(|mut v| self.finish(v.remove(0)))
            }
            Want::All => {
                let mut all = Vec::with_capacity(m * nv);
                for t in (0..m).step_by(LONG) {
                    let n = LONG.min(m - t);
                    rows(t, n);
                    all.extend(self.finish(g.read_all(vec![(first_bytes(w.logits.clone(), 4 * n * nv), n * nv)])?.remove(0)));
                }
                Ok(all)
            }
        };
        // the answer first: this can run while the caller and the first card are at the next token
        draft();
        r.map(|v| (v, Vec::new()))
    }

    /// See [`Pipe::draft`].
    fn draft(&self, known: u32, pos: usize, n: usize, see: Option<flash_dev::See<'_>>) -> R<Vec<(u32, f32)>> {
        let (Some(d), Some((_, out))) = (&self.flash, &self.head) else { return Err("no draft model on this card".into()) };
        d.draft(&self.by(), self.host, out, &self.ws.logits, known, pos, n, see)
    }

    /// See [`Pipe::draft_input`].
    fn draft_input(&self, m: usize) -> R<(Vec<f32>, Vec<f32>)> {
        let (Some(d), Some(f)) = (&self.flash, &self.feats) else { return Err("no draft model on this card".into()) };
        let rows = self.gpu.read_all(vec![(f.rows.clone(), m * f.slots * self.host.cfg.n_embd)])?.remove(0);
        Ok((rows, d.context(&self.gpu, m)?))
    }

    /// The model's scale and soft cap on raw logits.
    fn finish(&self, mut l: Vec<f32>) -> Vec<f32> {
        let c = &self.host.cfg;
        l.par_chunks_mut(8192).for_each(|p| {
            p.iter_mut().for_each(|v| *v *= c.logit_scale);
            if c.softcap > 0.0 {
                softcap(p, c.softcap);
            }
        });
        l
    }
}

/// How a pipe is laid out.
#[derive(Clone, Debug)]
pub struct Plan {
    pub n_ctx: usize,
    pub batch: usize,
    /// layers a card
    pub split: Vec<usize>,
    /// read prompts with half-precision products
    pub half: bool,
    /// the same for one to [`FEW`] tokens at a time: writing
    pub half_write: bool,
}

/// The layers a card so that a prompt goes through all of them in the same time: `speed[i]` = layers a second of card `i`, never more than fit
/// into `free[i]` bytes. `None`: they do not fit.
pub fn split_by(m: &Model<'_>, free: &[usize], speed: &[f64], n_ctx: usize, batch: usize, flash: Option<&Flash<'_>>) -> Option<Vec<usize>> {
    let n = m.cfg.n_layer;
    let k = free.len();
    let most: Vec<usize> = (0..k).map(|i| (0..=n).rev().find(|&c| stage_bytes(m, 0..c, i + 1 == k, batch, n_ctx, flash) <= free[i]).unwrap_or(0)).collect();
    if k == 0 || most.iter().sum::<usize>() < n || most.contains(&0) {
        return None;
    }
    let mut s = vec![1usize; k];
    if k > n {
        return None;
    }
    for _ in k..n {
        // the next layer goes to the card that would be done with it first
        let i = (0..k).filter(|&i| s[i] < most[i]).min_by(|&a, &b| ((s[a] + 1) as f64 / speed[a]).total_cmp(&((s[b] + 1) as f64 / speed[b])))?;
        s[i] += 1;
    }
    Some(s)
}

pub struct Pipe<'m, 'a> {
    host: &'m Model<'a>,
    pub stages: Vec<Stage<'m, 'a>>,
    pub plan: Plan,
    /// tokens whose keys and values are on the cards
    len: usize,
    /// seconds each card worked in the last [`Pipe::read`]
    pub busy: Vec<f64>,
}

impl<'m, 'a> Pipe<'m, 'a> {
    /// `flash`: the draft model, on the last card.
    pub fn new(host: &'m Model<'a>, gpus: Vec<Gpu>, plan: Plan, flash: Option<&'m Flash<'m>>) -> R<Self> {
        let n = host.cfg.n_layer;
        if gpus.is_empty() || gpus.len() != plan.split.len() || plan.split.iter().sum::<usize>() > n || plan.split.contains(&0) {
            return Err(format!("{} cards and layers {:?}: they must pair up and cover at most {n} layers", gpus.len(), plan.split));
        }
        let mut stages: Vec<Stage<'m, 'a>> = Vec::new();
        let mut first = 0;
        for (gpu, &k) in gpus.into_iter().zip(&plan.split) {
            if gpu.set_half_read(plan.half) != plan.half {
                return Err("this card's half precision is slower than its single precision: read prompts in f32".into());
            }
            let last = first + k == n;
            stages.push(Stage::new(host, gpu, first..first + k, last, plan.n_ctx, plan.batch, plan.half_write, flash)?);
            first += k;
        }
        Ok(Pipe { host, busy: vec![0.0; stages.len()], stages, plan, len: 0 })
    }

    pub fn host(&self) -> &'m Model<'a> {
        self.host
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Forget everything from token `n` on. Nothing moves: later tokens overwrite the places.
    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
    }

    /// The rows the first layer gets for `ids`.
    fn rows(&self, ids: &[u32]) -> R<Vec<f32>> {
        let c = &self.host.cfg;
        if let Some(t) = ids.iter().find(|&&t| t as usize >= c.n_vocab) {
            return Err(format!("token id {t} out of range (vocab {})", c.n_vocab));
        }
        let mut x = vec![0f32; ids.len() * c.n_embd];
        x.par_chunks_exact_mut(c.n_embd).zip(ids).for_each(|(r, &id)| {
            self.host.token_embd.dequant_row(id as usize, r);
            rms_row(r, c.eps);
        });
        Ok(x)
    }

    /// Tokens of a prompt of `n` that go through together. Several cards work at the same time only on different pieces, so a short prompt is cut
    /// into small ones, though their products take longer a token. Measured with 28 layers on a Tesla P100 and 24 on an RTX 2060, seconds for so many
    /// new tokens in pieces of 64, 128 and 512:
    ///
    /// | 74 | 139 | 261 | 510 | 1015 | 6011 |
    /// |---|---|---|---|---|---|
    /// | 0.52 0.62 0.62 | 0.70 0.83 1.06 | 1.11 1.19 1.72 | 1.84 1.85 2.71 | 3.52 3.35 4.12 | 20.0 18.1 17.5 |
    fn piece(&self, n: usize) -> usize {
        let best = match n {
            _ if self.stages.len() == 1 => self.plan.batch,
            0..=512 => 64,
            513..=3000 => 128,
            _ => self.plan.batch,
        };
        best.min(self.plan.batch)
    }

    /// `ids` as the next tokens, in batches; what `want` asks for after the last of them. On an error the tokens before `ids` are still there.
    pub fn read(&mut self, ids: &[u32], want: Want) -> R<Vec<f32>> {
        self.read_by(self.piece(ids.len()), ids, want)
    }

    /// [`read`](Self::read) in batches of `nb` tokens.
    pub fn read_by(&mut self, nb: usize, ids: &[u32], want: Want) -> R<Vec<f32>> {
        let nb = nb.clamp(1, self.plan.batch);
        if ids.is_empty() {
            return Err("no tokens".into());
        }
        if self.len + ids.len() > self.plan.n_ctx {
            return Err(format!("context of {} tokens is full ({} + {})", self.plan.n_ctx, self.len, ids.len()));
        }
        self.busy.iter_mut().for_each(|b| *b = 0.0);
        let pos = self.len;
        let cuts: Vec<Range<usize>> = (0..ids.len()).step_by(nb).map(|a| a..(a + nb).min(ids.len())).collect();
        let out = if cuts.len() == 1 || self.stages.len() == 1 || want == Want::All {
            let mut all = Vec::new();
            for (i, r) in cuts.iter().enumerate() {
                let w = if i + 1 == cuts.len() || want == Want::All { want } else { Want::Nothing };
                let mut x = (self.rows(&ids[r.clone()])?, Vec::new());
                for (s, busy) in self.stages.iter().zip(self.busy.iter_mut()) {
                    let t = Instant::now();
                    x = s.run(x, pos + r.start, w, &mut None)?;
                    *busy += t.elapsed().as_secs_f64();
                }
                if want == Want::All {
                    all.extend(x.0);
                } else {
                    all = x.0;
                }
            }
            all
        } else {
            self.read_together(ids, pos, &cuts, want)?
        };
        self.len += ids.len();
        Ok(out)
    }

    /// The batches `cuts` with a thread a card: while one runs a batch through its layers, the one before it is on the next batch.
    fn read_together(&mut self, ids: &[u32], pos: usize, cuts: &[Range<usize>], want: Want) -> R<Vec<f32>> {
        // the device queue follows the thread, so each thread takes on the queue of this one, which the buffers belong to
        let queue = SideStream::current();
        let n = cuts.len();
        let mut busy = std::mem::take(&mut self.busy);
        let (this, stages) = (&*self, &self.stages);
        let r = std::thread::scope(|sc| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<R<Hidden>>(1);
            sc.spawn(move || {
                for r in cuts {
                    if tx.send(this.rows(&ids[r.clone()]).map(|x| (x, Vec::new()))).is_err() {
                        return;
                    }
                }
            });
            let mut from = rx;
            let mut jobs = Vec::new();
            for (s, busy) in stages.iter().zip(busy.iter_mut()) {
                // one batch may wait between two cards
                let (tx, rx) = std::sync::mpsc::sync_channel::<R<Hidden>>(1);
                let input = std::mem::replace(&mut from, rx);
                jobs.push(sc.spawn(move || {
                    queue.run(|| {
                        for (i, r) in cuts.iter().enumerate() {
                            // the card before failed: its error has come through this channel, or it is gone
                            let Ok(x) = input.recv() else { return };
                            let t = Instant::now();
                            let y = x.and_then(|x| s.run(x, pos + r.start, if i + 1 == n { want } else { Want::Nothing }, &mut None));
                            *busy += t.elapsed().as_secs_f64();
                            let stop = y.is_err();
                            if tx.send(y).is_err() || stop {
                                return;
                            }
                        }
                    })
                }));
            }
            let mut last = Err("the cards returned nothing".to_string());
            for v in from {
                let stop = v.is_err();
                last = v.map(|v| v.0);
                if stop {
                    break;
                }
            }
            for j in jobs {
                if j.join().is_err() {
                    last = Err("a card's thread panicked".into());
                }
            }
            last
        });
        self.busy = busy;
        r
    }

    /// One token, and the greedy next one.
    pub fn step(&mut self, id: u32) -> R<u32> {
        Ok(self.read(&[id], Want::Best)?[0] as u32)
    }

    /// `ids` (at most a batch) as the next tokens with every step shown to `tap`, and the logits of all of them. For checks.
    pub fn read_tapped(&mut self, ids: &[u32], tap: &mut Tap<'_>) -> R<Vec<f32>> {
        let mut x = (self.rows(ids)?, Vec::new());
        for s in &self.stages {
            x = s.run(x, self.len, Want::All, tap)?;
        }
        self.len += ids.len();
        Ok(x.0)
    }

    /// Is a draft model on the last card?
    pub fn drafts(&self) -> bool {
        self.stages.last().is_some_and(|s| s.flash.is_some())
    }

    /// What the draft model got of the last batch, whose size was `m`: `[m][layers it reads][n_embd]`, and the rows it made of them. For checks.
    pub fn draft_input(&self, m: usize) -> R<(Vec<f32>, Vec<f32>)> {
        self.stages.last().ok_or("no cards")?.draft_input(m)
    }

    /// The draft model's words for the `n` places after the token `known`, which is the next one after those on the cards, and how sure it is of
    /// each. Nothing on the cards changes.
    pub fn draft(&self, known: u32, n: usize) -> R<Vec<(u32, f32)>> {
        self.draft_seen(known, n, None)
    }

    /// [`draft`](Self::draft) with its steps shown to `see`.
    pub fn draft_seen(&self, known: u32, n: usize, see: Option<flash_dev::See<'_>>) -> R<Vec<(u32, f32)>> {
        self.stages.last().ok_or("no cards")?.draft(known, self.len, n, see)
    }
}

/// What a card does with one layer.
#[derive(Clone, Copy, Debug)]
pub struct LayerSpeed {
    /// tokens of a prompt a second
    pub read: f64,
    /// written tokens a second
    pub write: f64,
}

/// Measured with the first two layers, whose memory is given back.
pub fn layer_speed(host: &Model<'_>, gpu: Gpu, batch: usize, half_write: bool) -> R<(Gpu, LayerSpeed)> {
    let (n, e) = (2, host.cfg.n_embd);
    let s = Stage::new(host, gpu, 0..n, false, 2 * batch, batch, half_write, None)?;
    let x: Vec<f32> = (0..batch * e).map(|i| ((i * 7919) % 2003) as f32 / 1001.0 - 1.0).collect();
    let time = |m: usize, times: usize| -> R<f64> {
        // the kernels are built at first use
        s.run((x[..m * e].to_vec(), Vec::new()), 0, Want::Nothing, &mut None)?;
        let t = Instant::now();
        for i in 0..times {
            s.run((x[..m * e].to_vec(), Vec::new()), i.min(1) * batch.min(m), Want::Nothing, &mut None)?;
        }
        Ok((times * m * n) as f64 / t.elapsed().as_secs_f64())
    };
    let v = LayerSpeed { read: time(batch, 3)?, write: time(1, 20)? };
    Ok((s.into_gpu(), v))
}

/// `LB_GLIMMER_BATCH`, or [`BATCH`].
pub fn batch_from_env() -> usize {
    std::env::var("LB_GLIMMER_BATCH").ok().and_then(|v| v.parse().ok()).filter(|&b| b > 0).unwrap_or(BATCH)
}

/// Whether a matrix of the file is one the card path was measured with.
pub fn all_q4k(m: &Model<'_>) -> bool {
    m.layers.iter().all(|l| [&l.q, &l.gate, &l.k, &l.v, &l.o, &l.ffn_gate, &l.ffn_up, &l.ffn_down].iter().all(|w| w.ty == GgmlType::Q4K))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_matrix_cut_by_columns_gives_the_same_products_as_partial_sums() {
        // 4 rows of 768 Q4_K weights: 3 blocks of 144 bytes a row
        let (rows, cols) = (4usize, 768usize);
        let mut s = 0x1234_5678_9abcu64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut bytes: Vec<u8> = (0..rows * 3 * 144).map(|_| (next() >> 24) as u8).collect();
        for b in bytes.chunks_exact_mut(144) {
            b[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
            b[2..4].copy_from_slice(&half::f16::from_f32(0.02).to_le_bytes());
        }
        let w = QuantMat::new(GgmlType::Q4K, rows, cols, &bytes);
        let cut = column_blocks(&w, 3).unwrap();
        assert_eq!(cut.len(), bytes.len());
        let x: Vec<f32> = (0..cols).map(|_| (next() >> 40) as f32 / 1.6e7 - 0.5).collect();
        let dot = |w: &QuantMat<'_>, r: usize, x: &[f32]| {
            let mut row = vec![0f32; w.cols];
            w.dequant_row(r, &mut row);
            row.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>()
        };
        for r in 0..rows {
            let parts: f64 = (0..3).map(|b| dot(&QuantMat::new(GgmlType::Q4K, rows, 256, &cut[b * rows * 144..(b + 1) * rows * 144]), r, &x[b * 256..(b + 1) * 256])).sum();
            assert!((parts - dot(&w, r, &x)).abs() < 1e-9);
        }
        assert!(column_blocks(&w, 2).is_err(), "768 columns are three blocks of 256: no two halves");
    }
}
