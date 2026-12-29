//! The forward pass on a card (CubeCL): one token at a time while generating, up to [`batch_size`] at a time while reading a prompt. Same ops and the same 48 cache slots as the CPU driver in `model.rs`;
//! `model.rs` is the yardstick. No `ggml` activation rounding here, so compare with `LB_INK_ACT_EMU=0 LB_INK_KV_F16=0`.
//!
//! A token's own weights are about 3.2 GB of reads (48 slots, 8 experts each), so reading a prompt token by token is as slow as writing. A batch therefore
//! unpacks a weight, a key or a value once for up to 64 rows (`lb_q4_gpu::iqgemm`, `inkling_rows`), from the batch sizes in [`Share`] on; the experts of a
//! batch are grouped on the host, one small read-back a slot. In half precision where the card is fast at it, except for the router (`LB_INK_READ=full`: never).
//!
//! Weights are kept once per PHYSICAL layer: the three loop passes share the expert bank, so a layer that stays off the main card costs a
//! crossing per pass, and layers outside the loop are the ones to move. A bank lives on the main card ([`Place::Home`]), on a second card
//! ([`Place::Far`]), or stays in the file mapping and runs on the CPU ([`Place::Host`]); for the last two the normalised input and the
//! routes come back through the host and the expert sum goes out again.

use crate::attn::{conv_off_attn, conv_off_ffn, conv_state_len};
use crate::math::{tau, MIX_EPS};
use crate::weights::Model;
use crate::Config;
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::fp4::{self, Fp4Mat};
use lb_q4_gpu::inkling_ops::{ik_chunks, NO_PUSH};
use lb_q4_gpu::inkling_rows::Fixed;
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::iqgemm::{iq_gemm, iq_gemm_classes, iq_gemm_full, Groups};
use lb_q4_gpu::q8mv::Q8Mat;
use lb_q4_gpu::{CubeGraph, Gpu, Handle};
use std::cell::Cell;

type R<T> = Result<T, String>;

/// Fewest key columns the launches of a single token cover.
const SPAN: usize = 1024;

/// Bytes of work buffers a token of a batch takes on the main card.
const TOKEN_BYTES: usize = 960 << 10;

/// Most tokens of a prompt that go through the card together: `LB_INK_BATCH`, 512 when unset. The more, the more often two of them pick the same expert,
/// and the more memory for work buffers ([`TOKEN_BYTES`] a token). A sliding-window slot's ring must hold the window of the first beside the keys of all:
/// at most `n_swa`.
pub fn batch_size(c: &Config) -> usize {
    std::env::var("LB_INK_BATCH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(512usize).clamp(1, c.n_swa.max(1))
}

/// From how many tokens on a step uses the kernels that unpack a weight once a tile: below, the per-token kernels are faster.
/// `LB_INK_SHARE=plain,experts,attention` sets them.
#[derive(Clone, Copy, Debug)]
pub struct Share {
    pub plain: usize,
    pub experts: usize,
    pub attention: usize,
}

impl Share {
    fn from_env() -> R<Self> {
        let d = Share { plain: 16, experts: 48, attention: 2 };
        let Ok(v) = std::env::var("LB_INK_SHARE") else { return Ok(d) };
        match v.split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<Vec<_>, _>>().as_deref() {
            Ok([plain, experts, attention]) => Ok(Share { plain: *plain, experts: *experts, attention: *attention }),
            _ => Err(format!("LB_INK_SHARE={v}: three batch sizes, plain,experts,attention")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Home,
    Far,
    Host,
}

/// A stacked expert tensor: `one` describes ONE expert's matrix inside the whole upload, experts `stride` bytes apart.
enum Stack {
    Fp4(Fp4Mat, usize),
    Q8(Q8Mat),
    Iq(IqMat, usize),
}

impl Stack {
    fn upload(g: &Gpu, w: &QuantMat<'_>, n_expert: usize) -> R<Self> {
        let rows = w.rows / n_expert;
        let stride = rows * w.row_bytes();
        if w.bytes.len() > u32::MAX as usize {
            return Err(format!("expert tensor of {} bytes: offsets are 32-bit", w.bytes.len()));
        }
        Ok(if w.ty == GgmlType::NVFP4 && rows % 16 == 0 {
            let mut m = Fp4Mat::upload(g, w.ty, w.rows, w.cols, w.bytes)?;
            m.rows = rows;
            Stack::Fp4(m, stride)
        } else if w.ty == GgmlType::Q8_0 {
            Stack::Q8(Q8Mat::upload(g, w, n_expert)?)
        } else {
            let mut m = IqMat::upload(g, w.ty, w.rows, w.cols, w.bytes)?;
            m.rows = rows;
            Stack::Iq(m, stride)
        })
    }
    /// `np` routed pairs, `per` of them a token: `out[p*rows ..] = M[ids[2p]] . x[(p / x_div) * x_stride ..]`.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, g: &Gpu, tab: &Handle, x: &Handle, x_len: usize, x_stride: usize, x_div: usize, ids: &Handle, np: usize, out: &Handle) {
        match self {
            // 8 units a row is the fastest of 4, 8, 16, 32 on a P100 for both expert shapes (lb-q4-gpu/tests/fp4_routed.rs)
            Stack::Fp4(m, s) => fp4::nv_multi(g, m, x, x_len, out, np, *s, (x_stride, x_div), ids, 8, g.is_cuda()),
            Stack::Q8(m) => m.multi(g, x, x_len, x_stride, x_div, out, np, ids),
            Stack::Iq(m, s) => iq::qmv_pairs(g, tab, m, x, x_len, 0, out, np * m.rows, 0, np, *s, x_stride, x_div, ids, 2 * np, np, 0),
        }
    }
    /// The same for the pairs grouped by expert: an expert is unpacked once for up to 64 of them.
    #[allow(clippy::too_many_arguments)]
    fn run_grouped(&self, g: &Gpu, tab: &Handle, x: &Handle, x_len: usize, x_stride: usize, x_div: usize, groups: &Groups, out: &Handle) {
        let (mat, tab, stride) = match self {
            Stack::Fp4(m, s) => (m.shared(), tab, *s),
            Stack::Q8(m) => {
                let (mat, scales) = m.shared();
                let stride = mat.rows * mat.cols;
                (mat, scales, stride)
            }
            Stack::Iq(m, s) => (m.clone(), tab, *s),
        };
        iq_gemm_classes(g, tab, &mat, groups, stride, x_div, None, x, x_len, 0, x_stride, out, groups.slots * mat.rows, 0, mat.rows);
    }
}

/// The experts of one physical layer on one card.
struct Bank {
    gu: Stack,
    dn: Stack,
    sgu: Handle,
    sdn: Handle,
}

/// What a card needs to run a bank: its i-quant tables and the work buffers of a batch.
struct ExpertWs {
    tab: Handle,
    x: Handle,
    ids: Handle,
    wts: Handle,
    gu: Handle,
    h: Handle,
    outs: Handle,
    y: Handle,
}

impl ExpertWs {
    fn new(g: &Gpu, c: &Config, batch: usize) -> Self {
        let z = |n: usize| g.upload_f32(&vec![0f32; n]);
        let (e, np, f) = (c.n_embd, batch * c.n_expert_used, c.n_ff_exp);
        ExpertWs { tab: iq::tables(g), x: z(batch * e), ids: g.upload_u32(vec![0; 2 * np]), wts: z(np), gu: z(2 * np * f), h: z(np * f), outs: z(np * e), y: z(batch * e) }
    }
    /// `y[m][e]` = weighted expert sums of `x[m][e]` for the routes in `ids` / `wts`; `routes` = `ids` on the host, when the experts are to be shared.
    fn run(&self, g: &Gpu, b: &Bank, c: &Config, m: usize, routes: Option<&[u32]>) {
        let (e, k, f, ne) = (c.n_embd, c.n_expert_used, c.n_ff_exp, c.n_expert);
        let np = m * k;
        let groups = routes.map(|r| Groups::classed(g, &r.iter().step_by(2).copied().collect::<Vec<u32>>(), ne));
        match &groups {
            Some(gr) => b.gu.run_grouped(g, &self.tab, &self.x, m * e, e, k, gr, &self.gu),
            None => b.gu.run(g, &self.tab, &self.x, m * e, e, k, &self.ids, np, &self.gu),
        }
        g.tr("experts gate+up", m);
        g.ik_situ(&self.gu, &self.ids, &b.sgu, &self.h, ne, np, f, c.situ_beta, c.situ_linear_beta);
        match &groups {
            Some(gr) => b.dn.run_grouped(g, &self.tab, &self.h, np * f, f, 1, gr, &self.outs),
            None => b.dn.run(g, &self.tab, &self.h, np * f, f, 1, &self.ids, np, &self.outs),
        }
        g.tr("experts down", m);
        g.ik_wsum(&self.outs, &self.wts, &self.ids, &b.sdn, &self.y, ne, k, m, e);
    }
}

struct DevCtl {
    /// `[4][rank][2E]`, `[4][E][rank]`, `[4][E][rank]`, heads Q, K, V, FFN.
    down: Handle,
    gain: Handle,
    forget: Handle,
}

struct DevLayer {
    swa: bool,
    /// `[1][E]` (SWA) or `[3][E]` (Q, K, V of a global layer).
    inp_norm: Handle,
    /// Depth-mix queries `[1][E]` or `[3][E]`; none at layer 0.
    res_query: Option<Handle>,
    /// Rows of Q, gate, R, K, V under one another: they share an input (all of them, or the first three) and go out in one launch.
    proj: Q8Mat,
    sink: IqMat,
    out: Q8Mat,
    /// Dynamic conv taps of K and V, global layers only.
    dynamic: Option<(IqMat, IqMat)>,
    /// `[2][kvd][4]`
    kv_conv: Handle,
    post_conv: Handle,
    rel_bias: Handle,
    rel_clip: Handle,
    q_clip: Handle,
    ffn_query: Handle,
    ffn_norm: Handle,
    ffn_conv: Handle,
    router: IqMat,
    bias: Handle,
    ctl: Option<DevCtl>,
    place: Place,
    bank: Option<Bank>,
}

/// Work buffers of a batch on the main card.
struct Ws {
    cur: Handle,
    prelude: Handle,
    /// Depth states `[blk_rows][E]`.
    blk: Handle,
    mix: Handle,
    ctl: Handle,
    /// `[m][3][2][E]`, for the loop control of a batch.
    pair: Handle,
    g: Handle,
    nrm: Handle,
    msgs: Handle,
    /// Outputs of `DevLayer::proj`, `[m][Q | gate | R | K | V]`, and where each part starts.
    pj: Handle,
    q: Handle,
    /// The queries of a batch without the other parts between them.
    qs: Handle,
    gate: Handle,
    rel: Handle,
    kv: Handle,
    sink: Handle,
    dy: Handle,
    lg: Handle,
    part: Handle,
    o: Handle,
    taus: Handle,
    ones: Handle,
    a: Handle,
    x: Handle,
    rl: Handle,
    logits: Handle,
    /// The position of a single token.
    at: Handle,
}

/// Where the cached K/V and conv states of one conversation live; made by [`DevModel::cache`].
pub struct DevCache {
    kv: Vec<Handle>,
    conv: Vec<Handle>,
    pub len: usize,
    /// The largest `len` since the last reset: how far the rings have been written.
    top: usize,
    /// Conversations started in these buffers.
    epoch: u64,
    /// Recorded tokens, the shortest `span` first ([`DevModel::record`]).
    recorded: Vec<Recording>,
}

/// One token's launches on the main card, as graphs: one for every stretch between two trips of the experts to another place. They hold for a token at any
/// position below `span`, in the buffers of the cache that keeps them.
#[derive(Default)]
struct Recording {
    span: usize,
    graphs: Vec<CubeGraph>,
    /// The physical layer whose experts are run after each graph but the last.
    trips: Vec<usize>,
    /// Scratch buffers the launches were given.
    _held: Vec<Handle>,
}

impl Recording {
    /// Start a stretch. The card's launch parameters have to be known already, from a token that ran as usual.
    fn open(&self, g: &Gpu, prepared: bool) -> R<()> {
        if !prepared {
            g.client.graph_prepare().map_err(|e| format!("graph_prepare: {e:?}"))?;
        }
        g.client.start_capture().map_err(|e| format!("start_capture: {e:?}"))
    }

    /// End a stretch, and run it: a recording launches nothing.
    fn close(&mut self, g: &Gpu) -> R<()> {
        let graph = g.client.stop_capture().map_err(|e| format!("stop_capture: {e:?}"))?;
        self._held.extend(g.take_in_flight());
        // SAFETY: the model, the cache and `_held` keep every buffer the launches use; the graph runs on the stream it was recorded on.
        unsafe { graph.replay() }.map_err(|e| format!("replay: {e:?}"))?;
        self.graphs.push(graph);
        Ok(())
    }
}

/// What [`DevModel::rewind`] needs beside the keys and values still in the cache: the conv states at `len` tokens.
pub struct DevMark {
    conv: Vec<Vec<f32>>,
    pub len: usize,
    epoch: u64,
}

impl DevMark {
    pub fn bytes(&self) -> usize {
        self.conv.iter().map(|v| 4 * v.len()).sum()
    }
}

pub struct DevModel<'m, 'a> {
    host: &'m Model<'a>,
    gpu: Gpu,
    far: Option<(Gpu, ExpertWs)>,
    ews: ExpertWs,
    ws: Ws,
    layers: Vec<DevLayer>,
    /// `loop_msg_query` of the loop layers, `[n_loop * 4][E]`.
    msg_query: Handle,
    out_query: Handle,
    out_norm: Handle,
    head: Q8Mat,
    blk_rows: usize,
    n_ctx: usize,
    /// Most tokens of a batch: the size of the work buffers.
    batch: usize,
    share: Share,
    /// Floats of `Ws::lg` and `Ws::part`.
    lg_len: usize,
    part_len: usize,
    fixed: Fixed,
    half_attention: Cell<bool>,
    pub clock: [Cell<f64>; 4],
    pub skip: std::cell::RefCell<String>,
}

fn f32_mat(g: &Gpu, w: &[f32], rows: usize, cols: usize) -> R<IqMat> {
    let b: Vec<u8> = w.iter().flat_map(|v| v.to_le_bytes()).collect();
    IqMat::upload(g, GgmlType::F32, rows, cols, &b)
}

impl<'m, 'a> DevModel<'m, 'a> {
    /// Upload everything but the expert banks in `place` that stay on the host. `place(il)` says where physical layer `il` keeps its experts.
    pub fn new(host: &'m Model<'a>, gpu: Gpu, far: Option<Gpu>, n_ctx: usize, place: &dyn Fn(usize) -> Place) -> R<Self> {
        let c = &host.cfg;
        if c.head_dim != 128 {
            return Err(format!("head dim {}: the kernels are written for 128", c.head_dim));
        }
        let (e, nkv, kvd, qd) = (c.n_embd, c.n_head_kv, c.n_head_kv * c.head_dim, c.n_head * c.head_dim);
        let g = &gpu;
        let (batch, share) = (batch_size(c), Share::from_env()?);
        let far = far.map(|f| {
            let w = ExpertWs::new(&f, c, batch);
            (f, w)
        });
        let cat = |v: &[&[f32]]| g.upload_f32(&v.concat());
        let mut layers = Vec::with_capacity(c.n_layer);
        let mut msgq: Vec<f32> = Vec::new();
        for (il, l) in host.layers.iter().enumerate() {
            let swa = c.swa[il];
            let inp_norm = if swa {
                g.upload_f32(l.attn_norm.as_ref().ok_or("attn_norm")?)
            } else {
                cat(&[l.attn_q_inp_norm.as_ref().ok_or("q norm")?, l.attn_k_inp_norm.as_ref().ok_or("k norm")?, l.attn_v_inp_norm.as_ref().ok_or("v norm")?])
            };
            let dynamic = match (&l.attn_k_conv_proj, &l.attn_v_conv_proj) {
                (Some(k), Some(v)) => Some((f32_mat(g, &k.w, k.rows, k.cols)?, f32_mat(g, &v.w, v.rows, v.cols)?)),
                _ => None,
            };
            let ctl = l.loop_ctrl.as_ref().map(|t| {
                msgq.extend_from_slice(&t.msg_query);
                let h = [&t.q, &t.k, &t.v, &t.ffn];
                DevCtl { down: cat(&h.map(|x| &x.down[..])), gain: cat(&h.map(|x| &x.gain[..])), forget: cat(&h.map(|x| &x.forget[..])) }
            });
            let at = place(il);
            let bg = match at {
                Place::Home => Some(g),
                Place::Far => Some(&far.as_ref().ok_or("a layer is placed on a second card, none was opened")?.0),
                Place::Host => None,
            };
            let bank = match bg {
                Some(b) => {
                    let sc = |s: &Option<Vec<f32>>| b.upload_f32(&s.clone().unwrap_or_else(|| vec![1.0; c.n_expert]));
                    Some(Bank { gu: Stack::upload(b, &l.ffn_gate_up_exps, c.n_expert)?, dn: Stack::upload(b, &l.ffn_down_exps, c.n_expert)?, sgu: sc(&l.ffn_gate_up_exps_scale), sdn: sc(&l.ffn_down_exps_scale) })
                }
                None => None,
            };
            layers.push(DevLayer {
                swa,
                inp_norm,
                res_query: l.attn_res_query.as_ref().map(|q| g.upload_f32(q)),
                proj: {
                    let parts = [&l.attn_q, &l.attn_gate, &l.attn_rel, &l.attn_k, &l.attn_v];
                    if parts.iter().any(|w| w.ty != GgmlType::Q8_0) {
                        return Err(format!("blk.{il}: the card path wants Q8_0 attention projections"));
                    }
                    let bytes: Vec<u8> = parts.iter().flat_map(|w| w.bytes.iter().copied()).collect();
                    Q8Mat::upload(g, &QuantMat::new(GgmlType::Q8_0, 2 * qd + c.rel_len * c.n_head + 2 * kvd, e, &bytes), 1)?
                },
                sink: f32_mat(g, &l.attn_sink_proj.w, c.n_head, e)?,
                out: Q8Mat::upload(g, &l.attn_output, 1)?,
                dynamic,
                kv_conv: cat(&[&l.attn_k_conv, &l.attn_v_conv]),
                post_conv: g.upload_f32(&l.attn_post_conv),
                rel_bias: g.upload_f32(&l.attn_rel_bias),
                rel_clip: g.upload_f32(&l.attn_rel_clip),
                q_clip: g.upload_f32(&l.attn_q_clip),
                ffn_query: g.upload_f32(&l.ffn_res_query),
                ffn_norm: g.upload_f32(&l.ffn_norm),
                ffn_conv: g.upload_f32(&l.ffn_post_conv),
                router: f32_mat(g, &l.ffn_gate_inp.w, c.n_expert, e)?,
                bias: g.upload_f32(&l.exp_probs_b),
                ctl,
                place: at,
                bank,
            });
            g.sync()?;
        }
        let z = |n: usize| g.upload_f32(&vec![0f32; n]);
        let blk_rows = c.n_layer.div_ceil(c.attn_res_block);
        let cap = n_ctx.max(ring(c, n_ctx));
        let rd = c.rel_len * c.n_head;
        let bz = |n: usize| z(batch * n);
        let pj = bz(2 * qd + rd + 2 * kvd);
        let part = |off: usize| pj.clone().offset_start(4 * off as u64);
        // 64 tokens over 4,096 keys: `ik_attend_rows` takes a batch in rounds of 64 tokens, in smaller ones where the keys are more
        let lg_len = c.n_head * cap.max(64 * cap.min(4096));
        let part_len = c.n_head * 128 * ik_chunks(cap) + lg_len / 2 + 64 * c.n_head * 128;
        let ws = Ws {
            cur: bz(e),
            prelude: bz(e),
            blk: bz(blk_rows * e),
            mix: bz(3 * e),
            ctl: bz(3 * e),
            pair: bz(6 * e),
            g: bz(4 * c.loop_rank),
            nrm: bz(3 * e),
            msgs: bz((c.loop_end - c.loop_start) * 4 * e),
            q: part(0),
            qs: bz(qd),
            gate: part(qd),
            rel: part(2 * qd),
            kv: part(2 * qd + rd),
            pj,
            sink: bz(c.n_head),
            dy: bz(8 * nkv),
            lg: z(lg_len),
            part: z(part_len),
            o: bz(qd),
            taus: bz(1),
            ones: g.upload_f32(&vec![1f32; batch]),
            a: bz(e),
            x: bz(e),
            rl: bz(c.n_expert),
            logits: z(c.n_vocab),
            at: g.upload_u32(vec![0]),
        };
        let dm = DevModel {
            msg_query: g.upload_f32(&msgq),
            out_query: g.upload_f32(&host.output_res_query),
            out_norm: g.upload_f32(&host.output_norm),
            head: Q8Mat::upload(g, &host.output, 1)?,
            ews: ExpertWs::new(g, c, batch),
            ws,
            layers,
            far,
            host,
            blk_rows,
            n_ctx,
            batch,
            share,
            lg_len,
            part_len,
            fixed: Fixed::default(),
            half_attention: Cell::new(false),
            clock: Default::default(),
            skip: Default::default(),
            gpu,
        };
        let read = std::env::var("LB_INK_READ").unwrap_or_else(|_| "half".into());
        match read.trim() {
            "half" => dm.read_in_half(true, true),
            "full" => dm.read_in_half(false, false),
            "attention" => dm.read_in_half(true, false),
            "experts" => dm.read_in_half(false, true),
            o => return Err(format!("LB_INK_READ={o}: half, full, attention or experts")),
        };
        Ok(dm)
    }

    /// Read prompt batches in half precision: the attention projections, the experts. False where a card is not faster at it, which then stays in f32.
    pub fn read_in_half(&self, attention: bool, experts: bool) -> bool {
        let can = self.cards().iter().all(|g| g.set_half_read(true));
        self.cards().iter().for_each(|g| {
            g.set_half_read(experts);
        });
        self.half_attention.set(attention && can);
        can
    }

    pub fn n_ctx(&self) -> usize {
        self.n_ctx
    }

    /// Key columns a slot holds: [`ring`] for a sliding-window slot, the context for a global one.
    fn cap(&self, slot: usize) -> usize {
        if self.host.cfg.is_swa_slot(slot) { ring(&self.host.cfg, self.n_ctx) } else { self.n_ctx }
    }

    pub fn cache(&self) -> DevCache {
        let c = &self.host.cfg;
        let z = |n: usize| self.gpu.upload_f32(&vec![0f32; n]);
        let kvd = c.n_head_kv * c.head_dim;
        DevCache { kv: (0..c.n_slots()).map(|s| z(2 * kvd * self.cap(s))).collect(), conv: (0..c.n_slots()).map(|_| z(conv_state_len(c))).collect(), len: 0, top: 0, epoch: 0, recorded: Vec::new() }
    }

    /// Start a new conversation in the same buffers. Keys need no clearing: only columns below `len` are read.
    pub fn reset(&self, cache: &mut DevCache) {
        let zero = vec![0f32; conv_state_len(&self.host.cfg)];
        cache.conv.iter().for_each(|h| self.gpu.write_f32(h, &zero));
        cache.len = 0;
        cache.top = 0;
        cache.epoch += 1;
    }

    /// Read made-up text in batches of the sizes that use kernels of their own, and forget it: a card compiles a kernel when it is first used, some ten
    /// seconds in all, and that wait belongs before the first request. Then [`DevModel::record`] (`LB_INK_GRAPH=0`: not).
    pub fn warm(&self, cache: &mut DevCache) -> R<()> {
        self.reset(cache);
        let mut seed = 1u32;
        for m in [self.batch, 40, 20, 12, 3, 1] {
            if m > self.batch || cache.len + m > self.n_ctx {
                continue;
            }
            let text: Vec<u32> = (0..m)
                .map(|_| {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (seed >> 8) % self.host.cfg.n_vocab_unpadded as u32
                })
                .collect();
            self.forward(&text, cache, true)?;
        }
        self.reset(cache);
        if std::env::var("LB_INK_GRAPH").map_or(true, |v| v.trim() != "0") {
            self.record(cache)?;
        }
        Ok(())
    }

    /// Remember this point of the conversation.
    pub fn mark(&self, cache: &DevCache) -> R<DevMark> {
        let n = conv_state_len(&self.host.cfg);
        Ok(DevMark { conv: self.gpu.read_all(cache.conv.iter().map(|h| (h.clone(), n)).collect())?, len: cache.len, epoch: cache.epoch })
    }

    /// Go back to `m`. False, and nothing changed, when it belongs to another conversation or the rings have since overwritten keys its
    /// window needs. The caller vouches that the tokens before `m.len` are still the ones in the cache.
    pub fn rewind(&self, cache: &mut DevCache, m: &DevMark) -> bool {
        let c = &self.host.cfg;
        let cap = ring(c, self.n_ctx);
        if m.epoch != cache.epoch || m.len > cache.top || (cache.top > cap && cache.top - m.len > cap - c.n_swa.min(cap)) {
            return false;
        }
        cache.conv.iter().zip(&m.conv).for_each(|(h, v)| self.gpu.write_f32(h, v));
        cache.len = m.len;
        true
    }

    /// Tokens the card takes at once.
    pub fn batch_max(&self) -> usize {
        self.batch
    }

    /// `out[t] = w x[t]` for a batch: rows of `w` from `xs` floats a token (from `xo`) to `os` floats a token (from `oo`).
    #[allow(clippy::too_many_arguments)]
    fn q8(&self, w: &Q8Mat, m: usize, x: &Handle, x_len: usize, (xo, xs): (usize, usize), out: &Handle, o_len: usize, (oo, os): (usize, usize)) {
        if m < self.share.plain {
            return w.mv(&self.gpu, x, x_len, (xo, xs), out, o_len, (oo, os), m);
        }
        let (mat, scales) = w.shared();
        let experts = self.gpu.half_read();
        self.gpu.set_half_read(self.half_attention.get());
        iq_gemm(&self.gpu, scales, &mat, m, x, x_len, xo, xs, out, o_len, oo, os, 0, 1.0);
        self.gpu.set_half_read(experts);
        self.gpu.tr("q8 shared", mat.rows);
    }

    /// The same for the small f32 matrices, in f32 on every card: a route or a gate hangs on them.
    #[allow(clippy::too_many_arguments)]
    fn small(&self, w: &IqMat, m: usize, x: &Handle, x_len: usize, (xo, xs): (usize, usize), out: &Handle, o_len: usize, (oo, os): (usize, usize)) {
        let tab = &self.ews.tab;
        if m < self.share.plain {
            return iq::qmvn(&self.gpu, tab, w, m, x, x_len, xo, xs, out, o_len, oo, os);
        }
        iq_gemm_full(&self.gpu, tab, w, m, x, x_len, xo, xs, out, o_len, oo, os);
        self.gpu.tr("f32 shared", w.rows);
    }

    /// Loop control of heads `h0 .. h0 + heads` (Q, K, V, FFN): `cur[m][rows][E]` with messages `m0 ..` into `Ws::ctl`.
    #[allow(clippy::too_many_arguments)]
    fn control(&self, cur: &Handle, rows: usize, m0: usize, t: &DevCtl, h0: usize, heads: usize, m: usize) {
        let c = &self.host.cfg;
        let (g, w, e, rank) = (&self.gpu, &self.ws, c.n_embd, c.loop_rank);
        let (msg_rows, mats) = ((c.loop_end - c.loop_start) * 4, (&t.down, &t.gain, &t.forget));
        if m < self.share.plain || rank % 32 != 0 {
            return g.ik_control(cur, rows, &w.msgs, msg_rows, m0, mats, h0, heads, &w.g, &w.ctl, m, e, rank, MIX_EPS);
        }
        g.ik_control_rows(&self.ews.tab, cur, rows, &w.msgs, msg_rows, m0, mats, h0, heads, &w.pair, &w.g, &w.ctl, m, e, rank, MIX_EPS, &self.fixed);
    }

    /// Key columns the launches of a single token at `pos` cover, in a slot that has room for all: the next power of two, so that they change seldom.
    fn span(&self, pos: usize) -> usize {
        (pos + 1).max(SPAN).next_power_of_two().min(self.n_ctx)
    }

    /// One layer as cache slot `slot` for `m` tokens; `msg_row` = first message row of this layer (loop passes 2 and up). `nblk` = depth
    /// states so far. A single token reads its position, below `span`, from `Ws::at`; `rec` takes its launches down.
    #[allow(clippy::too_many_arguments)]
    fn layer(&self, slot: usize, msg_row: Option<usize>, nblk: &mut usize, cache: &DevCache, m: usize, span: usize, rec: Option<&mut Recording>) -> R<()> {
        let c = &self.host.cfg;
        let (g, w) = (&self.gpu, &self.ws);
        let ip = c.phys(slot);
        let l = &self.layers[ip];
        let pos = cache.len;
        let (e, nh, nkv, hd, rl) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.rel_len);
        let (qd, kvd) = (nh * hd, nkv * hd);
        let blk_len = self.batch * self.blk_rows * e;
        let st_len = conv_state_len(c);

        // inputs: depth mix, loop control, norm
        let nq = if l.swa { 1 } else { 3 };
        let mut src = &w.cur;
        if let Some(q) = &l.res_query {
            if self.on("mix") { self.mix((0, *nblk), q, &w.mix, nq, m); }
            src = &w.mix;
        } else if !l.swa {
            return Err("a global first layer is not handled".into());
        }
        let mut rows = nq;
        if let Some(m0) = msg_row {
            let t = l.ctl.as_ref().ok_or("loop weights")?;
            if self.on("control") { self.control(src, nq, m0, t, 0, 3, m); }
            src = &w.ctl;
            rows = 3;
        }
        if self.on("norm") { g.q4_rms_rows_b(src, &l.inp_norm, &w.nrm, m * rows, e, nq * e, e, nq, c.eps); }
        g.tr("norms", slot);
        let (ko, vo) = if rows == 3 { (e, 2 * e) } else { (0, 0) };
        let (xl, xs) = (m * rows * e, rows * e);

        // projections
        let (hd3, all) = (2 * qd + rl * nh, 2 * qd + rl * nh + 2 * kvd);
        let pl = m * all;
        if !self.on("proj") {
        } else if rows == 1 {
            self.q8(&l.proj, m, &w.nrm, xl, (0, xs), &w.pj, pl, (0, all));
        } else {
            self.q8(&l.proj.view(0, hd3), m, &w.nrm, xl, (0, xs), &w.pj, pl, (0, all));
            self.q8(&l.proj.view(hd3, kvd), m, &w.nrm, xl, (ko, xs), &w.pj, pl, (hd3, all));
            self.q8(&l.proj.view(hd3 + kvd, kvd), m, &w.nrm, xl, (vo, xs), &w.pj, pl, (hd3 + kvd, all));
        }
        if self.on("sink+taps") { self.small(&l.sink, m, &w.nrm, xl, (0, xs), &w.sink, m * nh, (0, nh)); }
        if let (Some((k, v)), true) = (&l.dynamic, self.on("sink+taps")) {
            self.small(k, m, &w.nrm, xl, (ko, xs), &w.dy, m * 8 * nkv, (0, 8 * nkv));
            self.small(v, m, &w.nrm, xl, (vo, xs), &w.dy, m * 8 * nkv, (4 * nkv, 8 * nkv));
        }
        g.tr("sink+taps", slot);

        // keys, values, attention
        let cap = self.cap(slot);
        if !self.on("kv") {
        } else if m == 1 {
            g.ik_kv_one((&w.kv, pl - hd3), &l.kv_conv, &w.dy, l.dynamic.is_some(), &cache.conv[slot], st_len, &cache.kv[slot], nkv, cap, &w.at, c.qk_clip, c.eps);
        } else {
            g.ik_kv((&w.kv, pl - hd3, all), &l.kv_conv, &w.dy, l.dynamic.is_some(), &cache.conv[slot], st_len, &cache.kv[slot], nkv, cap, pos, m, c.qk_clip, c.eps);
        }
        let taus = if l.swa { &w.ones } else { &w.taus };
        if self.on("q") { g.ik_q((&w.q, pl), (&w.rel, pl - 2 * qd), all, &l.q_clip, &l.rel_clip, taus, nh, rl, m, c.qk_clip, c.rel_clip); }
        let window = if l.swa { c.n_swa } else { cap };
        let (q, rel, gate) = ((&w.q, pl), (&w.rel, pl - 2 * qd), (&w.gate, pl - qd));
        if !self.on("attend") {
        } else if m == 1 {
            g.ik_attend_one(q, rel, gate, &w.sink, &cache.kv[slot], &l.rel_bias, &w.lg, &w.part, &w.o, (nh, nkv, rl), &w.at, (span.min(window).min(cap), cap), c.rel_extent);
        } else if m < self.share.attention && m * nh * (pos + m).min(cap) <= self.lg_len {
            g.ik_attend(q, rel, gate, all, &w.sink, &cache.kv[slot], &l.rel_bias, &w.lg, &w.part, &w.o, (nh, nkv, rl), (pos, m, cap), (c.rel_extent, window));
        } else {
            g.ik_attend_rows(&self.ews.tab, q, rel, gate, all, &w.sink, &cache.kv[slot], &l.rel_bias, &w.qs, (&w.lg, self.lg_len), (&w.part, self.part_len), &w.o, (nh, nkv, rl), (pos, m, cap), (c.rel_extent, window), &self.fixed);
        }
        if self.on("out") { self.q8(&l.out, m, &w.o, m * qd, (0, qd), &w.a, m * e, (0, e)); }
        let push = if ip.is_multiple_of(c.attn_res_block) {
            *nblk += 1;
            (*nblk - 1) * m * e
        } else {
            NO_PUSH
        };
        if self.on("conv") { self.conv_add(&w.a, &l.post_conv, &cache.conv[slot], 3 * conv_off_attn(c), push, m); }

        // feed-forward: depth mix, loop control, norm, router, experts, conv
        if self.on("mix") { self.mix((0, *nblk), &l.ffn_query, &w.mix, 1, m); }
        let mut src = &w.mix;
        if let Some(m0) = msg_row {
            let t = l.ctl.as_ref().ok_or("loop weights")?;
            if self.on("control") { self.control(src, 1, m0 + 3, t, 3, 1, m); }
            src = &w.ctl;
        }
        let ew = &self.ews;
        if self.on("norm") { g.q4_rms_rows_b(src, &l.ffn_norm, &ew.x, m, e, e, e, 1, c.eps); }
        g.tr("norms", slot);
        if self.on("router") { self.small(&l.router, m, &ew.x, m * e, (0, e), &w.rl, m * c.n_expert, (0, c.n_expert)); }
        g.tr("router", slot);
        let k = c.n_expert_used;
        if self.on("route") { g.ik_route(&w.rl, &l.bias, &ew.ids, &ew.wts, c.n_expert, k, m, c.expert_weights_scale); }
        if l.place == Place::Home {
            let ids = if m >= self.share.experts { Some(words(&g.read_raw(vec![(ew.ids.clone(), 8 * m * k)])?.remove(0)[..8 * m * k])) } else { None };
            if self.on("experts") { ew.run(g, l.bank.as_ref().ok_or("bank")?, c, m, ids.as_deref()); }
        } else if let Some(r) = rec {
            r.close(g)?;
            r.trips.push(ip);
            self.trip(ip, m)?;
            r.open(g, false)?;
        } else {
            self.trip(ip, m)?;
        }
        if self.on("conv") { self.conv_add(&ew.y, &l.ffn_conv, &cache.conv[slot], 3 * conv_off_ffn(c), NO_PUSH, m); }
        Ok(())
    }

    /// Depth mix of states `s0 .. s0 + ns` and the current one with `rows` queries, for each of `m` tokens.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, (s0, ns): (usize, usize), query: &Handle, out: &Handle, rows: usize, m: usize) {
        let (g, w, e) = (&self.gpu, &self.ws, self.host.cfg.n_embd);
        let blk_len = self.batch * self.blk_rows * e;
        if m == 1 {
            g.ik_mix_one(&w.blk, blk_len, (s0, ns), &w.cur, query, out, rows, e, MIX_EPS);
        } else {
            g.ik_mix(&w.blk, blk_len, (s0, ns), &w.cur, query, out, rows, m, e, MIX_EPS);
        }
    }

    fn on(&self, name: &str) -> bool {
        self.skip.borrow().as_str() != name
    }

    fn conv_add(&self, x: &Handle, weights: &Handle, st: &Handle, st_off: usize, push: usize, m: usize) {
        let c = &self.host.cfg;
        let (g, w, e, blk_len) = (&self.gpu, &self.ws, c.n_embd, self.batch * self.blk_rows * c.n_embd);
        if m == 1 {
            g.ik_conv_add_one(x, weights, st, conv_state_len(c), st_off, &w.cur, &w.blk, blk_len, push, e);
        } else {
            g.ik_conv_add(x, weights, st, conv_state_len(c), st_off, &w.cur, &w.blk, blk_len, push, e, m);
        }
    }

    /// The experts of physical layer `ip` where they are kept: on the second card, or by the processor. From `ExpertWs::x` and the routes to `ExpertWs::y`.
    fn trip(&self, ip: usize, m: usize) -> R<()> {
        let c = &self.host.cfg;
        let (g, ew, l, e, k) = (&self.gpu, &self.ews, &self.layers[ip], c.n_embd, c.n_expert_used);
        let t = std::time::Instant::now();
        let mut got = g.read_raw(vec![(ew.x.clone(), 4 * m * e), (ew.ids.clone(), 8 * m * k), (ew.wts.clone(), 4 * m * k)])?;
        self.clock[0].set(self.clock[0].get() + t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        let wts = floats(&got.pop().ok_or("weights")?[..4 * m * k]);
        let ids = words(&got.pop().ok_or("ids")?[..8 * m * k]);
        let x = floats(&got.pop().ok_or("x")?[..4 * m * e]);
        let y = if l.place == Place::Far {
            let (f, fw) = self.far.as_ref().ok_or("second card")?;
            f.write_f32(&fw.x, &x);
            f.write_u32(&fw.ids, &ids);
            f.write_f32(&fw.wts, &wts);
            fw.run(f, l.bank.as_ref().ok_or("bank")?, c, m, (m >= self.share.experts).then_some(&ids[..]));
            f.read_all(vec![(fw.y.clone(), m * e)])?.remove(0)
        } else {
            let sel: Vec<Vec<usize>> = ids.chunks(2 * k).map(|t| t.iter().step_by(2).map(|&i| i as usize).collect()).collect();
            let wts: Vec<Vec<f32>> = wts.chunks(k).map(<[f32]>::to_vec).collect();
            self.host.experts(ip, &x, m, &sel, &wts)
        };
        self.clock[1].set(self.clock[1].get() + t.elapsed().as_secs_f64());
        g.write_f32(&ew.y, &y);
        Ok(())
    }

    /// Tokens at positions `cache.len ..`, in batches; `want` = return the last one's logits (`n_vocab_unpadded`).
    pub fn forward(&self, tokens: &[u32], cache: &mut DevCache, want: bool) -> R<Option<Vec<f32>>> {
        let mut at = 0;
        let mut out = None;
        while at < tokens.len() {
            let m = self.batch.min(tokens.len() - at);
            out = self.batch(&tokens[at..at + m], cache, want && at + m == tokens.len(), None)?;
            at += m;
        }
        Ok(out)
    }

    /// One batch of at most [`DevModel::batch_max`] tokens; `tap` gets `(slot, l_out[m][E])` after every slot (reads the card back each
    /// time: for checks only).
    #[allow(clippy::type_complexity)]
    pub fn batch(&self, tokens: &[u32], cache: &mut DevCache, want: bool, tap: Option<&mut dyn FnMut(usize, &[f32])>) -> R<Option<Vec<f32>>> {
        let (c, m) = (&self.host.cfg, tokens.len());
        if m == 0 || m > self.batch {
            return Err(format!("a batch of {m} tokens, the work buffers hold {}", self.batch));
        }
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= c.n_vocab_unpadded) {
            return Err(format!("token id {t} out of range (vocab {})", c.n_vocab_unpadded));
        }
        if cache.len + m > self.n_ctx {
            return Err(format!("context of {} tokens is full", self.n_ctx));
        }
        self.feed(tokens, cache.len);
        match cache.recorded.iter().find(|r| m == 1 && tap.is_none() && cache.len < r.span) {
            Some(r) => self.replay(r)?,
            None => self.walk(cache, m, self.span(cache.len), want, tap, None)?,
        }
        cache.len += m;
        cache.top = cache.top.max(cache.len);
        if !want {
            return Ok(None);
        }
        let t = std::time::Instant::now();
        let lg = self.gpu.read_all(vec![(self.ws.logits.clone(), c.n_vocab_unpadded)])?.remove(0);
        self.clock[2].set(self.clock[2].get() + t.elapsed().as_secs_f64());
        Ok(Some(lg))
    }

    /// What the launches of a batch at positions `pos ..` read.
    fn feed(&self, tokens: &[u32], pos: usize) {
        let (g, w, c) = (&self.gpu, &self.ws, &self.host.cfg);
        g.write_f32(&w.cur, &self.host.embed(tokens, None));
        g.write_f32(&w.taus, &(0..tokens.len()).map(|t| tau(pos + t, c.log_scale_floor, c.log_scale_alpha)).collect::<Vec<_>>());
        g.write_u32(&w.at, &[pos as u32]);
    }

    /// Every launch of a batch that was fed, up to the logits when they are wanted.
    #[allow(clippy::type_complexity)]
    fn walk(&self, cache: &DevCache, m: usize, span: usize, want: bool, mut tap: Option<&mut dyn FnMut(usize, &[f32])>, mut rec: Option<&mut Recording>) -> R<()> {
        let c = &self.host.cfg;
        let (g, w, e) = (&self.gpu, &self.ws, c.n_embd);
        let blk_len = self.batch * self.blk_rows * e;
        let mut nblk = 0usize;
        let mut run = |slot: usize, msg: Option<usize>, nblk: &mut usize| -> R<()> {
            self.layer(slot, msg, nblk, cache, m, span, rec.as_deref_mut())?;
            if let Some(t) = tap.as_mut() {
                t(slot, &g.read_all(vec![(w.cur.clone(), m * e)])?[0]);
            }
            Ok(())
        };
        for il in 0..c.loop_start {
            run(il, None, &mut nblk)?;
        }
        g.ik_copy(&w.cur, (m * e, 0), &w.prelude, (m * e, 0), m * e);
        let prelude_blocks = nblk;
        let nl = c.loop_end - c.loop_start;
        for pass in 0..c.loop_count {
            if pass > 0 {
                // messages of every loop layer: the states the last pass pushed after its first one, and its output
                let s0 = prelude_blocks + 1;
                self.mix((s0.min(nblk), nblk.saturating_sub(s0)), &self.msg_query, &w.msgs, nl * 4, m);
                g.ik_copy(&w.prelude, (m * e, 0), &w.cur, (m * e, 0), m * e);
                nblk = prelude_blocks;
            }
            for i in 0..nl {
                run(c.slot_of(pass, c.loop_start + i), (pass > 0).then_some(i * 4), &mut nblk)?;
            }
        }
        for il in c.loop_end..c.n_layer {
            run(il, None, &mut nblk)?;
        }
        if want {
            self.mix((0, nblk), &self.out_query, &w.x, 1, m);
            g.q4_rms_rows_b(&w.x, &self.out_norm, &w.a, m, e, e, e, 1, c.eps);
            if self.on("head") { self.head.mv(g, &w.a, m * e, ((m - 1) * e, 0), &w.logits, c.n_vocab, (0, 0), 1); }
            g.ik_softcap(&w.logits, c.n_vocab_unpadded, c.softcap);
        }
        Ok(())
    }

    /// Record a token for every length a conversation in `cache` can reach (spans of 1,024 columns, then twice as many each time), so that single tokens
    /// are replayed from now on. The conversation must be empty and is empty afterwards. False on a card that cannot record: its tokens run as before.
    pub fn record(&self, cache: &mut DevCache) -> R<bool> {
        assert!(cache.len == 0, "a recording runs made-up tokens");
        cache.recorded.clear();
        let mut span = self.span(0);
        let mut can = true;
        while can {
            let mut r = Recording { span, ..Recording::default() };
            let token = |rec: Option<&mut Recording>| -> R<()> {
                self.feed(&[0], span - 1);
                self.walk(cache, 1, span, true, None, rec)
            };
            let mut take = || -> R<()> {
                self.gpu.client.graph_prepare().map_err(|e| format!("graph_prepare: {e:?}"))?;
                token(None)?;
                r.open(&self.gpu, true)?;
                token(Some(&mut r))?;
                r.close(&self.gpu)
            };
            match take() {
                Ok(()) => cache.recorded.push(r),
                Err(e) => {
                    // the window may still be open; closing it leaves the stream as it was
                    let _ = self.gpu.client.stop_capture();
                    eprintln!("inkling2: tokens are not recorded: {e}");
                    cache.recorded.clear();
                    can = false;
                }
            }
            if span == self.n_ctx {
                break;
            }
            span = (2 * span).min(self.n_ctx);
        }
        self.reset(cache);
        Ok(can)
    }

    /// Milliseconds the main card needs for a recorded token without the steps called `name` (trips left out).
    pub fn without(&self, cache: &mut DevCache, name: &str, reps: usize) -> R<f64> {
        *self.skip.borrow_mut() = name.into();
        self.record(cache)?;
        let r = &cache.recorded[0];
        let all = || r.graphs.iter().try_for_each(|g| unsafe { g.replay() }.map_err(|e| format!("{e:?}")));
        (0..5).try_for_each(|_| all())?;
        self.sync()?;
        let t = std::time::Instant::now();
        (0..reps).try_for_each(|_| all())?;
        self.sync()?;
        let ms = t.elapsed().as_secs_f64() * 1e3 / reps as f64;
        self.skip.borrow_mut().clear();
        Ok(ms)
    }

    /// Run a recorded token on what was fed.
    fn replay(&self, r: &Recording) -> R<()> {
        for (i, graph) in r.graphs.iter().enumerate() {
            // SAFETY: as in `Recording::close`; the caller took the recording from the cache whose buffers it was made on.
            unsafe { graph.replay() }.map_err(|e| format!("replay: {e:?}"))?;
            if let Some(&ip) = r.trips.get(i) {
                self.trip(ip, 1)?;
            }
        }
        Ok(())
    }

    /// Wait until the card has done everything asked so far.
    pub fn sync(&self) -> R<()> {
        self.gpu.sync()
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The main card, and the one that helps with the experts.
    pub fn cards(&self) -> Vec<&Gpu> {
        std::iter::once(&self.gpu).chain(self.far.iter().map(|f| &f.0)).collect()
    }
}

fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Columns of a sliding-window slot's ring: the window, plus as many again so that a conversation can be taken back that far
/// ([`DevModel::rewind`]); never more than the context.
fn ring(c: &Config, n_ctx: usize) -> usize {
    (2 * c.n_swa).min(n_ctx)
}

/// Bytes of each physical layer's expert bank.
pub fn bank_bytes(m: &Model<'_>) -> Vec<usize> {
    m.layers.iter().map(|l| l.ffn_gate_up_exps.bytes.len() + l.ffn_down_exps.bytes.len()).collect()
}

/// Bytes the main card needs beside the expert banks: trunk weights, head, the caches for `n_ctx`, the work buffers of a batch, and 290 MB of slack.
pub fn trunk_bytes(m: &Model<'_>, n_ctx: usize) -> usize {
    let c = &m.cfg;
    let per: usize = m
        .layers
        .iter()
        .map(|l| [&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate, &l.attn_output, &l.attn_rel].iter().map(|w| w.bytes.len()).sum::<usize>())
        .sum();
    let ctl = (c.loop_end - c.loop_start) * 16 * c.loop_rank * 2 * c.n_embd;
    let kv: usize = (0..c.n_slots()).map(|s| 8 * c.n_head_kv * c.head_dim * if c.is_swa_slot(s) { ring(c, n_ctx) } else { n_ctx }).sum();
    per + ctl + kv + m.output.bytes.len() + (290 << 20) + batch_size(c) * TOKEN_BYTES + 6 * c.n_head * 64 * n_ctx.min(4096)
}

/// Which banks go home with `budget` bytes for them: the ones outside the loop are moved away first (one crossing a token instead of
/// one a pass), the largest first; what leaves goes to `away`.
pub fn plan(m: &Model<'_>, budget: usize, away: Place) -> Vec<Place> {
    let c = &m.cfg;
    let b = bank_bytes(m);
    let mut order: Vec<usize> = (0..c.n_layer).collect();
    order.sort_by_key(|&i| ((c.loop_start..c.loop_end).contains(&i), std::cmp::Reverse(b[i]), i));
    let mut total: usize = b.iter().sum();
    let mut out = vec![Place::Home; c.n_layer];
    for i in order {
        if total <= budget {
            break;
        }
        out[i] = away;
        total -= b[i];
    }
    out
}
