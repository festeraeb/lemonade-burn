//! The forward pass on a card (CubeCL), one token at a time. Same ops and the same 48 cache slots as the CPU driver in `model.rs`;
//! `model.rs` is the yardstick. No `ggml` activation rounding here, so compare with `LB_INK_ACT_EMU=0 LB_INK_KV_F16=0`.
//!
//! Weights are kept once per PHYSICAL layer: the three loop passes share the expert bank, so a layer that stays off the main card costs a
//! crossing per pass, and layers outside the loop are the ones to move. A bank lives on the main card ([`Place::Home`]), on a second card
//! ([`Place::Far`]), or stays in the file mapping and runs on the CPU ([`Place::Host`]); for the last two the normalised input and the
//! routes come back through the host and the expert sum goes out again.

use crate::attn::{conv_off_attn, conv_off_ffn, conv_state_len};
use crate::math::{softcap, tau, MIX_EPS};
use crate::weights::Model;
use crate::Config;
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::fp4::{self, Fp4Mat};
use lb_q4_gpu::inkling_ops::{ik_chunks, NO_PUSH};
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::q8mv::Q8Mat;
use lb_q4_gpu::{Gpu, Handle};

type R<T> = Result<T, String>;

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
        Ok(if fp4::kind_of(w.ty).is_some() {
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
    fn rows(&self) -> usize {
        match self {
            Stack::Fp4(m, _) => m.rows,
            Stack::Q8(m) => m.rows,
            Stack::Iq(m, _) => m.rows,
        }
    }
    /// `out[k*rows ..] = M[ids[2k]] . x[k*x_stride ..]` for `k < nk`.
    fn run(&self, g: &Gpu, tab: &Handle, x: &Handle, x_len: usize, x_stride: usize, ids: &Handle, nk: usize, out: &Handle) {
        match self {
            // 8 units a row is the fastest of 4, 8, 16, 32 on a P100 for both expert shapes (lb-q4-gpu/tests/fp4_routed.rs)
            Stack::Fp4(m, s) if m.kind == fp4::K_NVFP4 && m.rows % 16 == 0 => fp4::nv_multi(g, m, x, x_len, out, nk, *s, x_stride, ids, 8, g.is_cuda()),
            Stack::Q8(m) => m.multi(g, x, x_len, x_stride, out, nk, ids),
            Stack::Fp4(m, s) => fp4::qmv_multi(g, m, x, x_len, out, nk, *s, x_stride, ids),
            Stack::Iq(m, s) => iq::qmv_multi(g, tab, m, x, x_len, 0, out, nk * self.rows(), 0, nk, *s, x_stride, ids, 2 * nk),
        }
    }
}

/// The experts of one physical layer on one card.
struct Bank {
    gu: Stack,
    dn: Stack,
    sgu: Handle,
    sdn: Handle,
}

/// What a card needs to run a bank: its i-quant tables and the work buffers of one token.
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
    fn new(g: &Gpu, c: &Config) -> Self {
        let z = |n: usize| g.upload_f32(&vec![0f32; n]);
        let (e, k, f) = (c.n_embd, c.n_expert_used, c.n_ff_exp);
        ExpertWs { tab: iq::tables(g), x: z(e), ids: g.upload_u32(vec![0; 2 * k]), wts: z(k), gu: z(2 * k * f), h: z(k * f), outs: z(k * e), y: z(e) }
    }
    /// `y` = weighted expert sum of `x` for the routes in `ids` / `wts`.
    fn run(&self, g: &Gpu, b: &Bank, c: &Config) {
        let (e, k, f, ne) = (c.n_embd, c.n_expert_used, c.n_ff_exp, c.n_expert);
        b.gu.run(g, &self.tab, &self.x, e, 0, &self.ids, k, &self.gu);
        g.ik_situ(&self.gu, &self.ids, &b.sgu, &self.h, ne, k, f, c.situ_beta, c.situ_linear_beta);
        b.dn.run(g, &self.tab, &self.h, k * f, f, &self.ids, k, &self.outs);
        g.ik_wsum(&self.outs, &self.wts, &self.ids, &b.sdn, &self.y, ne, k, e);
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

/// Work buffers of one token on the main card.
struct Ws {
    cur: Handle,
    prelude: Handle,
    /// Depth states `[blk_rows][E]`.
    blk: Handle,
    mix: Handle,
    ctl: Handle,
    g: Handle,
    nrm: Handle,
    msgs: Handle,
    /// Outputs of `DevLayer::proj`, and the parts of that buffer.
    pj: Handle,
    q: Handle,
    gate: Handle,
    rel: Handle,
    kv: Handle,
    sink: Handle,
    dy: Handle,
    lg: Handle,
    part: Handle,
    o: Handle,
    a: Handle,
    x: Handle,
    rl: Handle,
    logits: Handle,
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
        let far = far.map(|f| {
            let w = ExpertWs::new(&f, c);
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
        let pj = z(2 * qd + rd + 2 * kvd);
        let part = |off: usize| pj.clone().offset_start(4 * off as u64);
        let ws = Ws {
            cur: z(e),
            prelude: z(e),
            blk: z(blk_rows * e),
            mix: z(3 * e),
            ctl: z(3 * e),
            g: z(4 * c.loop_rank),
            nrm: z(3 * e),
            msgs: z((c.loop_end - c.loop_start) * 4 * e),
            q: part(0),
            gate: part(qd),
            rel: part(2 * qd),
            kv: part(2 * qd + rd),
            pj,
            sink: z(c.n_head),
            dy: z(8 * nkv),
            lg: z(c.n_head * cap),
            part: z(c.n_head * ik_chunks(cap) * c.head_dim),
            o: z(qd),
            a: z(e),
            x: z(e),
            rl: z(c.n_expert),
            logits: z(c.n_vocab),
        };
        Ok(DevModel {
            msg_query: g.upload_f32(&msgq),
            out_query: g.upload_f32(&host.output_res_query),
            out_norm: g.upload_f32(&host.output_norm),
            head: Q8Mat::upload(g, &host.output, 1)?,
            ews: ExpertWs::new(g, c),
            ws,
            layers,
            far,
            host,
            blk_rows,
            n_ctx,
            gpu,
        })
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
        DevCache { kv: (0..c.n_slots()).map(|s| z(2 * kvd * self.cap(s))).collect(), conv: (0..c.n_slots()).map(|_| z(conv_state_len(c))).collect(), len: 0, top: 0, epoch: 0 }
    }

    /// Start a new conversation in the same buffers. Keys need no clearing: only columns below `len` are read.
    pub fn reset(&self, cache: &mut DevCache) {
        let zero = vec![0f32; conv_state_len(&self.host.cfg)];
        cache.conv.iter().for_each(|h| self.gpu.write_f32(h, &zero));
        cache.len = 0;
        cache.top = 0;
        cache.epoch += 1;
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

    /// One layer as cache slot `slot`; `msg_row` = first message row of this layer (loop passes 2 and up). `nblk` = depth states so far.
    fn layer(&self, slot: usize, msg_row: Option<usize>, nblk: &mut usize, cache: &DevCache) -> R<()> {
        let c = &self.host.cfg;
        let (g, w) = (&self.gpu, &self.ws);
        let ip = c.phys(slot);
        let l = &self.layers[ip];
        let tab = &self.ews.tab;
        let pos = cache.len;
        let (e, nh, nkv, hd, rl) = (c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.rel_len);
        let (qd, kvd, rank) = (nh * hd, nkv * hd, c.loop_rank);
        let blk_len = self.blk_rows * e;
        let msg_rows = (c.loop_end - c.loop_start) * 4;
        let st_len = conv_state_len(c);

        // inputs: depth mix, loop control, norm
        let nq = if l.swa { 1 } else { 3 };
        let mut src = &w.cur;
        if let Some(q) = &l.res_query {
            g.ik_mix(&w.blk, self.blk_rows, (0, *nblk), &w.cur, q, &w.mix, nq, e, MIX_EPS);
            src = &w.mix;
        } else if !l.swa {
            return Err("a global first layer is not handled".into());
        }
        let mut rows = nq;
        if let Some(m0) = msg_row {
            let t = l.ctl.as_ref().ok_or("loop weights")?;
            g.ik_control(src, l.swa, &w.msgs, msg_rows, m0, (&t.down, &t.gain, &t.forget), 0, 3, &w.g, &w.ctl, e, rank, MIX_EPS);
            src = &w.ctl;
            rows = 3;
        }
        g.q4_rms_rows_b(src, &l.inp_norm, &w.nrm, rows, e, nq * e, e, nq, c.eps);
        g.tr("norms", slot);
        let (ko, vo) = if rows == 3 { (e, 2 * e) } else { (0, 0) };
        let xl = 3 * e;

        // projections
        let (hd3, all) = (2 * qd + rl * nh, 2 * qd + rl * nh + 2 * kvd);
        if rows == 1 {
            l.proj.mv(g, &w.nrm, xl, 0, &w.pj, all, 0);
        } else {
            l.proj.view(0, hd3).mv(g, &w.nrm, xl, 0, &w.pj, all, 0);
            l.proj.view(hd3, kvd).mv(g, &w.nrm, xl, ko, &w.pj, all, hd3);
            l.proj.view(hd3 + kvd, kvd).mv(g, &w.nrm, xl, vo, &w.pj, all, hd3 + kvd);
        }
        iq::qmv(g, tab, &l.sink, &w.nrm, xl, 0, &w.sink, nh, 0);
        if let Some((k, v)) = &l.dynamic {
            iq::qmv(g, tab, k, &w.nrm, xl, ko, &w.dy, 8 * nkv, 0);
            iq::qmv(g, tab, v, &w.nrm, xl, vo, &w.dy, 8 * nkv, 4 * nkv);
        }
        g.tr("sink+taps", slot);

        // keys, values, attention
        let cap = self.cap(slot);
        let last = pos % cap;
        let n = (pos + 1).min(cap);
        g.ik_kv(&w.kv, &l.kv_conv, &w.dy, l.dynamic.is_some(), &cache.conv[slot], st_len, &cache.kv[slot], nkv, cap, last, c.qk_clip, c.eps);
        let ta = if l.swa { 1.0 } else { tau(pos, c.log_scale_floor, c.log_scale_alpha) };
        g.ik_q(&w.q, &w.rel, &l.q_clip, &l.rel_clip, nh, rl, c.qk_clip, c.rel_clip, ta);
        g.ik_attend(&w.q, &w.rel, &w.sink, &w.gate, &cache.kv[slot], &l.rel_bias, &w.lg, &w.part, &w.o, (nh, nkv, rl), (n, cap, last, c.rel_extent, if l.swa { c.n_swa } else { cap }));
        l.out.mv(g, &w.o, qd, 0, &w.a, e, 0);
        let push = if ip.is_multiple_of(c.attn_res_block) {
            *nblk += 1;
            (*nblk - 1) * e
        } else {
            NO_PUSH
        };
        g.ik_conv_add(&w.a, &l.post_conv, &cache.conv[slot], st_len, 3 * conv_off_attn(c), &w.cur, &w.blk, blk_len, push, e);

        // feed-forward: depth mix, loop control, norm, router, experts, conv
        g.ik_mix(&w.blk, self.blk_rows, (0, *nblk), &w.cur, &l.ffn_query, &w.mix, 1, e, MIX_EPS);
        let mut src = &w.mix;
        if let Some(m0) = msg_row {
            let t = l.ctl.as_ref().ok_or("loop weights")?;
            g.ik_control(src, true, &w.msgs, msg_rows, m0 + 3, (&t.down, &t.gain, &t.forget), 3, 1, &w.g, &w.ctl, e, rank, MIX_EPS);
            src = &w.ctl;
        }
        let ew = &self.ews;
        g.q4_rms_rows_b(src, &l.ffn_norm, &ew.x, 1, e, e, e, 1, c.eps);
        g.tr("norms", slot);
        iq::qmv(g, tab, &l.router, &ew.x, e, 0, &w.rl, c.n_expert, 0);
        g.tr("router", slot);
        g.ik_route(&w.rl, &l.bias, &ew.ids, &ew.wts, c.n_expert, c.n_expert_used, c.expert_weights_scale);
        match l.place {
            Place::Home => ew.run(g, l.bank.as_ref().ok_or("bank")?, c),
            Place::Far | Place::Host => {
                let k = c.n_expert_used;
                let ids_h = ew.ids.clone();
                let mut got = g.read_raw(vec![(ew.x.clone(), 4 * e), (ids_h, 8 * k), (ew.wts.clone(), 4 * k)])?;
                let wts = floats(&got.pop().ok_or("weights")?);
                let ids = words(&got.pop().ok_or("ids")?);
                let x = floats(&got.pop().ok_or("x")?);
                let y = if l.place == Place::Far {
                    let (f, fw) = self.far.as_ref().ok_or("second card")?;
                    f.write_f32(&fw.x, &x);
                    f.write_u32(&fw.ids, &ids);
                    f.write_f32(&fw.wts, &wts);
                    fw.run(f, l.bank.as_ref().ok_or("bank")?, c);
                    f.read_all(vec![(fw.y.clone(), e)])?.remove(0)
                } else {
                    let sel = vec![ids.iter().step_by(2).map(|&i| i as usize).collect::<Vec<_>>()];
                    self.host.experts(ip, &x, 1, &sel, &[wts])
                };
                g.write_f32(&ew.y, &y);
            }
        }
        g.ik_conv_add(&ew.y, &l.ffn_conv, &cache.conv[slot], st_len, 3 * conv_off_ffn(c), &w.cur, &w.blk, blk_len, NO_PUSH, e);
        Ok(())
    }

    /// One token at position `cache.len`; `want` = return its logits (`n_vocab_unpadded`), else only the cache moves on.
    pub fn step(&self, token: u32, cache: &mut DevCache, want: bool) -> R<Option<Vec<f32>>> {
        self.step_taps(token, cache, want, None)
    }

    /// As [`DevModel::step`]; `tap` gets `(slot, l_out)` after every slot (reads the card back each time: for checks only).
    pub fn step_taps(&self, token: u32, cache: &mut DevCache, want: bool, mut tap: Option<&mut dyn FnMut(usize, &[f32])>) -> R<Option<Vec<f32>>> {
        let c = &self.host.cfg;
        let (g, w, e) = (&self.gpu, &self.ws, c.n_embd);
        if token as usize >= c.n_vocab_unpadded {
            return Err(format!("token id {token} out of range (vocab {})", c.n_vocab_unpadded));
        }
        if cache.len >= self.n_ctx {
            return Err(format!("context of {} tokens is full", self.n_ctx));
        }
        g.write_f32(&w.cur, &self.host.embed(&[token], None));
        let mut nblk = 0usize;
        let mut run = |slot: usize, msg: Option<usize>, nblk: &mut usize| -> R<()> {
            self.layer(slot, msg, nblk, cache)?;
            if let Some(t) = tap.as_mut() {
                t(slot, &g.read_all(vec![(w.cur.clone(), e)])?[0]);
            }
            Ok(())
        };
        for il in 0..c.loop_start {
            run(il, None, &mut nblk)?;
        }
        g.ik_copy(&w.cur, (e, 0), &w.prelude, (e, 0), e);
        let prelude_blocks = nblk;
        let nl = c.loop_end - c.loop_start;
        for pass in 0..c.loop_count {
            if pass > 0 {
                // messages of every loop layer: the states the last pass pushed after its first one, and its output
                let s0 = prelude_blocks + 1;
                g.ik_mix(&w.blk, self.blk_rows, (s0.min(nblk), nblk.saturating_sub(s0)), &w.cur, &self.msg_query, &w.msgs, nl * 4, e, MIX_EPS);
                g.ik_copy(&w.prelude, (e, 0), &w.cur, (e, 0), e);
                nblk = prelude_blocks;
            }
            for i in 0..nl {
                run(c.slot_of(pass, c.loop_start + i), (pass > 0).then_some(i * 4), &mut nblk)?;
            }
        }
        for il in c.loop_end..c.n_layer {
            run(il, None, &mut nblk)?;
        }
        cache.len += 1;
        cache.top = cache.top.max(cache.len);
        if !want {
            return Ok(None);
        }
        g.ik_mix(&w.blk, self.blk_rows, (0, nblk), &w.cur, &self.out_query, &w.x, 1, e, MIX_EPS);
        g.q4_rms_rows_b(&w.x, &self.out_norm, &w.a, 1, e, e, e, 1, c.eps);
        self.head.mv(g, &w.a, e, 0, &w.logits, c.n_vocab, 0);
        let mut lg = g.read_all(vec![(w.logits.clone(), c.n_vocab_unpadded)])?.remove(0);
        softcap(&mut lg, c.softcap);
        Ok(Some(lg))
    }

    /// Wait until the card has done everything asked so far.
    pub fn sync(&self) -> R<()> {
        self.gpu.sync()
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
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

/// Bytes the main card needs beside the expert banks: trunk weights, head, the caches for `n_ctx`, and 300 MB of slack.
pub fn trunk_bytes(m: &Model<'_>, n_ctx: usize) -> usize {
    let c = &m.cfg;
    let per: usize = m
        .layers
        .iter()
        .map(|l| [&l.attn_q, &l.attn_k, &l.attn_v, &l.attn_gate, &l.attn_output, &l.attn_rel].iter().map(|w| w.bytes.len()).sum::<usize>())
        .sum();
    let ctl = (c.loop_end - c.loop_start) * 16 * c.loop_rank * 2 * c.n_embd;
    let kv: usize = (0..c.n_slots()).map(|s| 8 * c.n_head_kv * c.head_dim * if c.is_swa_slot(s) { ring(c, n_ctx) } else { n_ctx }).sum();
    per + ctl + kv + m.output.bytes.len() + (300 << 20)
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
