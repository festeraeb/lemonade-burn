//! Device forward of qwen4exp (CubeCL kernels: wgpu/Vulkan, or CUDA with the `cuda` feature), one token at a time, mirroring the CPU
//! pass in `lib.rs` op for op. Dense weights live on the card at file density; the 256 experts of each layer live in the host mmap and
//! are copied on demand into a pool of fixed-size slots (an LRU cache sized by `budget_mb`); the router's choice is read back once per
//! layer to decide which slots to fill. The n-gram table and the token embedding stay on the host (16 + 1 rows dequantised per token).
//! Attention is dense while the complete blocks fit the QSA budget (2048 cells). With a longer context (`cap` above the budget) each
//! attention layer keeps its indexer keys on the card, the block scores are read back, the host picks the blocks (`qsa::cells_from_scores`,
//! the code the CPU path uses) and the attention kernel GATHERS the selected cells: it never reads the rest of the cache.

use crate::lane::{Bank, Lane};
use crate::{Config, Hc, Layer, Mixer, Model, PleW};
use anyhow::{bail, Result};
use lb_expert_host::far::{Ask, Far, FarKnobs, Sent, Turn};
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::bar::{BarWriter, HostBuf, Mail, Place, Put};
use lb_q4_gpu::iq::{qmv, qmv_multi, qmv_pairs, qmv_silu, qmvn, qmvn_silu, qmvn_spans, tables, IqMat, NO_EXPERT};
use lb_q4_gpu::iqgemm::{iq_gemm, iq_gemm_classes, iq_gemm_grouped, iq_gemm_ready, takes_half, Groups};
use lb_q4_gpu::qsa_rows::QsaGeom;
use lb_q4_gpu::Gpu;
use lb_q4_gpu::cubecl_server::Handle;
use std::collections::HashMap;

struct DHc {
    norm: Handle,
    /// down + inject as one matrix (the file's merged tensor): one launch gives `lo` (first hc_lr outputs) and the injection logits (next hc)
    dn_inj: Option<IqMat>,
    down: IqMat,
    inject: Option<IqMat>,
    up: IqMat,
}

/// QSA indexer state of one attention layer on the card; present only when the context is longer than the selection budget.
struct DIdx {
    /// `index_q_proj`, `[idx_heads * 128]` rows
    kq: IqMat,
    /// `index_k_proj`, `[128]` rows
    kk: IqMat,
    qn: Handle,
    kn: Handle,
    /// raw keys of the current block, `[kpool][128]`
    ring: Handle,
    /// pooled key of every complete block, `[cap / kpool][128]`
    pool: Handle,
    /// the cells the layer's current token attends to (u32, `idx_top_k + kpool` entries)
    sel: Handle,
}

enum DMixer {
    Attn { q: IqMat, k: IqMat, v: IqMat, o: IqMat, qn: Handle, kn: Handle, kc: Handle, vc: Handle, ks: Option<Handle>, vs: Option<Handle>, idx: Option<DIdx> },
    Lin { qz: IqMat, qkv: IqMat, z: IqMat, ba: IqMat, conv: Handle, a: Handle, dt: Handle, norm: Handle, out: IqMat, st2: Handle, s: Handle },
}

struct DPle {
    key: IqMat,
    value: IqMat,
    nk: Handle,
    nq: Handle,
    nc: Handle,
    cw: Handle,
    hist: Handle,
}

struct DLayer {
    hc_attn: DHc,
    hc_ffn: DHc,
    mixer: DMixer,
    ple: Option<DPle>,
    /// router + shared-expert gate scalar, one F32 matrix (n_expert + 1 rows)
    rt: IqMat,
    /// shared gate + up, one matrix (2 * ff_shexp rows)
    shgu: IqMat,
    router: IqMat,
    sh_gate: IqMat,
    sh_up: IqMat,
    sh_down: IqMat,
    sh_gate_inp: IqMat,
}

/// One expert slot: gate, up and down matrices back to back.
///
/// Per-expert residency (`LB_Q4_EXPERT_MB`): the pool is split into PINNED slots, filled once from a routing-frequency profile and never
/// evicted (the hot experts), and a cold ring of LRU slots that misses stream through.
struct Slots {
    handles: Vec<Handle>,
    slot_bytes: usize,
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    used: Vec<u64>,
    pinned: Vec<bool>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
    /// hits on pinned slots (subset of `hits`)
    pub pinned_hits: u64,
    pub bytes_in: u64,
    /// host seconds spent packing + queueing miss copies
    pub fill_s: f64,
}

/// The pinned experts of one slot-path layer, packed `[expert][gate | up | down]` in one buffer, followed by `n_used` staging expert slots
/// for the token's misses. `idx[e]` = position of expert `e` in the buffer (`u32::MAX` = not pinned). One buffer a layer means the layer's
/// experts run in the same three launches as a resident layer (the host rewrites the id list with positions in this buffer).
struct PinLayer {
    h: Handle,
    words: usize,
    stride: usize,
    n: usize,
    idx: Vec<u32>,
    /// `LB_Q4_LANE=1`: the slots change hands while answering, and `class` is the layer's entry in the measured costs
    bank: Option<(Bank, usize)>,
    /// (rank, expert) named early for this layer in the running token and not on the card then
    guessed: Vec<(usize, usize)>,
    /// the buffer as the CPU sees it, when swaps are written straight into it (`LB_Q4_BAR`)
    place: Option<Place>,
    /// (expert, slot, write) on their way there
    coming: Vec<(usize, usize, Put)>,
    /// expert -> slot on the card, for its own look-up (written by the CPU directly when it can), and what stands there
    table: (Handle, Option<HostBuf>),
    shown: Vec<u32>,
}

impl PinLayer {
    /// Tell the card which experts it has now. From here until this layer's routing is back, [`Bank`] and card may only differ by experts that
    /// arrive: what the card worked with comes back with the routing.
    fn show(&mut self, g: &Gpu) {
        let Some((bank, _)) = self.bank.as_ref() else { return };
        if self.shown == bank.idx {
            return;
        }
        match &self.table {
            // SAFETY: only the look-up of this layer reads it; the one of the token before has ended (its routing was read back behind it)
            (_, Some(near)) => unsafe { near.write(0, &bank.idx) },
            (h, None) => g.write_u32(h, &bank.idx),
        }
        self.shown.clone_from(&bank.idx);
    }

    /// What has arrived in the card's memory since the last look belongs to the card from here on.
    fn settle(&mut self, il: usize, disk: Option<&mut crate::stage::Stage>) {
        if let Some((bank, _)) = self.bank.as_mut() {
            settle(bank, &mut self.coming, il, disk);
        }
    }
}

/// See [`PinLayer::settle`].
fn settle(bank: &mut Bank, coming: &mut Vec<(usize, usize, Put)>, il: usize, mut disk: Option<&mut crate::stage::Stage>) {
    coming.retain(|(e, s, put)| {
        let there = put.done();
        if there {
            bank.arrived(*e, *s);
            if let Some(d) = disk.as_deref_mut() {
                d.ram.release(il, *e);
                d.ram.on_card(il, *e);
            }
        }
        !there
    });
}

/// Expert `e` of layer `il` takes slot `s` of the layer's buffer `h`, for tokens to come. With a writer its bytes go straight into the card's
/// memory while the card and the caller go on, and the layer has it once they are there ([`PinLayer::settle`]); else through the queue.
#[allow(clippy::too_many_arguments)]
fn swap_in(m: &Model<'_>, g: &Gpu, writer: Option<&BarWriter>, (h, stride, place, coming): (&Handle, usize, Option<&Place>, &mut Vec<(usize, usize, Put)>), bank: &mut Bank, mut disk: Option<&mut crate::stage::Stage>, il: usize, e: usize, s: usize) {
    let from = expert_bytes(m, disk.as_deref(), il, e);
    match (writer, place) {
        (Some(w), Some(p)) => {
            bank.begin(s);
            // SAFETY: nothing on the card uses slot `s` until `settle`: the expert it held is not one of the tokens at work, and the launches of
            // the tokens before have ended (this layer's routing was read back behind them). `from` stays: the mapped file outlives the model,
            // a place in the RAM store is held until then, and the writer ends before both (`Drop`).
            let put = unsafe { w.put(p, s * stride, from) };
            if let Some(d) = disk.as_deref_mut() {
                d.ram.hold(il, e);
            }
            coming.push((e, s, put));
        }
        _ => {
            // queued after the launches so far, so they still read the old expert
            write_slot(g, &h.clone().offset_start((s * stride) as u64), from, stride);
            bank.put(e, s);
            if let Some(d) = disk.as_deref_mut() {
                d.ram.on_card(il, e);
            }
        }
    }
}

/// The routed experts of layer `il` that `ids` (`[2k]`: slot in the layer's buffer, or `NO_EXPERT`) says the card has: `w.cur` in, their rows of
/// `w.ey` out. The other rows stay as they are.
fn experts_on_card(m: &Model<'_>, (g, w, tab): (&Gpu, &Ws, &Handle), (h, words, stride): (&Handle, usize, usize), il: usize, ids: &Handle) {
    let (c, hl) = (&m.cfg, &m.layers[il]);
    let (ne, ff, kk) = (c.n_embd, c.ff_exp, c.n_used);
    let (pg, pu) = (per_part_b(&hl.gate_exps, c.n_expert), per_part_b(&hl.up_exps, c.n_expert));
    let mkm = |ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: h.clone(), w_words: words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
    if hl.gate_exps.ty == hl.up_exps.ty && hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert == pg {
        qmv_multi(g, tab, &mkm(hl.gate_exps.ty, 2 * ff, ne, 0), &w.cur, ne, 0, &w.eg, 2 * kk * ff, 0, kk, stride, 0, ids, 2 * kk);
        g.q4_silu_mul_gu(&w.eg, &w.eh, ff, kk);
    } else {
        qmv_multi(g, tab, &mkm(hl.gate_exps.ty, ff, ne, 0), &w.cur, ne, 0, &w.eg, kk * ff, 0, kk, stride, 0, ids, 2 * kk);
        qmv_multi(g, tab, &mkm(hl.up_exps.ty, ff, ne, pg), &w.cur, ne, 0, &w.eu, kk * ff, 0, kk, stride, 0, ids, 2 * kk);
        g.q4_silu_mul(&w.eg, &w.eu, &w.eh, kk * ff);
    }
    qmv_multi(g, tab, &mkm(hl.down_exps.ty, ne, ff, pg + pu), &w.eh, kk * ff, 0, &w.ey, kk * ne, 0, kk, stride, ff, ids, 2 * kk);
}

/// Where the bytes of one expert of one layer live on the host: gate, up, down.
type ExpertSrc<'q> = [&'q [u8]; 3];

/// Rows of `ey` from the host (`rows` ascending): they lie one after another ([token][rank][n_embd]), neighbours go in one write.
fn put_rows<'y>(g: &Gpu, ey: &Handle, ne: usize, rows: &[usize], y: &dyn Fn(usize) -> &'y [f32]) {
    let mut i = 0;
    while i < rows.len() {
        let mut j = i + 1;
        while j < rows.len() && rows[j] == rows[j - 1] + 1 { j += 1 }
        g.write_f32(&ey.clone().offset_start((rows[i] * ne * 4) as u64), &(i..j).map(|k| y(k)).collect::<Vec<_>>().concat());
        i = j;
    }
}

/// The most uses the other machine is asked for at once: 4 MB of numbers come back.
const FAR_USES: usize = 512;

/// Ask the other machine for `experts` of layer `il`, each for all the tokens of a batch that picked it (`ids[token * kk + rank]`; `act` = the
/// tokens' inputs). With the request: which of the batch's picks the rows of the answer are for.
fn ask_batch<'t>(turn: Turn<'t>, il: usize, experts: &[usize], ids: &[u32], kk: usize, act: &[f32], ne: usize) -> Option<(Sent<'t>, Vec<usize>)> {
    let picks: Vec<Vec<usize>> = experts.iter().map(|&e| (0..ids.len()).filter(|&s| ids[s] as usize == e).collect()).collect();
    // only the inputs somebody needs travel
    let mut row = vec![u32::MAX; act.len() / ne];
    let mut x: Vec<f32> = Vec::new();
    let groups: Vec<Vec<u32>> = picks.iter().map(|p| p.iter().map(|&s| {
        let t = s / kk;
        if row[t] == u32::MAX {
            row[t] = (x.len() / ne) as u32;
            x.extend_from_slice(&act[t * ne..(t + 1) * ne]);
        }
        row[t]
    }).collect()).collect();
    let to: Vec<u16> = experts.iter().map(|&e| e as u16).collect();
    let g: Vec<&[u32]> = groups.iter().map(|g| &g[..]).collect();
    let m = x.len() / ne;
    turn.send_rows(il as u16, &to, &g, &x, m).map(|s| (s, picks.concat()))
}

/// How much an expert was used lately, for the store in RAM: less than 0 when the card has it.
fn heat_of(p: &Option<PinLayer>, e: usize) -> f32 {
    match p.as_ref().and_then(|p| p.bank.as_ref()) {
        Some((b, _)) if b.idx[e] == u32::MAX => b.heat[e],
        _ => -1.0,
    }
}

/// An expert's bytes: from the store in RAM when there is one (after the disk, if need be), else from the mapped file.
fn expert_bytes<'s>(m: &Model<'s>, disk: Option<&'s crate::stage::Stage>, il: usize, e: usize) -> ExpertSrc<'s> {
    disk.and_then(|d| d.bytes(il, e, || expert_parts(m, il, e))).unwrap_or_else(|| expert_parts(m, il, e))
}

fn expert_parts<'a>(m: &Model<'a>, il: usize, e: usize) -> ExpertSrc<'a> {
    let (l, n) = (&m.layers[il], m.cfg.n_expert);
    [&l.gate_exps, &l.up_exps, &l.down_exps].map(|q| {
        let per = q.row_bytes() * q.rows / n;
        &q.bytes[e * per..(e + 1) * per]
    })
}

/// Pack gate | up | down (each part padded to 4 bytes) into the words of one slot: one host copy.
fn pack_slot(bytes: ExpertSrc<'_>, slot_bytes: usize) -> Vec<u32> {
    let mut words = vec![0u32; slot_bytes / 4];
    pack_into(bytes, &mut words);
    words
}

/// An expert's three matrices into a slot of the card, queued (from page-locked memory on CUDA).
fn write_slot(g: &Gpu, h: &Handle, bytes: ExpertSrc<'_>, slot_bytes: usize) {
    // page-locked file bytes: the card fetches the three matrices out of RAM itself
    if bytes.iter().all(|b| g.is_registered(b)) {
        let mut o = 0usize;
        for b in bytes {
            g.write_registered(h, o, b);
            o = (o + b.len()).div_ceil(4) * 4;
        }
        return;
    }
    g.write_u32_with(h, slot_bytes / 4, |w| pack_into(bytes, w));
}

fn pack_into(bytes: ExpertSrc<'_>, words: &mut [u32]) {
    let slot_bytes = words.len() * 4;
    // SAFETY: a u32 slice viewed as bytes (every bit pattern valid, alignment only relaxes); x86-64 is little endian like the file and the shaders
    let buf: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, slot_bytes) };
    let mut o = 0usize;
    for b in bytes {
        buf[o..o + b.len()].copy_from_slice(b);
        o = (o + b.len()).div_ceil(4) * 4;
    }
}

/// Buffers of an early routing (`LB_Q4_AHEAD`): a later layer's mixer and router run on this layer's streams.
struct EarlyWs {
    xn: Handle,
    lo: Handle,
    gate: Handle,
    cur: Handle,
    logits: Handle,
}

struct Ws {
    emb: Handle,
    res: Handle,
    xn: Handle,
    lo: Handle,
    gate: Handle,
    inj: Handle,
    cur: Handle,
    qf: Handle,
    kraw: Handle,
    vraw: Handle,
    aout: Handle,
    qkv: Handle,
    z: Handle,
    ba: Handle,
    logits_r: Handle,
    w8: Handle,
    sg: Handle,
    sh_g: Handle,
    sh_u: Handle,
    sh_h: Handle,
    sh_o: Handle,
    eg: Handle,
    eu: Handle,
    eh: Handle,
    ey: Handle,
    zeros: Handle,
    ple_emb: Handle,
    pkey: Handle,
    pval: Handle,
    pgated: Handle,
    pnorm: Handle,
    logits: Handle,
    pos: Handle,
    conv: Handle,
    dn_out: Handle,
    /// QSA: the token's raw indexer key `[128]` and queries `[idx_heads][128]`, and the counts `[complete blocks, selected cells]`
    ikraw: Handle,
    iq: Handle,
    cnt: Handle,
}

/// Per-token workspace of the batched forward: every buffer is `[token][stride]` with strides padded to 64 floats (256 bytes), so a
/// per-token view (`offset_start`) is a legal binding offset.
struct WsB {
    cap: usize,
    emb: Handle,
    res: Handle,
    xn: Handle,
    lo: Handle,
    gate: Handle,
    /// `cur` in half precision, eight numbers a 16-byte word ([`DevModel::hc_block_b`] says when it is there)
    cur_h: Handle,
    cur: Handle,
    qf: Handle,
    kraw: Handle,
    vraw: Handle,
    att: Handle,
    aout: Handle,
    qkv: Handle,
    ba: Handle,
    logits_r: Handle,
    sh_g: Handle,
    sh_h: Handle,
    sh_o: Handle,
    eg: Handle,
    eu: Handle,
    eh: Handle,
    ey: Handle,
    routes: Handle,
    weights: Handle,
    ple_emb: Handle,
    pkey: Handle,
    pval: Handle,
    pgated: Handle,
    pnorm: Handle,
    dn_out: Handle,
    logits: Handle,
    zeros: Handle,
    fo: Handle,
    conv: Handle,
    pos: Vec<Handle>,
    /// QSA counts `[complete blocks, selected cells]`, one buffer per token of the batch
    cnt: Vec<Handle>,
    // strides in floats
    s_lo: usize,
    s_qf: usize,
    s_kv: usize,
    s_att: usize,
    s_qkv: usize,
    s_ba: usize,
    s_rt: usize,
    s_shg: usize,
    s_shh: usize,
    s_eg: usize,
    s_eh: usize,
    s_ey: usize,
    s_dn: usize,
}

/// A snapshot of the sequence state on the card, kept in host memory: the delta-net conv / recurrent state of the 30 linear layers, the PLE
/// conv history, and the K/V cells `0..len` of the 10 attention layers. Restoring it makes the device behave as if exactly the first `len`
/// tokens had been run (the caller keeps the token ids).
///
/// A cell of the K/V cache never changes once its token has run, so a checkpoint taken later in the same sequence reads only the cells
/// after the one before it and shares the others (`KvPart`): on a long conversation a checkpoint costs what the last turn added.
pub struct DevCheckpoint {
    pub len: usize,
    lin: Vec<(Vec<f32>, Vec<f32>)>,
    ple: Vec<Vec<f32>>,
    kv: std::sync::Arc<KvPart>,
    /// QSA indexer state, one entry per attention layer when the model was built for a context beyond the selection budget (else
    /// empty): the raw keys of the current block `[kpool][128]` and the pooled keys of the complete blocks `[len / kpool][128]`
    /// (at least one block's worth). Both vectors are empty for an attention layer without an indexer.
    idx: Vec<(Vec<f32>, Vec<f32>)>,
}

/// The K/V cells `from ..` of a sequence, up to where the next part or the checkpoint ends: (K, V) of every attention layer.
struct KvPart {
    from: usize,
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    before: Option<std::sync::Arc<KvPart>>,
}

impl KvPart {
    fn bytes(&self) -> usize {
        4 * self.kv.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>()
    }
}

// a chain grows by two parts a turn: taken apart in a loop, not by one nested drop a part
impl Drop for KvPart {
    fn drop(&mut self) {
        let mut next = self.before.take();
        while let Some(mut p) = next.and_then(std::sync::Arc::into_inner) {
            next = p.before.take();
        }
    }
}

impl DevCheckpoint {
    /// The parts of the K/V cells, first cells first.
    fn parts(&self) -> Vec<&std::sync::Arc<KvPart>> {
        let mut v: Vec<_> = std::iter::successors(Some(&self.kv), |p| p.before.as_ref()).collect();
        v.reverse();
        v
    }

    /// Bytes of the state, the K/V cells shared with other checkpoints included.
    pub fn bytes(&self) -> usize {
        self.pieces().iter().map(|p| p.1).sum()
    }

    /// What this checkpoint holds in host memory, piece by piece: (an address that is the piece's own, its bytes). Checkpoints of one
    /// sequence share pieces; adding up the distinct ones gives what several checkpoints hold together.
    pub fn pieces(&self) -> Vec<(usize, usize)> {
        let own = 4 * (self.lin.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>() + self.ple.iter().map(|a| a.len()).sum::<usize>() + self.idx.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>());
        let mut v = vec![(self.lin.as_ptr() as usize, own)];
        v.extend(self.parts().iter().map(|p| (std::sync::Arc::as_ptr(p) as usize, p.bytes())));
        v
    }

    /// Bytes of the part that does not grow with the sequence (delta-net state, PLE history, the indexer's current block; always f32)
    /// and of the part that does, as f32 (K/V cells and the indexer's pooled keys).
    pub fn bytes_split(&self) -> (usize, usize) {
        let fixed = 4 * (self.lin.iter().map(|(a, b)| a.len() + b.len()).sum::<usize>() + self.ple.iter().map(|a| a.len()).sum::<usize>() + self.idx.iter().map(|(a, _)| a.len()).sum::<usize>());
        (fixed, self.bytes() - fixed)
    }

    /// Write the checkpoint to a stream (a file, a socket): "LBQ4CKP3", the K/V encoding, the four section counts, `len`, then every
    /// vector as a u64 value count plus its data. The delta-net state and the PLE history are always f32 (they do not grow with the
    /// sequence); the K/V cells go out as `enc` says. Little endian, as every file format here. Returns the bytes written.
    pub fn write_to<W: std::io::Write>(&self, w: &mut W, enc: KvEnc) -> Result<u64> {
        let mut n = 0u64;
        let mut put = |w: &mut W, b: &[u8]| -> Result<()> {
            w.write_all(b)?;
            n += b.len() as u64;
            Ok(())
        };
        put(w, b"LBQ4CKP3")?;
        let parts = self.parts();
        let n_kv = self.kv.kv.len();
        for v in [enc as u32, self.lin.len() as u32, self.ple.len() as u32, n_kv as u32, self.idx.len() as u32] {
            put(w, &v.to_le_bytes())?;
        }
        put(w, &(self.len as u64).to_le_bytes())?;
        for (a, b) in &self.lin {
            for v in [a, b] {
                put(w, &(v.len() as u64).to_le_bytes())?;
                put(w, f32_bytes(v))?;
            }
        }
        for v in &self.ple {
            put(w, &(v.len() as u64).to_le_bytes())?;
            put(w, f32_bytes(v))?;
        }
        for l in 0..n_kv {
            for which in [0, 1] {
                let xs: Vec<&Vec<f32>> = parts.iter().map(|p| if which == 0 { &p.kv[l].0 } else { &p.kv[l].1 }).collect();
                put(w, &(xs.iter().map(|x| x.len()).sum::<usize>() as u64).to_le_bytes())?;
                // a cell is 512 values, a whole number of q8_0 blocks: the parts one by one are the same bytes as in one go
                for x in xs {
                    put(w, &enc.encode(x)?)?;
                }
            }
        }
        // the indexer keys stay f32: they decide WHICH cells are read, and they are 1/32 of the K/V bytes
        for (a, b) in &self.idx {
            for v in [a, b] {
                put(w, &(v.len() as u64).to_le_bytes())?;
                put(w, f32_bytes(v))?;
            }
        }
        Ok(n)
    }

    /// Read a checkpoint written by [`DevCheckpoint::write_to`]; the K/V cells come back as f32 whatever the file's encoding was.
    pub fn read_from<R: std::io::Read>(r: &mut R) -> Result<(Self, KvEnc)> {
        let mut m = [0u8; 8];
        r.read_exact(&mut m)?;
        // "LBQ4CKP2": the conv state is canonical (live copy in both halves). "LBQ4CKP1" (first day of the format, written only by the
        // fused-kernel path) has it in half len % 2; it is made canonical here.
        // "LBQ4CKP3" adds a fourth section, the QSA indexer state (contexts beyond the selection budget).
        let v1 = &m == b"LBQ4CKP1";
        let v3 = &m == b"LBQ4CKP3";
        if !v1 && !v3 && &m != b"LBQ4CKP2" {
            bail!("not a qwen4 device checkpoint (magic {:?})", m);
        }
        let u32r = |r: &mut R| -> Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let enc = KvEnc::from_u32(u32r(r)?)?;
        let (nl, np, nk) = (u32r(r)? as usize, u32r(r)? as usize, u32r(r)? as usize);
        let ni = if v3 { u32r(r)? as usize } else { 0 };
        let u64r = |r: &mut R| -> Result<usize> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            let v = u64::from_le_bytes(b);
            // a count far beyond any real state (the largest K/V vector is 2048 x 512 values) means a damaged or foreign file
            if v > 1 << 32 {
                bail!("checkpoint vector of {v} values: damaged file");
            }
            Ok(v as usize)
        };
        let len = u64r(r)?;
        let f32v = |r: &mut R| -> Result<Vec<f32>> {
            let n = u64r(r)?;
            let mut v = vec![0f32; n];
            r.read_exact(f32_bytes_mut(&mut v))?;
            Ok(v)
        };
        let (mut lin, mut ple, mut kv) = (Vec::with_capacity(nl), Vec::with_capacity(np), Vec::with_capacity(nk));
        for _ in 0..nl {
            let (mut st, s) = (f32v(r)?, f32v(r)?);
            if v1 {
                canon_conv(&mut st, len % 2);
            }
            lin.push((st, s));
        }
        for _ in 0..np {
            ple.push(f32v(r)?);
        }
        let kvv = |r: &mut R| -> Result<Vec<f32>> {
            let n = u64r(r)?;
            let mut raw = vec![0u8; enc.encoded_len(n)?];
            r.read_exact(&mut raw)?;
            Ok(enc.decode(&raw, n))
        };
        for _ in 0..nk {
            kv.push((kvv(r)?, kvv(r)?));
        }
        let mut idx = Vec::with_capacity(ni);
        for _ in 0..ni {
            idx.push((f32v(r)?, f32v(r)?));
        }
        Ok((DevCheckpoint { len, lin, ple, kv: std::sync::Arc::new(KvPart { from: 0, kv, before: None }), idx }, enc))
    }
}

/// How the K/V cells of a checkpoint travel in a file: as they are on the card (f32), as f16 (half the bytes), or as q8_0 (blocks of 32
/// values: an f16 scale + 32 int8, 8.5 bits a value, ggml's rounding). f16 and q8_0 are lossy: the restored cache is the rounded one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum KvEnc {
    F32 = 0,
    F16 = 1,
    Q8 = 2,
}

impl KvEnc {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "f32" => KvEnc::F32,
            "f16" => KvEnc::F16,
            "q8" | "q8_0" => KvEnc::Q8,
            _ => bail!("K/V encoding {s:?}: f32, f16 or q8"),
        })
    }

    fn from_u32(v: u32) -> Result<Self> {
        Ok(match v {
            0 => KvEnc::F32,
            1 => KvEnc::F16,
            2 => KvEnc::Q8,
            _ => bail!("checkpoint K/V encoding {v}: unknown"),
        })
    }

    /// Bytes of `n` values in this encoding.
    pub fn encoded_len(self, n: usize) -> Result<usize> {
        Ok(match self {
            KvEnc::F32 => 4 * n,
            KvEnc::F16 => 2 * n,
            KvEnc::Q8 => {
                if n % 32 != 0 {
                    bail!("q8_0 needs a multiple of 32 values, got {n}");
                }
                n / 32 * 34
            }
        })
    }

    fn encode(self, x: &[f32]) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.encoded_len(x.len())?);
        match self {
            KvEnc::F32 => out.extend_from_slice(f32_bytes(x)),
            KvEnc::F16 => {
                for &v in x {
                    out.extend_from_slice(&half::f16::from_f32(v).to_bits().to_le_bytes());
                }
            }
            KvEnc::Q8 => {
                for blk in x.chunks_exact(32) {
                    let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let d = amax / 127.0;
                    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                    out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
                    for &v in blk {
                        out.push((v * id).round() as i8 as u8);
                    }
                }
            }
        }
        Ok(out)
    }

    fn decode(self, raw: &[u8], n: usize) -> Vec<f32> {
        match self {
            KvEnc::F32 => {
                let mut v = vec![0f32; n];
                f32_bytes_mut(&mut v).copy_from_slice(raw);
                v
            }
            KvEnc::F16 => raw.chunks_exact(2).map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32()).collect(),
            KvEnc::Q8 => {
                let mut v = Vec::with_capacity(n);
                for blk in raw.chunks_exact(34) {
                    let d = half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
                    v.extend(blk[2..].iter().map(|&q| q as i8 as f32 * d));
                }
                v
            }
        }
    }
}

/// Where the QSA block pick runs: on the card unless `LB_Q4_QSA_PICK=host`.
fn qsa_pick_on_card() -> bool {
    static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("LB_Q4_QSA_PICK").map(|v| v != "host").unwrap_or(true))
}

fn sel_trace_margin() -> Option<f32> {
    static M: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("LB_Q4_TRACE_SEL").ok().and_then(|v| v.parse().ok()))
}

/// `n` of the `all` floats of a buffer, from the `at`-th on.
fn cut(h: &Handle, at: usize, n: usize, all: usize) -> Handle {
    assert!(at + n <= all);
    h.clone().offset_start((at * 4) as u64).offset_end(((all - at - n) * 4) as u64)
}

/// Make both halves of a double-buffered conv state (`[2][3][ch]`) equal to the live one.
fn canon_conv(st2: &mut [f32], live: usize) {
    let h = st2.len() / 2;
    let (a, b) = st2.split_at_mut(h);
    if live == 0 {
        b.copy_from_slice(a);
    } else {
        a.copy_from_slice(b);
    }
}

/// Transpose each head's square `[k][k]` block of `[heads][k][k]` in place.
fn transpose_heads(s: &mut [f32], heads: usize, k: usize) {
    assert_eq!(s.len(), heads * k * k);
    for h in 0..heads {
        let b = h * k * k;
        for i in 0..k {
            for j in i + 1..k {
                s.swap(b + i * k + j, b + j * k + i);
            }
        }
    }
}

// f32 slices as bytes for the checkpoint file (the hosts are little endian, like every file format here)
fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

/// The model's own MTP (nextn) block on the card: one attention + MoE layer (all 256 experts resident), the `eh_proj` that merges the token
/// embedding with the trunk's stream state, and its own output head mixer. Loaded with `LB_Q4_MTP=1`.
struct DevMtp {
    layer: DLayer,
    /// the experts as two buffers (gate+up, down): one 450 MB buffer made the allocator keep a second 450 MB staging copy
    res: ResLayer,
    res_d: ResLayer,
    eh: IqMat,
    enorm: Handle,
    hnorm: Handle,
    head: DHc,
    en: Handle,
    hn: Handle,
    inp: Handle,
    hsrc: Handle,
    /// the trunk's streams `h` of the last [`SEEN`] tokens, the one at position p in row p % SEEN (a draft for p + 1 pairs with it)
    seen: Handle,
    /// the block's K/V cells hold the sequence up to here
    have: std::cell::Cell<usize>,
    /// the MTP block's own output state of the last draft step (what the next chained draft pairs with)
    hout: Handle,
}

/// Counters of [`crate::pipe::Pipe::spec_decode`].
#[derive(Default, Debug, Clone)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub replays: usize,
    /// drafts made but not checked, the chain's probability being under the floor
    pub dropped: usize,
    /// per draft position j (0-based): (accepted, tried) given the earlier drafts were accepted
    pub per_pos: Vec<(usize, usize)>,
    pub t_draft: f64,
    pub t_verify: f64,
    pub t_replay: f64,
}

/// Kept on the card by a pass that checks drafts, so that going back to any of its tokens is a few copies: per delta-net layer the conv state before
/// the pass, the conv input of its tokens and the recurrent matrix after each token; the PLE history and the indexer's raw keys before the pass.
struct SpecKeep {
    n: usize,
    /// one per layer: an attention layer's ring of raw indexer keys, in a context beyond the selection budget
    ring: Vec<Option<Handle>>,
    /// one per layer; `None` for an attention layer
    lin: Vec<Option<(Handle, Handle, Handle)>>,
    ple: Option<(Handle, Handle, usize)>,
}

/// Tokens whose streams the draft layer keeps; it is caught up at the latest when half of them wait. A multiple of nothing else.
const SEEN: usize = 64;

/// Words a draft is picked from: the first so many of the vocabulary (`LB_Q4_MTP_WORDS`).
fn mtp_words() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("LB_Q4_MTP_WORDS").ok().and_then(|v| v.parse::<usize>().ok()).map_or(131_072, |n| n.max(1024).next_multiple_of(128)))
}

/// `LB_Q4_MTP=1`: load the model's draft layer.
pub fn mtp_asked() -> bool {
    std::env::var("LB_Q4_MTP").is_ok_and(|v| v != "0")
}

/// `LB_Q4_MTP_KV_ONLY=0` runs the whole MTP block in the catch-up, as before (for comparison).
fn mtp_kv_only() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("LB_Q4_MTP_KV_ONLY").is_ok_and(|v| v == "0"))
}

/// What a batched forward returns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Want {
    /// no logits (prompt tokens nobody reads)
    None,
    /// the logits of the last token of the batch
    Last,
    /// the logits of every token of the batch, `[token][vocab]`
    All,
    /// the most likely token of every position, as u32 bit patterns, picked on the card (no logits read back)
    Argmax,
    /// as `Argmax`, and the pass can be taken back with [`DevModel::keep_first`]
    Check,
    /// as `All`, and the pass can be taken back
    CheckAll,
}

/// Rows of the batch path's logits buffer: a batch longer than this can ask for the last position only.
pub const LOGIT_ROWS: usize = 64;

/// [`LOGIT_ROWS`], or `LB_Q4_LOGIT_ROWS` for checks that compare every position of a long batch.
fn logit_rows() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LB_Q4_LOGIT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(LOGIT_ROWS).max(1))
}
/// From this many tokens a batch computes each expert once for all the slots that picked it (below, pair by pair on the card).
const GROUP_FROM: usize = 64;

/// [`GROUP_FROM`], or `LB_Q4_GROUP_FROM`.
fn group_from() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("LB_Q4_GROUP_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(GROUP_FROM))
}

/// The longest pass that is one token's work a few times over: the token and its drafts.
const SHORT: usize = 8;

/// Whether a batched pass of `n` tokens queues all its layers without a read between them. The reads are there for cards whose driver ends a long
/// chain of work, and to bound what a long batch keeps in flight. In a short pass a layer takes less than half a millisecond, and starting a read
/// in each made the same pass take between 18 and 44 ms (T10 + P100, 2026-12-27). `asked`: the depth was set by hand, so it counts.
fn short_runs_through(cuda: bool, n: usize, asked: bool) -> bool {
    cuda && n <= SHORT && !asked
}

/// `LB_Q4_BATCH_PIPE` or `LB_Q4_PIPE` is set.
fn waits_asked() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| ["LB_Q4_BATCH_PIPE", "LB_Q4_PIPE"].iter().any(|k| std::env::var_os(k).is_some()))
}

/// The portable delta-net kernels: where subgroups are neither 32 nor 64 wide, or with `LB_Q4_DN_SIMPLE=1`.
fn simple_delta_net(gpu: &Gpu) -> bool {
    std::env::var("LB_Q4_DN_SIMPLE").is_ok_and(|v| v != "0") || !gpu.use_plane || !matches!(gpu.plane_size, (32, 32) | (64, 64))
}

/// The whole-batch recurrent and attention kernels: subgroups of 32 or 64 (`LB_Q4_BATCH64=0`: not on the 64-wide ones).
fn batch_kernels(gpu: &Gpu) -> bool {
    batch_rows() && !simple_delta_net(gpu) && (gpu.plane_size.1 == 32 || std::env::var("LB_Q4_BATCH64").map(|v| v != "0").unwrap_or(true))
}

/// Card memory left free for what the kernels ask for while they run, with batches of `nb` tokens.
///
/// Measured on a P100 (2026-12-26): from here to the lowest point of a run, 0.8 GB with batches of 2,048 tokens; with 256 a card with 0.84 GB ran
/// out. Most of it is the same for every batch: the runtime's own, the compiled kernels, the first scratch buffers. `LB_Q4_SPARE_MB` sets it.
fn spare_bytes(nb: usize) -> usize {
    std::env::var("LB_Q4_SPARE_MB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(1_000_000_000 + nb * 150_000, |mb| mb * 1_000_000)
}

/// What the layers of `m` take of a card with batches of `nb` tokens, for choosing what goes where before anything is loaded. The buffers of the passes:
/// measured on a P100 (2026-12-26), 0.88 GB with batches of 256 tokens and 1.84 GB with 2,048.
pub fn need(m: &Model<'_>, nb: usize, cap: usize) -> crate::fit::Need {
    crate::fit::Need::of(m, cap, if kv_q8() { 34.0 / 32.0 } else { 4.0 }, spare_bytes(nb) + 750_000_000 + nb * 540_000, mtp_asked())
}

/// Tokens a prompt batch: `LB_Q4_BATCH` (1 to 4096; the buffers of a batch take about 0.4 MB of the card a token), by default 256 where the whole-batch kernels run and 16 elsewhere.
pub fn batch_tokens(gpu: &Gpu) -> usize {
    let d = if batch_kernels(gpu) { 256 } else { 16 };
    std::env::var("LB_Q4_BATCH").ok().and_then(|v| v.parse().ok()).unwrap_or(d).clamp(1, 4096)
}

/// `LB_Q4_BATCH_OLD=1`: the batch path of round 6 (token-by-token recurrent and attention kernels, no GEMM), for comparisons.
fn batch_rows() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("LB_Q4_BATCH_OLD").is_none())
}

/// Whether the tiled GEMM is the fastest for `n` tokens. Its time hardly grows until the tiles are full, that of the other kernels grows with every
/// token: so it takes over at a number of tokens times rows. CUDA: against the 4-token matvec (T10, 2026-12-12). Vulkan: against one launch of `spans`
/// for all tokens where that takes the format, else against the 4-token matvec (MI25 and RX 6700 XT, 2026-12-25; both `qwen4-gemm-check`).
fn gemm_pays(g: &Gpu, m: &IqMat, n: usize) -> bool {
    batch_rows()
        && if g.is_cuda() {
            n >= if m.cols <= 256 { 8 } else if m.cols <= 512 { 16 } else if m.cols <= 4096 { 64 } else { 128 }
        } else if !lb_q4_gpu::spans::fits(m) {
            n >= 32
        } else {
            n >= 8 && n * m.rows >= if m.kind == lb_q4_gpu::iq::K_F32 { 24_000 } else if m.cols <= 256 { 230_000 } else { 80_000 }
        }
}

/// `n` token rows through a matrix by the fastest kernel for them.
#[allow(clippy::too_many_arguments)]
fn mm(g: &Gpu, tab: &Handle, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    if gemm_pays(g, m, n) {
        iq_gemm(g, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0);
    } else if n == 1 || !batch_rows() || !qmvn_spans(g, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 0, 1.0) {
        qmvn(g, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride);
    }
}

/// [`mm`], from `xh` (the same rows in half precision) where they are there and the product takes them.
#[allow(clippy::too_many_arguments)]
fn mmc(g: &Gpu, tab: &Handle, xh: Option<&Handle>, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize) {
    match xh {
        Some(xh) if gemm_pays(g, m, n) && takes_half(g, m) => iq_gemm_ready(g, tab, m, n, xh, out, out_len, o_off, o_stride),
        _ => mm(g, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride),
    }
}

/// As [`mm`] with `silu(x * scale)` on the activations.
#[allow(clippy::too_many_arguments)]
fn mm_silu(g: &Gpu, tab: &Handle, m: &IqMat, n: usize, x: &Handle, x_len: usize, x_off: usize, x_stride: usize, out: &Handle, out_len: usize, o_off: usize, o_stride: usize, scale: f32) {
    if gemm_pays(g, m, n) {
        iq_gemm(g, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 1, scale);
    } else if n == 1 || !batch_rows() || !qmvn_spans(g, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, 1, scale) {
        qmvn_silu(g, tab, m, n, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride, scale);
    }
}

fn pad64(n: usize) -> usize {
    n.div_ceil(64) * 64
}

/// `LB_Q4_PROF=1`: synchronise after every phase and add up the wall time per phase (distorts the total, shows where it goes).
#[derive(Default)]
pub struct Prof {
    pub on: bool,
    /// hand the queued launches to the device thread at every phase end, so the card works while the host encodes the next phase
    /// (`LB_Q4_FLUSH=1`; on with `LB_Q4_LANE=1` unless `LB_Q4_FLUSH=0`)
    pub flush: bool,
    /// device timestamps per phase (`LB_Q4_GPUPROF=1`, with LB_Q4_PROF=1 for the waits)
    gpu_on: bool,
    gwin: Option<lb_q4_gpu::GpuWindow>,
    gpend: Vec<(&'static str, lb_q4_gpu::GpuDur)>,
    last: Option<std::time::Instant>,
    pub t: Vec<(&'static str, f64, u64)>,
    n: u64,
}

impl Prof {
    fn mark(&mut self, g: &Gpu, name: &'static str) {
        if !self.on {
            if self.flush {
                g.flush_queue();
            }
            return;
        }
        let _ = g.sync();
        if self.gpu_on {
            if let Some(w) = self.gwin.take() {
                if let Some(d) = g.gprof_end(w) {
                    self.gpend.push((name, d));
                }
            }
            self.gwin = g.gprof_start();
        }
        if std::env::var_os("LB_Q4_TRACE").is_some() {
            self.n += 1;
            eprintln!("trace {} {}", self.n, name);
        }
        let now = std::time::Instant::now();
        if let Some(l) = self.last {
            let d = (now - l).as_secs_f64();
            match self.t.iter_mut().find(|e| e.0 == name) {
                Some(e) => {
                    e.1 += d;
                    e.2 += 1;
                }
                None => self.t.push((name, d, 1)),
            }
        }
        self.last = Some(std::time::Instant::now());
    }
    fn add(&mut self, name: &'static str, d: f64) {
        if !self.on {
            return;
        }
        match self.t.iter_mut().find(|e| e.0 == name) {
            Some(e) => {
                e.1 += d;
                e.2 += 1;
            }
            None => self.t.push((name, d, 1)),
        }
    }
    pub fn reset(&mut self) {
        self.t.clear();
        self.last = None;
        // device times of the passes before the reset are not part of the next report either
        self.gpend.clear();
    }
    pub fn gpu_report(&mut self, tokens: usize) -> String {
        let mut t: Vec<(&'static str, f64, u64)> = Vec::new();
        for (name, d) in std::mem::take(&mut self.gpend) {
            if let Some(x) = d.secs() {
                match t.iter_mut().find(|e| e.0 == name) {
                    Some(e) => { e.1 += x; e.2 += 1; }
                    None => t.push((name, x, 1)),
                }
            }
        }
        let tot: f64 = t.iter().map(|e| e.1).sum();
        let mut s = format!("device time per phase over {tokens} tokens, {:.1} ms/token in total:\n", tot * 1e3 / tokens as f64);
        for (n, d, k) in t {
            s += &format!("  {:<16} {:>7.2} ms/token  {:>5.1}%  {:>6.1} us/call ({k} calls)\n", n, d * 1e3 / tokens as f64, 100.0 * d / tot, d * 1e6 / k as f64);
        }
        s
    }
    pub fn report(&self, tokens: usize) -> String {
        let tot: f64 = self.t.iter().map(|e| e.1).sum();
        let mut o = format!("profile over {tokens} tokens, {:.1} ms/token total (synchronised after every phase):\n", tot * 1e3 / tokens as f64);
        for (n, d, c) in &self.t {
            o += &format!("  {n:14} {:7.2} ms/token  {:5.1}%  ({c} calls)\n", d * 1e3 / tokens as f64, 100.0 * d / tot);
        }
        o
    }
}

/// What the processor makes for a batch: the n-gram rows (4096 values a token) and the token embeddings.
pub struct HostIn {
    pub pos0: usize,
    pub n: usize,
    ple: Option<Vec<f32>>,
    emb: Option<Vec<f32>>,
}

impl HostIn {
    fn new(m: &Model<'_>, table: &crate::ple::TableRows, toks: &[u32], pos0: usize, tokens: &[u32], ple: bool, emb: bool) -> Self {
        Self::make(m, |t, w, o| table.read(t, w, o), toks, pos0, tokens, ple, emb)
    }

    /// With the table read from the file, on any thread. `tokens` up to and including the last of `toks`, as for `forward_batch`.
    pub fn from_file(m: &Model<'_>, toks: &[u32], pos0: usize, tokens: &[u32], ple: bool) -> Self {
        Self::make(m, crate::ple::read_file, toks, pos0, tokens, ple, true)
    }

    fn make(m: &Model<'_>, read: impl Fn(&QuantMat<'_>, &[usize], &mut [f32]), toks: &[u32], pos0: usize, tokens: &[u32], ple: bool, emb: bool) -> Self {
        let (c, n) = (&m.cfg, toks.len());
        let ple = match (&c.ple, &m.ple_table, ple) {
            (Some(p), Some(t), true) => {
                let mut e = vec![0f32; n * 4096];
                // one request for the whole batch; a token's rows are packed at the start of its 4096 values
                let want: Vec<usize> = (0..n).flat_map(|i| crate::ple::rows(p, &tokens[..=pos0 + i])).collect();
                let w = p.n_heads() * p.dim;
                let mut got = vec![0f32; want.len() * p.dim];
                read(t, &want, &mut got);
                for (src, dst) in got.chunks_exact(w).zip(e.chunks_exact_mut(4096)) {
                    dst[..w].copy_from_slice(src);
                }
                Some(e)
            }
            _ => None,
        };
        let emb = emb.then(|| {
            let mut e = vec![0f32; n * c.n_embd];
            let places = m.pics.places(&tokens[..pos0 + n]);
            for (i, (&t, row)) in toks.iter().zip(e.chunks_exact_mut(c.n_embd)).enumerate() {
                m.embed(t, pos0 + i, places.as_ref(), row);
            }
            e
        });
        HostIn { pos0, n, ple, emb }
    }
}

/// All 256 experts of a layer on the card, `[expert][gate | up | down]`, each part 4-byte aligned.
struct ResLayer {
    h: Handle,
    words: usize,
    stride: usize,
    off: [usize; 3],
}

pub struct DevModel<'m, 'a> {
    pub prof: Prof,
    /// wait for the card after every n-th resident layer: a chain of all 18 unsynchronised resident layers hangs a gfx job on the MI25 (RADV, both
    /// cards), 9 or fewer is fine; `LB_Q4_SYNC_EVERY=0` turns it off
    sync_every: Option<usize>,
    /// layers the host runs ahead in a batched pass before it waits for the card (`LB_Q4_BATCH_PIPE`, else `LB_Q4_PIPE`, else 2; 0: it
    /// waits after every layer)
    batch_pipe: usize,
    /// wall time between two waits on the card (the longest is what amdgpu's 10 s job timeout sees)
    job_last: std::cell::Cell<Option<std::time::Instant>>,
    pub job_max: std::cell::Cell<f64>,
    /// the n-gram table: the mapped file, or a card that holds it (`LB_Q4_TABLE`)
    table: crate::ple::TableRows,
    next_in: Option<HostIn>,
    /// where the cells of the sequence are, when it has pictures in it (as of the last pass of the trunk)
    places: std::cell::RefCell<Option<crate::pics::Places>>,
    /// Set by the pipe: a stage before the last leaves its streams in `out` as the runtime read them, and returns nothing.
    pub keep_out: bool,
    pub out: Option<lb_q4_gpu::Bytes>,
    /// seconds spent inside the per-resident-layer wait (the rest of a token is host-side encoding plus GPU time already overlapped)
    pub wait_s: std::cell::Cell<f64>,
    /// wall seconds in resident layers / in slot-path layers (all tokens so far)
    pub layer_s: [std::cell::Cell<f64>; 4],
    /// the first `res.len()` layers of this card's range have every expert on the card; the rest use the slot cache
    res: Vec<ResLayer>,
    m: &'m Model<'a>,
    gpu: Gpu,
    tab: Handle,
    /// the trunk layers this card runs, `l0..l1` (all of them unless the model is split across cards: [`crate::pipe::Pipe`]);
    /// `layers[i]` is trunk layer `l0 + i`
    l0: usize,
    l1: usize,
    layers: Vec<DLayer>,
    /// output mixer and head: only on the card that runs the last layer
    head: Option<DHc>,
    output: Option<IqMat>,
    /// the output head for the native-layout Q5_K kernel, on `output`'s own buffer (`LB_Q4_HEAD_NATIVE`, set by the card's profile):
    /// the one-token path's logits come from it
    head_nat: Option<lb_q4_gpu::GpuQ5KNative>,
    ws: Ws,
    early: EarlyWs,
    /// RAM as a cache of the experts on the disk, when they do not all fit (`LB_Q4_RAM_MB`)
    disk: Option<crate::stage::Stage>,
    /// `(buffer, slots)`: a batch's experts that are not on the card, one buffer for all layers (with `lane`)
    stage: Option<(Handle, usize)>,
    side: lb_q4_gpu::SideStream,
    wb: WsB,
    mtp: Option<DevMtp>,
    /// what a rejected draft needs to go back: made by the first speculative pass (`SpecKeep`)
    keep: Option<SpecKeep>,
    /// `(position, tokens)` of the last `spec_step` pass
    pub(crate) last_pass: Option<(usize, usize)>,
    slots: Slots,
    pins: Vec<Option<PinLayer>>,
    /// measured costs of a miss and the CPU side (`LB_Q4_LANE=1`)
    lane: Option<Lane>,
    /// writes swapped-in experts into the card's memory; ends before the buffers, the RAM store and the mapped file do
    writer: Option<BarWriter>,
    /// the experts' rows of a batch (`wb.ey`) and the further experts of a batch (`stage`) as the CPU sees them, when it writes there itself
    rows_at: Option<Place>,
    stage_at: Option<Place>,
    pin_routes: Handle,
    /// where the CPU writes straight into the card's memory what a layer waits for: which slot each routed expert is in (`[2k]`, as `pin_routes`)
    /// and the rows of the experts it computed (`[k][n_embd]`)
    near: Option<(HostBuf, HostBuf)>,
    /// the card looks up itself which of a layer's routed experts it has and starts on them behind the router, before the CPU knows the routing
    /// (`LB_Q4_LOOKUP=0`: the CPU tells it)
    lookup: bool,
    /// what it found: `[2k]`, slots or `NO_EXPERT`
    card_pos: Handle,
    /// where a layer tells the CPU its routing while the card works on. The launches of the layer after it are put together meanwhile and go out
    /// when the CPU has done its part (`LB_Q4_FLOW=0`: they are begun when the routing has been read back)
    mail: Option<Mail>,
    /// routing counts of the slot-path layers `[layer][expert]` (always on; saved to `LB_Q4_PROFILE_OUT` at drop)
    counts: std::cell::RefCell<Vec<u32>>,
    n_expert: usize,
    simple_dn: bool,
    /// (token, layer) attention steps that went through the QSA selection (gather) so far
    pub qsa_tokens: std::cell::Cell<u64>,
    cap: usize,
    pub dense_bytes: usize,
    /// host seconds per phase of `forward_batch` (ple, hc blocks, mixers, route+shared, resident experts, slot layers, waits, head)
    pub bprof: [std::cell::Cell<f64>; 10],
}

/// What the input of an expert is multiplied with: gate and up as one matrix of `2 ff` rows where they have one format and lie side by side (`up` begins
/// where `gate` ends), else each on its own. With each the rows of an expert's `[gate | up]` that come before it.
fn gate_up(hl: &Layer<'_>, h: &Handle, words: usize, (ff, ne): (usize, usize), gate: usize, up: usize) -> Vec<(IqMat, usize)> {
    let m = |ty: GgmlType, rows: usize, off: usize| IqMat { w: h.clone(), w_words: words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols: ne, row_bytes: ty.row_bytes(ne).unwrap(), w_off: off };
    let (tg, tu) = (hl.gate_exps.ty, hl.up_exps.ty);
    if tg == tu && up == gate + ff * tg.row_bytes(ne).unwrap() {
        vec![(m(tg, 2 * ff, gate), 0)]
    } else {
        vec![(m(tg, ff, gate), 0), (m(tu, ff, up), ff)]
    }
}

fn per_part_b(q: &QuantMat<'_>, n_expert: usize) -> usize {
    (q.row_bytes() * q.rows / n_expert).div_ceil(4) * 4
}

fn lb_q4_gpu_zeros(gpu: &Gpu, n: usize) -> Handle {
    zeros(gpu, n)
}

fn zeros(gpu: &Gpu, n: usize) -> Handle {
    gpu.upload_f32(&vec![0f32; n])
}

fn f32h(gpu: &Gpu, v: &[f32]) -> Handle {
    gpu.upload_f32(v)
}

fn f32mat(gpu: &Gpu, v: &[f32], rows: usize, cols: usize) -> Result<IqMat> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    IqMat::upload(gpu, GgmlType::F32, rows, cols, &bytes).map_err(|e| anyhow::anyhow!(e))
}

fn up(gpu: &Gpu, w: &QuantMat<'_>, bytes: &mut usize) -> Result<IqMat> {
    let m = IqMat::upload(gpu, w.ty, w.rows, w.cols, w.bytes).map_err(|e| anyhow::anyhow!(e))?;
    *bytes += m.bytes_on_device();
    Ok(m)
}

fn view(m: &IqMat, row0: usize, rows: usize) -> IqMat {
    IqMat { rows, w_off: m.w_off + row0 * m.row_bytes, ..m.clone() }
}

fn up_hc(gpu: &Gpu, h: &Hc<'_>, bytes: &mut usize) -> Result<DHc> {
    *bytes += h.norm.len() * 4;
    if let Some(i) = &h.inject {
        let comb = [h.down.bytes, i.bytes].concat();
        let m = IqMat::upload(gpu, h.down.ty, h.down.rows + i.rows, h.down.cols, &comb).map_err(|e| anyhow::anyhow!(e))?;
        *bytes += m.bytes_on_device();
        return Ok(DHc { norm: f32h(gpu, &h.norm), down: view(&m, 0, h.down.rows), inject: Some(view(&m, h.down.rows, i.rows)), dn_inj: Some(m), up: up(gpu, &h.up, bytes)? });
    }
    Ok(DHc { norm: f32h(gpu, &h.norm), down: up(gpu, &h.down, bytes)?, inject: None, dn_inj: None, up: up(gpu, &h.up, bytes)? })
}

impl Slots {
    fn new(gpu: &Gpu, n: usize, slot_bytes: usize) -> Self {
        let handles = (0..n).map(|_| gpu.alloc(slot_bytes)).collect();
        Slots { handles, slot_bytes, map: HashMap::new(), owner: vec![None; n], used: vec![0; n], pinned: vec![false; n], tick: 0, hits: 0, misses: 0, pinned_hits: 0, bytes_in: 0, fill_s: 0.0 }
    }

    /// Fill slot `s` with `key` and pin it (never evicted).
    fn pin(&mut self, gpu: &Gpu, s: usize, key: (usize, usize), bytes: ExpertSrc<'_>) {
        gpu.write_u32_owned(&self.handles[s], pack_slot(bytes, self.slot_bytes));
        self.owner[s] = Some(key);
        self.map.insert(key, s);
        self.pinned[s] = true;
        self.bytes_in += self.slot_bytes as u64;
    }

    /// The slots holding the experts `ids` of layer `il` (in order, duplicates allowed), filling the missing ones from the host bytes
    /// (`src(e)`). The slots of the set are not evicted by each other. The misses are packed on all cores, then queued together.
    fn ensure_set<'q>(&mut self, gpu: &Gpu, il: usize, ids: &[usize], src: &(dyn Fn(usize) -> ExpertSrc<'q> + Sync)) -> Vec<usize> {
        use rayon::prelude::*;
        let t0 = std::time::Instant::now();
        let mut out = vec![usize::MAX; ids.len()];
        let mut protect: Vec<usize> = Vec::new();
        let mut miss: Vec<usize> = Vec::new(); // distinct missing experts
        for (i, &e) in ids.iter().enumerate() {
            self.tick += 1;
            if let Some(&s) = self.map.get(&(il, e)) {
                self.used[s] = self.tick;
                self.hits += 1;
                if self.pinned[s] {
                    self.pinned_hits += 1;
                }
                out[i] = s;
                if !protect.contains(&s) {
                    protect.push(s);
                }
            } else if !miss.contains(&e) {
                self.misses += 1;
                miss.push(e);
            } else {
                self.hits += 1;
            }
        }
        let mut victim_of: Vec<(usize, usize)> = Vec::new(); // (expert, slot)
        for &e in &miss {
            let s = (0..self.handles.len())
                .filter(|i| !self.pinned[*i] && !protect.contains(i))
                .min_by_key(|&i| (self.owner[i].is_some(), self.used[i]))
                .expect("a free cold slot: raise LB_Q4_COLD_SLOTS");
            if let Some(old) = self.owner[s] {
                self.map.remove(&old);
            }
            self.owner[s] = Some((il, e));
            self.map.insert((il, e), s);
            self.tick += 1;
            self.used[s] = self.tick;
            protect.push(s);
            victim_of.push((e, s));
        }
        let sb = self.slot_bytes;
        if gpu.has_pinned() {
            for (e, s) in &victim_of {
                write_slot(gpu, &self.handles[*s], src(*e), sb);
            }
        } else {
            let packed: Vec<Vec<u32>> = victim_of.par_iter().map(|&(e, _)| pack_slot(src(e), sb)).collect();
            for ((_, s), w) in victim_of.iter().zip(packed) {
                gpu.write_u32_owned(&self.handles[*s], w);
            }
        }
        self.bytes_in += (sb * victim_of.len()) as u64;
        for (i, &e) in ids.iter().enumerate() {
            if out[i] == usize::MAX {
                out[i] = self.map[&(il, e)];
            }
        }
        self.fill_s += t0.elapsed().as_secs_f64();
        out
    }
}

impl EarlyWs {
    /// Every buffer, for [`DevModel::recover`].
    fn all(&self) -> Vec<&Handle> {
        let EarlyWs { xn, lo, gate, cur, logits } = self;
        vec![xn, lo, gate, cur, logits]
    }
}

impl Ws {
    /// Every buffer, for [`DevModel::recover`].
    fn all(&self) -> Vec<&Handle> {
        let Ws { emb, res, xn, lo, gate, inj, cur, qf, kraw, vraw, aout, qkv, z, ba, logits_r, w8, sg, sh_g, sh_u, sh_h, sh_o, eg, eu, eh, ey, zeros, ple_emb, pkey, pval, pgated, pnorm, logits, pos, conv, dn_out, ikraw, iq, cnt } = self;
        vec![emb, res, xn, lo, gate, inj, cur, qf, kraw, vraw, aout, qkv, z, ba, logits_r, w8, sg, sh_g, sh_u, sh_h, sh_o, eg, eu, eh, ey, zeros, ple_emb, pkey, pval, pgated, pnorm, logits, pos, conv, dn_out, ikraw, iq, cnt]
    }
}

impl WsB {
    /// Every buffer, for [`DevModel::recover`].
    fn all(&self) -> Vec<&Handle> {
        let WsB { emb, res, xn, lo, gate, cur_h, cur, qf, kraw, vraw, att, aout, qkv, ba, logits_r, sh_g, sh_h, sh_o, eg, eu, eh, ey, routes, weights, ple_emb, pkey, pval, pgated, pnorm, dn_out, logits, zeros, fo, conv, pos, cnt, .. } = self;
        let mut v = vec![emb, res, xn, lo, gate, cur_h, cur, qf, kraw, vraw, att, aout, qkv, ba, logits_r, sh_g, sh_h, sh_o, eg, eu, eh, ey, routes, weights, ple_emb, pkey, pval, pgated, pnorm, dn_out, logits, zeros, fo, conv];
        v.extend(pos);
        v.extend(cnt);
        v
    }
}

impl<'m, 'a> DevModel<'m, 'a> {
    /// Upload the dense weights and size the expert slot pool to `budget_mb` MB (at least 8 slots).
    pub fn new(m: &'m Model<'a>, gpu: Gpu, cap: usize, budget_mb: usize) -> Result<Self> {
        Self::new_range(m, gpu, cap, budget_mb, 0..m.cfg.n_layer)
    }

    /// Page-lock the part of the model file that holds the experts of `layers`, so a copy to the card needs no host copy (CUDA only;
    /// `LB_NO_REGISTER=1` = never). Not when that would leave the machine less than `LB_LOCK_LEAVE_GB` (6) of memory.
    #[cfg(feature = "cuda")]
    fn lock_experts(gpu: &Gpu, layers: &[crate::Layer<'a>]) -> bool {
        let ends = layers.iter().flat_map(|l| [l.gate_exps.bytes, l.up_exps.bytes, l.down_exps.bytes]).map(|b| b.as_ptr_range());
        let (lo, hi) = ends.fold((usize::MAX, 0), |(lo, hi), r| (lo.min(r.start as usize), hi.max(r.end as usize)));
        let leave = std::env::var("LB_LOCK_LEAVE_GB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(6) << 30;
        // the file's own pages count as available: what matters is what the lock leaves for everything else
        let avail = std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<usize>().ok()).unwrap_or(0) << 10;
        if hi <= lo || std::env::var_os("LB_NO_REGISTER").is_some() || avail < (hi - lo) + leave {
            eprintln!("qwen4 device: experts not page-locked ({:.1} GB wanted, {:.1} GB available)", hi.saturating_sub(lo) as f64 / 1e9, avail as f64 / 1e9);
            return false;
        }
        let t = std::time::Instant::now();
        // SAFETY: the range runs from the first to the last expert byte of one read-only file mapping, borrowed for 'a, which outlives this
        // model and its `Gpu`; nothing writes it. (Experts split over several files are refused by the driver as an unmapped range.)
        match unsafe { gpu.register_mapping(std::slice::from_raw_parts(lo as *const u8, hi - lo)) } {
            Ok(n) => {
                eprintln!("qwen4 device: page-locked {:.1} GB of experts in {:.1} s; the card fetches them from RAM itself", n as f64 / 1e9, t.elapsed().as_secs_f64());
                true
            }
            Err(e) => {
                eprintln!("qwen4 device: experts not page-locked: {e}");
                false
            }
        }
    }
    #[cfg(not(feature = "cuda"))]
    fn lock_experts(_: &Gpu, _: &[crate::Layer<'a>]) -> bool {
        false
    }

    /// As [`new`](Self::new) for the trunk layers `range` only (one stage of a [`crate::pipe::Pipe`]): the first stage embeds the token, the
    /// last holds the output mixer and head; a stage that does not end the model returns its hyper-connection streams (`hc_dim` floats per
    /// token) from `forward_opt` / `forward_batch` instead of logits, and one that does not start it reads them from [`set_res`](Self::set_res).
    /// The budget, `LB_Q4_RES` and `LB_Q4_SLOTS` apply to this card's layers.
    pub fn new_range(m: &'m Model<'a>, gpu: Gpu, cap: usize, budget_mb: usize, range: std::ops::Range<usize>) -> Result<Self> {
        let c = &m.cfg;
        if range.start >= range.end || range.end > c.n_layer {
            bail!("layer range {range:?} of {} layers", c.n_layer);
        }
        let (l0, l1) = (range.start, range.end);
        let last = l1 == c.n_layer;
        let asked_mb = budget_mb;
        let before = gpu.free_memory();
        let mb = |b: usize| b / 1_000_000;
        // a first figure for the RAM that the experts off the card will want; the real one is taken when everything else is on the card
        let budget_mb = match before {
            Some((free, _)) => {
                let fixed = need(m, batch_tokens(&gpu), cap).card(l0..l1, false);
                if fixed > free {
                    bail!("{}: layers {l0}..{l1} need {} MB before any expert, {} MB is free: a shorter context (--ctx), a smaller LB_Q4_BATCH, fewer layers on this card, or stop what else uses it", gpu.profile.key.name, mb(fixed), mb(free));
                }
                mb(crate::fit::room(free, fixed, asked_mb * 1_000_000))
            }
            None => if asked_mb == 0 { 9000 } else { asked_mb },
        };
        // With a context beyond the QSA budget the MTP block attends to every cell (its own indexer is not run): it only drafts, the trunk checks.
        let tab = tables(&gpu);
        // the n-gram table is read at 16 random rows per token from an 11.5 GB mmap: cold, every row is a page fault that goes to the
        // disk (measured 106 ms/token). Read it through once so the rows come from the page cache (`LB_Q4_NOWARM=1` skips).
        // Only the card holding the PLE layer reads it.
        let has_ple = m.layers[l0..l1].iter().any(|l| l.ple.is_some());
        // With the table on a card (`LB_Q4_TABLE`) there is nothing to read: the point is to leave that RAM free.
        let table = crate::ple::TableRows::open(m.ple_table.as_ref().filter(|_| has_ple))?;
        // Not when RAM is too short for it and the experts that will not be on the card: an expert from the disk costs more than the rows.
        let off_card = m.layers[l0..l1].iter().map(|l| l.gate_exps.bytes.len() + l.up_exps.bytes.len() + l.down_exps.bytes.len()).sum::<usize>().saturating_sub(budget_mb * 1_000_000);
        let roomy = |t: &QuantMat<'_>| {
            let (room, want) = (crate::stage::room(), t.bytes.len() + off_card + (2 << 30));
            if room < want {
                eprintln!("qwen4 device: the n-gram table stays on the disk: it and the experts want {:.1} GB of RAM, there is room for {:.1} GB", want as f64 / 1e9, room as f64 / 1e9);
            }
            room >= want
        };
        if let (Some(t), true) = (m.ple_table.as_ref().filter(|_| std::env::var_os("LB_Q4_NOWARM").is_none()), has_ple && !table.is_far()) {
            if roomy(t) {
                use rayon::prelude::*;
                let t0 = std::time::Instant::now();
                let sum: u64 = t.bytes.par_chunks(1 << 24).map(|ch| ch.iter().step_by(4096).fold(0u64, |a, &b| a + b as u64)).sum();
                eprintln!("qwen4 device: n-gram table read through in {:.1}s ({})", t0.elapsed().as_secs_f64(), sum & 1);
            }
        }
        let mut bytes = 0usize;
        let mut layers = Vec::new();
        let (nkv, hd, ch) = (c.n_head_kv, c.head_dim, c.conv_channels());
        for il in l0..l1 {
            layers.push(build_dlayer(&gpu, c, &m.layers[il], il, cap, &mut bytes)?);
        }
        let (head, output) = if last { (Some(up_hc(&gpu, &m.head, &mut bytes)?), Some(up(&gpu, &m.output, &mut bytes)?)) } else { (None, None) };
        let head_nat = match &output {
            Some(o) if gpu.kq.q4_head_native && m.output.ty == GgmlType::Q5K && o.w_off == 0 && o.cols % 256 == 0 => {
                eprintln!("qwen4 device: the output head runs on the native Q5_K kernel for single tokens (LB_Q4_HEAD_NATIVE)");
                Some(lb_q4_gpu::GpuQ5KNative::on_buffer(&gpu, o.w.clone(), o.rows, o.cols).map_err(|e| anyhow::anyhow!(e))?)
            }
            _ => None,
        };
        let (ne, hcd) = (c.n_embd, c.hc_dim());
        // the MTP block reads the head's output matrix and the last layer's streams: it lives on the last card
        let nb0: usize = batch_tokens(&gpu);
        let mtp = match &m.mtp {
            Some(mm) if last && mtp_asked() => {
                let t0 = std::time::Instant::now();
                let b0 = bytes;
                let layer = build_dlayer(&gpu, c, &mm.layer, c.n_layer, cap, &mut bytes)?;
                let (res, res_d) = build_res_split(&gpu, c, &mm.layer);
                let _ = gpu.sync();
                let eh = up(&gpu, &mm.eh, &mut bytes)?;
                let head = up_hc(&gpu, &mm.head, &mut bytes)?;
                eprintln!("qwen4 device: MTP block loaded ({:.0} MB dense + {:.0} MB experts) in {:.1}s", (bytes - b0) as f64 / 1e6, (res.words + res_d.words) as f64 * 4.0 / 1e6, t0.elapsed().as_secs_f64());
                Some(DevMtp { layer, res, res_d, eh, enorm: f32h(&gpu, &mm.enorm), hnorm: f32h(&gpu, &mm.hnorm), head, en: zeros(&gpu, nb0 * ne), hn: zeros(&gpu, nb0 * hcd), inp: zeros(&gpu, nb0 * c.hc * 2 * ne), hsrc: zeros(&gpu, nb0 * hcd), seen: zeros(&gpu, SEEN * hcd), have: Default::default(), hout: zeros(&gpu, hcd) })
            }
            _ => None,
        };
        assert!((c.hc_lr * 4) % 256 == 0, "inject view needs a 256-byte aligned offset");
        let lo = zeros(&gpu, c.hc_lr + c.hc);
        assert!((ch * 4) % 256 == 0 && (c.n_expert * 4) % 256 == 0 && (c.ff_shexp * 4) % 256 == 0);
        let qkv_buf = zeros(&gpu, ch + c.d_inner);
        let rt_buf = zeros(&gpu, c.n_expert + 1);
        let shg_buf = zeros(&gpu, 2 * c.ff_shexp);
        let ws = Ws {
            emb: zeros(&gpu, ne),
            res: zeros(&gpu, hcd),
            xn: zeros(&gpu, hcd),
            lo: lo.clone(),
            gate: zeros(&gpu, hcd),
            inj: lo.clone().offset_start((c.hc_lr * 4) as u64),
            cur: zeros(&gpu, ne),
            qf: zeros(&gpu, c.n_head * hd * 2),
            kraw: zeros(&gpu, nkv * hd),
            vraw: zeros(&gpu, nkv * hd),
            aout: zeros(&gpu, ne),
            qkv: qkv_buf.clone(),
            z: qkv_buf.clone().offset_start((ch * 4) as u64),
            ba: zeros(&gpu, 2 * c.n_v_heads),
            logits_r: rt_buf.clone(),
            w8: zeros(&gpu, c.n_used),
            sg: rt_buf.clone().offset_start((c.n_expert * 4) as u64),
            sh_g: shg_buf.clone(),
            sh_u: shg_buf.clone().offset_start((c.ff_shexp * 4) as u64),
            sh_h: zeros(&gpu, c.ff_shexp),
            sh_o: zeros(&gpu, ne),
            eg: zeros(&gpu, 2 * c.n_used * c.ff_exp),
            eu: zeros(&gpu, c.n_used * c.ff_exp),
            eh: zeros(&gpu, c.n_used * c.ff_exp),
            ey: zeros(&gpu, c.n_used * ne),
            zeros: zeros(&gpu, ne),
            ple_emb: zeros(&gpu, 4096),
            pkey: zeros(&gpu, hcd),
            pval: zeros(&gpu, ne),
            pgated: zeros(&gpu, hcd),
            pnorm: zeros(&gpu, hcd),
            logits: zeros(&gpu, c.vocab),
            pos: gpu.upload_u32(vec![0u32; 1]),
            conv: zeros(&gpu, ch),
            dn_out: zeros(&gpu, c.d_inner),
            ikraw: zeros(&gpu, 128),
            iq: zeros(&gpu, c.idx_heads.max(1) * 128),
            cnt: gpu.upload_u32(vec![0u32; 2]),
        };
        let side = gpu.side_stream();
        let early = EarlyWs { xn: zeros(&gpu, hcd), lo: zeros(&gpu, c.hc_lr + c.hc), gate: zeros(&gpu, hcd), cur: zeros(&gpu, ne), logits: zeros(&gpu, c.n_expert + 1) };
        let nb: usize = batch_tokens(&gpu);
        let wb = {
            let (nh, hd2) = (c.n_head, c.head_dim);
            let (s_lo, s_qf, s_kv, s_att, s_qkv, s_ba, s_rt) = (pad64(c.hc_lr + c.hc), pad64(nh * hd2 * 2), pad64(nkv * hd), pad64(nh * hd2), pad64(ch + c.d_inner), pad64(2 * c.n_v_heads), pad64(c.n_expert + 1));
            let (s_shg, s_shh, s_eg, s_eh, s_ey, s_dn) = (pad64(2 * c.ff_shexp), pad64(c.ff_shexp), pad64(2 * c.n_used * c.ff_exp), pad64(c.n_used * c.ff_exp), pad64(c.n_used * ne), pad64(c.d_inner));
            WsB {
                cap: nb,
                emb: zeros(&gpu, nb * ne),
                res: zeros(&gpu, nb * hcd),
                xn: zeros(&gpu, nb * hcd),
                lo: zeros(&gpu, nb * s_lo),
                gate: zeros(&gpu, nb * hcd),
                cur_h: zeros(&gpu, nb * ne / 2),
                cur: zeros(&gpu, nb * ne),
                qf: zeros(&gpu, nb * s_qf),
                kraw: zeros(&gpu, nb * s_kv),
                vraw: zeros(&gpu, nb * s_kv),
                att: zeros(&gpu, nb * s_att),
                aout: zeros(&gpu, nb * ne),
                qkv: zeros(&gpu, nb * s_qkv),
                ba: zeros(&gpu, nb * s_ba),
                logits_r: zeros(&gpu, nb * s_rt),
                sh_g: zeros(&gpu, nb * s_shg),
                sh_h: zeros(&gpu, nb * s_shh),
                sh_o: zeros(&gpu, nb * ne),
                eg: zeros(&gpu, nb * s_eg),
                eu: zeros(&gpu, nb * s_eh),
                eh: zeros(&gpu, nb * s_eh),
                ey: zeros(&gpu, nb * s_ey),
                routes: gpu.upload_u32(vec![0u32; nb * 64]),
                weights: zeros(&gpu, nb * 64),
                ple_emb: zeros(&gpu, nb * 4096),
                pkey: zeros(&gpu, nb * hcd),
                pval: zeros(&gpu, nb * ne),
                pgated: zeros(&gpu, nb * hcd),
                pnorm: zeros(&gpu, nb * hcd),
                dn_out: zeros(&gpu, nb * s_dn),
                logits: zeros(&gpu, nb.min(logit_rows()) * c.vocab),
                zeros: zeros(&gpu, ne),
                fo: zeros(&gpu, nb * ne),
                conv: zeros(&gpu, ch),
                pos: (0..nb).map(|_| gpu.upload_u32(vec![0u32; 1])).collect(),
                cnt: (0..nb).map(|_| gpu.upload_u32(vec![0u32; 2])).collect(),
                s_lo, s_qf, s_kv, s_att, s_qkv, s_ba, s_rt, s_shg, s_shh, s_eg, s_eh, s_ey, s_dn,
            }
        };
        // the fused qwen35 delta-net kernel takes 32 or 64 lanes; other widths and LB_Q4_DN_SIMPLE=1 take the portable kernels
        let simple_dn = simple_delta_net(&gpu);
        eprintln!("qwen4 device: delta-net kernel = {} (subgroup width {})", if simple_dn { "portable" } else { "fused" }, gpu.plane_size.1);
        // expert slot size: the largest gate + up + down of any layer
        let mut slot_bytes = 0usize;
        // this card's layers (all of them on one card); r_layers and the slot pool below count these
        let mine = &m.layers[l0..l1];
        let nl = l1 - l0;
        for l in mine {
            let per = |q: &QuantMat<'_>| q.row_bytes() * q.rows / c.n_expert;
            slot_bytes = slot_bytes.max(per(&l.gate_exps).div_ceil(4) * 4 + per(&l.up_exps).div_ceil(4) * 4 + per(&l.down_exps).div_ceil(4) * 4);
        }
        // resident mode: every expert of every layer on the card (needs ~12 GB), no read-back, no copies
        let per_part = |q: &QuantMat<'_>| (q.row_bytes() * q.rows / c.n_expert).div_ceil(4) * 4;
        let strides: Vec<usize> = mine.iter().map(|l| per_part(&l.gate_exps) + per_part(&l.up_exps) + per_part(&l.down_exps)).collect();
        let total_experts: usize = strides.iter().map(|s| s * c.n_expert).sum();
        // how many leading layers go resident: the largest r whose experts, plus a slot pool of at least half the experts of the
        // remaining layers, fit the budget
        let _ = gpu.sync();
        let budget = match gpu.free_memory() {
            Some((free, total)) => {
                let b = crate::fit::room(free, spare_bytes(nb), asked_mb * 1_000_000);
                eprintln!("qwen4 device: {} of {} MB free with everything but the experts on the card ({} MB before), {} MB kept for the work: {} MB for experts of {} MB{}", mb(free), mb(total), before.map_or(0, |b| mb(b.0)), mb(spare_bytes(nb)), mb(b), mb(total_experts), if asked_mb * 1_000_000 > b { format!(" ({asked_mb} MB were asked for)") } else { String::new() });
                b
            }
            None => budget_mb * 1_000_000,
        };
        let mut r_layers = 0usize;
        let mut pre = 0usize;
        let mut prefix = vec![0usize];
        for s in &strides {
            pre += s * c.n_expert;
            prefix.push(pre);
        }
        for r in (0..=nl).rev() {
            let rest = total_experts - prefix[r];
            if prefix[r] <= budget && (r == nl || (budget - prefix[r]) * 2 >= rest) {
                r_layers = r;
                break;
            }
        }
        // LB_Q4_RES=N forces the number of resident layers (the budget then only sizes the slot pool), LB_Q4_SLOTS=N the pool size
        if let Some(n) = std::env::var("LB_Q4_RES").ok().and_then(|v| v.parse::<usize>().ok()) {
            r_layers = n.min(nl);
            if let Some((f, _)) = gpu.free_memory().filter(|(f, _)| prefix[r_layers] + spare_bytes(nb) > *f) {
                bail!("LB_Q4_RES={n}: the experts of {r_layers} layers are {} MB, the card has room for {} MB", mb(prefix[r_layers]), mb(f.saturating_sub(spare_bytes(nb))));
            }
        }
        let resident = r_layers > 0;
        let slot_budget = if r_layers == nl { 0 } else { budget.saturating_sub(prefix[r_layers]) };
        let mut res_layers = Vec::new();
        if resident {
            let t0 = std::time::Instant::now();
            for (l, &stride) in mine.iter().zip(&strides).take(r_layers) {
                let (pg, pu, pd) = (per_part(&l.gate_exps), per_part(&l.up_exps), per_part(&l.down_exps));
                let mut buf = vec![0u8; stride * c.n_expert];
                for e in 0..c.n_expert {
                    let o = e * stride;
                    for (q, off, pp) in [(&l.gate_exps, 0, pg), (&l.up_exps, pg, pu), (&l.down_exps, pg + pu, pd)] {
                        let per = q.row_bytes() * q.rows / c.n_expert;
                        buf[o + off..o + off + per].copy_from_slice(&q.bytes[e * per..(e + 1) * per]);
                        let _ = pp;
                    }
                }
                let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let n = words.len();
                res_layers.push(ResLayer { h: gpu.upload_u32(words), words: n, stride, off: [0, pg, pg + pu] });
                // wait for the copy: queued uploads keep their staging buffers alive (with a large BAR they sit in VRAM, which then spills the
                // weights to system memory: measured 17.1 GB of 17.2 GB used and 3.9 GB in GTT after an all-resident upload)
                let _ = gpu.sync();
            }
            eprintln!("qwen4 device: experts of the first {r_layers} of layers {l0}..{l1} resident, {:.0} MB uploaded in {:.1}s", prefix[r_layers] as f64 / 1e6, t0.elapsed().as_secs_f64());
        }
        // Per-expert residency: `LB_Q4_EXPERT_MB=N` gives the slot-path layers N MB of experts on the card: the hottest experts by the routing profile
        // (`LB_Q4_PROFILE=file`) are PINNED, in one compact buffer per layer plus `n_used` staging slots for that token's misses; a small LRU ring
        // (`LB_Q4_COLD_SLOTS`, at least a batch's worth of picks) serves the batched path.
        // `LB_Q4_LANE`: 1 = the measured miss, 0 = every miss is copied, not set = time both on this machine and take the CPU path only where
        // the CPU computes a missed expert sooner than the bus brings it (an explicit slot layout is left as it was asked for).
        let asked = std::env::var("LB_Q4_LANE").ok().filter(|v| !v.is_empty());
        let laid_out = ["LB_Q4_EXPERT_MB", "LB_Q4_SLOTS"].iter().any(|k| std::env::var_os(k).is_some());
        let time_it = r_layers < nl && asked.as_deref().map_or(!laid_out, |v| v != "0");
        let expert = |il: usize, e: usize| -> (QuantMat<'a>, QuantMat<'a>, QuantMat<'a>) {
            let l = &m.layers[il];
            let part = |q: &QuantMat<'a>| { let per = q.row_bytes() * q.rows / c.n_expert; QuantMat { ty: q.ty, rows: q.rows / c.n_expert, cols: q.cols, bytes: &q.bytes[e * per..(e + 1) * per] } };
            (part(&l.gate_exps), part(&l.up_exps), part(&l.down_exps))
        };
        // one of several cards locks the experts of all layers: their ranges in the file overlap, and the driver locks a page once for all cards
        let locked = r_layers < nl && Self::lock_experts(&gpu, if nl == c.n_layer { &mine[r_layers..] } else { &m.layers });
        if r_layers < nl && !locked {
            gpu.warm_pinned(slot_bytes / 4);
        }
        let lane = time_it.then(|| {
            // one entry per expert size among the layers that can miss, timed on the last such layer
            let mut sizes: Vec<(usize, usize)> = Vec::new();
            for li in r_layers..nl {
                match sizes.iter_mut().find(|s| s.0 == strides[li]) {
                    Some(s) => s.1 = l0 + li,
                    None => sizes.push((strides[li], l0 + li)),
                }
            }
            let get: Vec<(usize, Box<dyn Fn(usize) -> (QuantMat<'a>, QuantMat<'a>, QuantMat<'a>)>)> = sizes.iter().map(|&(st, il)| (st, Box::new(move |e| expert(il, e)) as Box<dyn Fn(usize) -> _>)).collect();
            let classes: Vec<(usize, &dyn Fn(usize) -> (QuantMat<'a>, QuantMat<'a>, QuantMat<'a>))> = get.iter().map(|(s, f)| (*s, &**f as &dyn Fn(usize) -> _)).collect();
            let dst: Vec<Handle> = (0..c.n_used).map(|_| gpu.alloc(slot_bytes)).collect();
            let at = std::cell::Cell::new(0usize);
            // a copy as a miss does it: pack on the host, queue, and the card has it (the empty wait is taken off)
            let copy = |ci: usize, j: usize| -> f64 {
                let mut v: Vec<f64> = (0..7).map(|_| {
                    let _ = gpu.sync();
                    let t = std::time::Instant::now();
                    let _ = gpu.sync();
                    let idle = t.elapsed().as_secs_f64();
                    let t = std::time::Instant::now();
                    for d in dst.iter().take(j) {
                        let e = at.replace(at.get() + 1) % c.n_expert;
                        let (g, u, dn) = expert(sizes[ci].1, e);
                        write_slot(&gpu, d, [g.bytes, u.bytes, dn.bytes], sizes[ci].0);
                    }
                    let _ = gpu.sync();
                    (t.elapsed().as_secs_f64() - idle).max(0.0) * 1e3
                }).collect();
                v.sort_by(f64::total_cmp);
                v[3]
            };
            let mut lane = Lane::measure(c.n_used, c.n_expert, c.n_embd, &classes, &copy);
            // `LB_Q4_FAR`: another machine that holds the experts in its RAM (`lb-expert-host --backend near`); a layer waits for it at most
            // `LB_Q4_FAR_MS`
            if let Some(at) = std::env::var("LB_Q4_FAR").ok().filter(|v| !v.is_empty()) {
                let mut k = FarKnobs::new(&at);
                if let Some(ms) = std::env::var("LB_Q4_FAR_MS").ok().and_then(|v| v.parse::<f64>().ok()) {
                    k.deadline = std::time::Duration::from_secs_f64(ms.max(0.1) / 1e3);
                }
                let far = std::sync::Arc::new(Far::new(k, lb_expert_host::model::fingerprint_of(m.files), c.n_embd));
                eprintln!("qwen4 device: another machine for experts that are not on the card: {}", far.line());
                lane.time_far(far, c.n_expert, c.n_embd, &sizes.iter().map(|s| s.1).collect::<Vec<_>>());
            }
            lane
        });
        let lane = lane.filter(|l| {
            let pays = l.pays();
            eprintln!("qwen4 device: a missed expert is {}{}", if pays { "computed on the CPU where that is measured to be faster" } else { "copied to the card: measured faster than the CPU" }, if asked.is_some() { " (LB_Q4_LANE set by hand)" } else { "" });
            // with the file page-locked the same path is the faster one for copies too: a layer's experts are one buffer and three launches
            // (c3: 22.8 tok/s against 20.3 over single slots, docs/QWEN4.md round 22)
            pays || locked || asked.is_some() || l.far.is_some()
        });
        let mut lane = lane;
        // a card whose memory the CPU can write into: swaps are written there by a thread of their own (`LB_Q4_BAR` threads, 0 = through the queue)
        let writers = std::env::var("LB_Q4_BAR").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1);
        let writer = lane.as_mut().filter(|_| writers > 0 && gpu.place(&gpu.upload_u32(vec![0u32; 256])).is_some()).map(|l| {
            l.direct();
            eprintln!("qwen4 device: the CPU writes experts straight into the card's memory while the card works ({writers} threads; LB_Q4_BAR=0: through the queue)");
            BarWriter::new(writers)
        });
        let lane_on = lane.is_some();
        let expert_mb: Option<usize> = std::env::var("LB_Q4_EXPERT_MB").ok().and_then(|v| v.parse().ok()).or(lane_on.then_some(slot_budget / 1_000_000));
        let mut pins: Vec<Option<PinLayer>> = (0..c.n_layer).map(|_| None).collect();
        let n_slots = if let Some(_) = expert_mb {
            std::env::var("LB_Q4_COLD_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64).max(nb0.min(16) * c.n_used)
        } else if let Some(n) = std::env::var("LB_Q4_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) { n.max(c.n_used) } else if r_layers == nl { c.n_used } else { (slot_budget / slot_bytes).clamp(c.n_used, nl * c.n_expert) };
        // with a bank in every layer that can miss, a batch's further experts go through one buffer (their launches are then one a layer, not
        // one an expert); the single slots are left for nothing but the smallest use
        let stage = lane_on.then(|| match &writer {
            Some(_) => gpu.client.memory_persistent_allocation(n_slots * slot_bytes / 4, |n| gpu.upload_u32(vec![0u32; n])),
            None => gpu.alloc(n_slots * slot_bytes),
        });
        let stage_at = writer.as_ref().and(stage.as_ref()).and_then(|h| gpu.place(h));
        // (`LB_Q4_BATCH_DIRECT=0`: a batch's misses through the queue, one after the other, as without a writer)
        let rows_at = writer.as_ref().filter(|_| std::env::var_os("LB_Q4_BATCH_DIRECT").is_none_or(|v| v != "0")).and_then(|_| gpu.place(&wb.ey));
        let slots = Slots::new(&gpu, if lane_on { c.n_used } else { n_slots }, slot_bytes);
        let mut disk: Option<crate::stage::Stage> = None;
        if let Some(mb) = expert_mb {
            let t0 = std::time::Instant::now();
            let prof: Vec<u32> = match std::env::var("LB_Q4_PROFILE") {
                Err(_) if lane_on => vec![0; c.n_layer * c.n_expert],
                Ok(f) => load_profile(std::path::Path::new(&f), c.n_layer, c.n_expert)?,
                Err(_) => bail!("LB_Q4_EXPERT_MB pins experts from a routing profile: set LB_Q4_PROFILE=<file> (record one with LB_Q4_PROFILE_OUT)"),
            };
            let kk = c.n_used;
            // bytes available for pinned experts: the budget minus the cold ring and the staging slots of every pinned layer
            let staging: usize = (r_layers..nl).map(|li| kk * strides[li]).sum();
            let avail = (mb * 1_000_000).saturating_sub((n_slots + if lane_on { c.n_used } else { 0 }) * slot_bytes + staging);
            let mut cand: Vec<(u64, usize, usize)> = Vec::new();
            // `il` is the trunk layer (the profile and `pins` count the whole model), `il - l0` indexes this card's `strides`
            for il in l0 + r_layers..l1 {
                for e in 0..c.n_expert {
                    let uses = prof[il * c.n_expert + e] as f64;
                    // measured: compute time saved for each byte of card memory; else plain use
                    let worth = lane.as_ref().map_or(uses, |l| uses * l.costs[l.class(strides[il - l0])].miss_ms() / strides[il - l0] as f64 * 1e9);
                    cand.push((worth as u64, il, e));
                }
            }
            // the hottest first; equal counts: lower layer, lower expert (deterministic)
            cand.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
            let (mut used, mut covered, mut npin) = (0usize, 0u64, 0usize);
            let mut chosen: Vec<Vec<usize>> = vec![Vec::new(); c.n_layer];
            let mut tot = 0u64;
            for &(_, il, e) in &cand {
                tot += prof[il * c.n_expert + e] as u64;
            }
            for &(_, il, e) in &cand {
                let cnt = prof[il * c.n_expert + e];
                if used + strides[il - l0] > avail {
                    break;
                }
                used += strides[il - l0];
                covered += cnt as u64;
                npin += 1;
                chosen[il].push(e);
            }
            for il in l0 + r_layers..l1 {
                chosen[il].sort_unstable();
                let l = &m.layers[il];
                let stride = strides[il - l0];
                let (pg, pu, pd) = (per_part(&l.gate_exps), per_part(&l.up_exps), per_part(&l.down_exps));
                let np = chosen[il].len();
                let mut buf = vec![0u8; stride * (np + kk)];
                let mut idx = vec![u32::MAX; c.n_expert];
                for (j, &e) in chosen[il].iter().enumerate() {
                    idx[e] = j as u32;
                    for (q, off) in [(&l.gate_exps, 0), (&l.up_exps, pg), (&l.down_exps, pg + pu)] {
                        let per = q.row_bytes() * q.rows / c.n_expert;
                        buf[j * stride + off..j * stride + off + per].copy_from_slice(&q.bytes[e * per..(e + 1) * per]);
                    }
                }
                let _ = pd;
                let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                let nw = words.len();
                let bank = lane.as_ref().map(|l| {
                    // the recorded use as if it had just happened: uses a token times the length of the memory
                    let row = &prof[il * c.n_expert..(il + 1) * c.n_expert];
                    let toks = row.iter().map(|&v| v as f64).sum::<f64>().max(1.0) / c.n_used as f64;
                    let heat = row.iter().map(|&v| (v as f64 / toks * l.half as f64) as f32).collect();
                    (Bank::new(idx.clone(), np + kk, heat), l.class(stride))
                });
                // an allocation of exactly this size: the pools round a layer up to a 465 MiB page
                let h = gpu.client.memory_persistent_allocation(words, |w| gpu.upload_u32(w));
                let place = writer.as_ref().and_then(|_| gpu.place(&h));
                let near = writer.as_ref().and_then(|_| gpu.host_buf(c.n_expert));
                let table = (near.as_ref().map_or_else(|| gpu.upload_u32(vec![NO_EXPERT; c.n_expert]), |b| b.h.clone()), near);
                pins[il] = Some(PinLayer { h, words: nw, stride, n: np, idx, bank, guessed: Vec::new(), place, coming: Vec::new(), table, shown: Vec::new() });
                let _ = gpu.sync();
            }
            if lane_on {
                let rest: Vec<(usize, usize)> = cand[npin..].iter().map(|&(_, il, e)| (il, e)).collect();
                let off: usize = rest.iter().map(|&(il, _)| strides[il - l0]).sum();
                let whole = (l0..l0 + r_layers).flat_map(|il| (0..c.n_expert).map(move |e| (il, e)));
                let here: Vec<_> = whole.chain(cand[..npin].iter().map(|&(_, il, e)| (il, e))).map(|(il, e)| expert_parts(m, il, e)).collect();
                let layers: Vec<_> = (0..c.n_layer).map(|il| (l0 + r_layers..l1).contains(&il).then(|| { let l = &m.layers[il]; [l.gate_exps.bytes, l.up_exps.bytes, l.down_exps.bytes] })).collect();
                disk = crate::stage::Stage::open(&layers, c.n_expert, &rest, off, &here);
                if let (Some(d), Some(l)) = (&mut disk, &mut lane) {
                    if let Some(ms) = d.time_disk(&rest).filter(|_| l.far.is_some()) {
                        eprintln!("measured: an expert that is not in RAM comes from the disk in {ms:.2} ms");
                        l.disk_ms = ms;
                    }
                }
            }
            eprintln!("qwen4 device: pinned {npin} hot experts ({:.0} MB + {:.0} MB staging) in {} layer buffers from the profile in {:.1}s; they carry {}; LRU ring {} slots", used as f64 / 1e6, staging as f64 / 1e6, nl - r_layers, t0.elapsed().as_secs_f64(), if tot == 0 { "nothing known: no LB_Q4_PROFILE, the start is a guess and is slower until the use is learned".to_string() } else { format!("{:.1}% of the profile's routing picks", 100.0 * covered as f64 / tot as f64) }, n_slots);
        }
        let pin_routes = gpu.upload_u32(vec![0u32; 2 * c.n_used]);
        // (`LB_Q4_NEAR=0`: both through the queue, as without a writer)
        let near = match writer.as_ref().filter(|_| std::env::var_os("LB_Q4_NEAR").is_none_or(|v| v != "0")) {
            Some(_) => gpu.host_buf(2 * c.n_used).zip(gpu.host_buf(c.n_used * c.n_embd)),
            None => None,
        };
        let lookup = lane_on && std::env::var_os("LB_Q4_LOOKUP").is_none_or(|v| v != "0");
        let card_pos = gpu.upload_u32(vec![0u32; 2 * c.n_used]);
        let mail = (lookup && near.is_some() && std::env::var_os("LB_Q4_FLOW").is_none_or(|v| v != "0")).then(|| gpu.mail(c.n_embd + 4 * c.n_used)).flatten();
        let _ = gpu.sync();
        eprintln!("qwen4 device: layers {l0}..{l1}{}: dense weights + state {:.0} MB, {} expert slots of {:.2} MB = {:.0} MB (of {} experts)", if last { " + head" } else { "" }, bytes as f64 / 1e6, n_slots, slot_bytes as f64 / 1e6, (n_slots * slot_bytes) as f64 / 1e6, nl * c.n_expert);
        let batch_pipe = ["LB_Q4_BATCH_PIPE", "LB_Q4_PIPE"].iter().find_map(|k| std::env::var(k).ok().and_then(|v| v.parse().ok())).unwrap_or(2);
        Ok(DevModel { rows_at, stage_at, early, disk, stage: stage.map(|h| (h, n_slots)), side, batch_pipe, pins, lane, writer, pin_routes, near, lookup, card_pos, mail, counts: std::cell::RefCell::new(vec![0u32; c.n_layer * c.n_expert]), n_expert: c.n_expert, job_last: Default::default(), job_max: Default::default(), wait_s: Default::default(), layer_s: Default::default(), sync_every: Some(std::env::var("LB_Q4_SYNC_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize)).filter(|&n| n > 0), res: res_layers, prof: Prof { on: std::env::var("LB_Q4_PROF").is_ok(), flush: std::env::var("LB_Q4_FLUSH").map_or(lane_on, |v| v != "0"), gpu_on: std::env::var_os("LB_Q4_GPUPROF").is_some(), ..Default::default() }, m, gpu, table, next_in: None, places: Default::default(), keep_out: false, out: None, tab, l0, l1, layers, head, output, head_nat, ws, wb, mtp, keep: None, last_pass: None, slots, simple_dn, qsa_tokens: Default::default(), cap, dense_bytes: bytes, bprof: Default::default() })
    }

    fn job_mark(&self, record: bool) {
        let now = std::time::Instant::now();
        if record {
            if let Some(l) = self.job_last.get() {
                let d = (now - l).as_secs_f64();
                if d > self.job_max.get() {
                    self.job_max.set(d);
                }
            }
        }
        self.job_last.set(Some(now));
    }

    /// Launch / wait cost on this card: empty wait, k tiny dispatches then one wait, k qmv dispatches then one wait (`LB_Q4_BENCH=1`).
    pub fn bench_experts(&self) {
        let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
        let c = &self.m.cfg;
        let (ne, kk, ff) = (c.n_embd, c.n_used, c.ff_exp);
        if self.res.is_empty() { return; }
        let ids = g.upload_u32((0..2 * kk as u32).map(|i| if i % 2 == 0 { i * 7 + 3 } else { 0 }).collect());
        let hl = &self.m.layers[0];
        let r = &self.res[0];
        for (name, ty, rows, cols, off, xs, x, xl, out, ol) in [
            ("gate", hl.gate_exps.ty, ff, ne, r.off[0], 0usize, &w.cur, ne, &w.eg, kk * ff),
            ("up", hl.up_exps.ty, ff, ne, r.off[1], 0, &w.cur, ne, &w.eu, kk * ff),
            ("down", hl.down_exps.ty, ne, ff, r.off[2], ff, &w.eh, kk * ff, &w.ey, kk * ne),
        ] {
            let m = IqMat { w: r.h.clone(), w_words: r.words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
            for _ in 0..3 { qmv_multi(g, tab, &m, x, xl, 0, out, ol, 0, kk, r.stride, xs, &ids, 2 * kk); let _ = g.sync(); }
            let mut t = [0f64; 2];
            for (j, k) in [10usize, 50].iter().enumerate() {
                let t0 = std::time::Instant::now();
                for _ in 0..10 {
                    for _ in 0..*k { qmv_multi(g, tab, &m, x, xl, 0, out, ol, 0, kk, r.stride, xs, &ids, 2 * kk); }
                    let _ = g.sync();
                }
                t[j] = t0.elapsed().as_secs_f64() * 1e5;
            }
            eprintln!("bench: experts {name} kind {} 8 x {rows} rows x {cols} cols: {:.1} us per launch", m.kind, (t[1] - t[0]) / 40.0);
        }
    }

    /// the same matrix kind over many layers (weights cold in cache), 4 sweeps
    pub fn bench_cold(&self) {
        let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
        let hcd = self.m.cfg.hc_dim();
        type Sel = fn(&DLayer) -> Option<&IqMat>;
        let sels: [(&str, Sel); 4] = [
            ("hc.down", |l| Some(&l.hc_attn.down)),
            ("hc.up", |l| Some(&l.hc_attn.up)),
            ("lin.qkv", |l| if let DMixer::Lin { qkv, .. } = &l.mixer { Some(qkv) } else { None }),
            ("sh_up", |l| Some(&l.sh_up)),
        ];
        for (n, f) in sels {
            let ms: Vec<&IqMat> = self.layers.iter().filter_map(|l| f(l)).collect();
            for m in &ms { qmv(g, tab, m, &w.xn, hcd, 0, &w.gate, hcd, 0); }
            let _ = g.sync();
            let t0 = std::time::Instant::now();
            for _ in 0..4 {
                for m in &ms { qmv(g, tab, m, &w.xn, hcd, 0, &w.gate, hcd, 0); }
                let _ = g.sync();
            }
            let mb: usize = ms.iter().map(|m| m.rows * m.row_bytes).sum();
            let dt = t0.elapsed().as_secs_f64() / 4.0;
            eprintln!("bench: cold {n}: {} matrices {:.1} MB in {:.0} us = {:.0} us each, {:.1} GB/s", ms.len(), mb as f64 / 1e6, dt * 1e6, dt * 1e6 / ms.len() as f64, mb as f64 / dt / 1e9);
        }
    }

    /// `LB_Q4_BENCH_STREAM=1`: what one cold expert costs by each route, on this host and card: packing its 1.25 MB, copying it to the card
    /// (blocking, and 8 queued then one wait), and computing it on the host CPU (one thread, and 8 experts on 8 threads).
    pub fn bench_stream(&self) {
        use rayon::prelude::*;
        let c = &self.m.cfg;
        let il = c.n_layer / 2;
        let lw = &self.m.layers[il];
        let sb = self.slots.slot_bytes;
        let src = |e: usize| -> ExpertSrc<'m> {
            let per = |q: &'m QuantMat<'a>| q.row_bytes() * q.rows / c.n_expert;
            [&lw.gate_exps.bytes[e * per(&lw.gate_exps)..(e + 1) * per(&lw.gate_exps)], &lw.up_exps.bytes[e * per(&lw.up_exps)..(e + 1) * per(&lw.up_exps)], &lw.down_exps.bytes[e * per(&lw.down_exps)..(e + 1) * per(&lw.down_exps)]]
        };
        let n = 64usize;
        for e in 0..n {
            std::hint::black_box(pack_slot(src(e), sb)); // touch the pages: the file is read from the page cache, not the disk
        }
        let t = std::time::Instant::now();
        for e in 0..n {
            std::hint::black_box(pack_slot(src(e), sb));
        }
        let pack = t.elapsed().as_secs_f64() / n as f64;
        let t = std::time::Instant::now();
        let _: Vec<Vec<u32>> = (0..8).into_par_iter().map(|e| pack_slot(src(e), sb)).collect();
        let pack8 = t.elapsed().as_secs_f64() / 8.0;
        let words = pack_slot(src(0), sb);
        let dst = &self.slots.handles[0];
        let _ = self.gpu.sync();
        let t = std::time::Instant::now();
        for _ in 0..n {
            self.gpu.write_u32_owned(dst, words.clone());
            let _ = self.gpu.sync();
        }
        let copy1 = t.elapsed().as_secs_f64() / n as f64;
        let t = std::time::Instant::now();
        for _ in 0..n / 8 {
            for k in 0..8 {
                self.gpu.write_u32_owned(&self.slots.handles[k.min(self.slots.handles.len() - 1)], words.clone());
            }
            let _ = self.gpu.sync();
        }
        let copy8 = t.elapsed().as_secs_f64() / n as f64;
        let h: Vec<f32> = (0..c.n_embd).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5).collect();
        std::hint::black_box(self.m.expert_cpu(il, 0, &h));
        let t = std::time::Instant::now();
        for e in 0..8 {
            std::hint::black_box(self.m.expert_cpu(il, e, &h));
        }
        let cpu1 = t.elapsed().as_secs_f64() / 8.0;
        let t = std::time::Instant::now();
        let _: Vec<Vec<f32>> = (8..16).into_par_iter().map(|e| self.m.expert_cpu(il, e, &h)).collect();
        let cpu8 = t.elapsed().as_secs_f64();
        eprintln!("bench stream (layer {il}, expert {:.2} MB, {} threads): pack {:.2} ms/expert (1 thread), {:.2} ms/expert (8 in parallel); copy+wait {:.2} ms/expert ({:.1} GB/s), 8 queued + one wait {:.2} ms/expert ({:.1} GB/s)", sb as f64 / 1e6, rayon::current_num_threads(), pack * 1e3, pack8 * 1e3, copy1 * 1e3, sb as f64 / copy1 / 1e9, copy8 * 1e3, sb as f64 / copy8 / 1e9);
        eprintln!("bench stream: host CPU lane {:.2} ms/expert on 1 thread, 8 experts on {} threads in {:.2} ms ({:.2} ms/expert)", cpu1 * 1e3, rayon::current_num_threads(), cpu8 * 1e3, cpu8 * 1e3 / 8.0);
    }

    /// sustained back-to-back load (no waits): does the card's clock governor ramp up and what bandwidth does the kernel then reach?
    pub fn bench_sustained(&self) {
        let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
        let hcd = self.m.cfg.hc_dim();
        let ms: Vec<&IqMat> = self.layers.iter().filter_map(|l| if let DMixer::Lin { qkv, .. } = &l.mixer { Some(qkv) } else { None }).collect();
        let mb: usize = ms.iter().map(|m| m.rows * m.row_bytes).sum();
        for round in 0..8 {
            let t0 = std::time::Instant::now();
            for _ in 0..40 {
                for m in &ms { qmv(g, tab, m, &w.xn, hcd, 0, &w.gate, hcd, 0); }
                let _ = g.sync();
            }
            let dt = t0.elapsed().as_secs_f64() / 40.0;
            eprintln!("bench: sustained round {round}: lin.qkv x{} {:.0} us per sweep = {:.1} GB/s", ms.len(), dt * 1e6, mb as f64 / dt / 1e9);
        }
    }

    pub fn bench_launch(&self) {
        let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
        let c = &self.m.cfg;
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let _ = g.sync();
        let reps = 200;
        let t = std::time::Instant::now();
        for _ in 0..reps { let _ = g.sync(); }
        eprintln!("bench: empty wait {:.1} us", t.elapsed().as_secs_f64() * 1e6 / reps as f64);
        for k in [1usize, 10, 50] {
            let t = std::time::Instant::now();
            for _ in 0..reps / 4 {
                for _ in 0..k { g.q4_silu_scale(&w.lo, c.hc_lr, 1.0); }
                let _ = g.sync();
            }
            let d = t.elapsed().as_secs_f64() * 1e6 / (reps / 4) as f64;
            eprintln!("bench: {k} tiny dispatches + wait {:.1} us ({:.1} us per dispatch incl. one wait)", d, d / k as f64);
        }
        let h = self.head.as_ref().expect("bench needs the head card");
        for k in [1usize, 10, 50] {
            let t = std::time::Instant::now();
            for _ in 0..reps / 4 {
                for _ in 0..k { qmv(g, tab, &h.down, &w.xn, hcd, 0, &w.lo, c.hc_lr, 0); }
                let _ = g.sync();
            }
            let d = t.elapsed().as_secs_f64() * 1e6 / (reps / 4) as f64;
            eprintln!("bench: {k} hc-down qmv ({} rows x {}) + wait {:.1} us ({:.1} us per qmv)", c.hc_lr, hcd, d, d / k as f64);
        }
        let _ = (ne, hc);
        self.bench_experts();
        self.bench_cold();
        self.bench_sustained();
        // each matrix of a delta layer (0) and an attention layer (3): marginal cost of one dependent qmv
        for il in [0usize, 3] {
            let dl = &self.layers[il];
            let mut list: Vec<(&str, &IqMat)> = vec![("hc.down", &dl.hc_attn.down), ("hc.up", &dl.hc_attn.up), ("router", &dl.router), ("sh_gate", &dl.sh_gate), ("sh_up", &dl.sh_up), ("sh_down", &dl.sh_down), ("sh_gate_inp", &dl.sh_gate_inp)];
            if let Some(i) = &dl.hc_attn.inject { list.push(("hc.inject", i)); }
            match &dl.mixer {
                DMixer::Lin { qkv, z, ba, out, .. } => { list.push(("lin.qkv", qkv)); list.push(("lin.z", z)); list.push(("lin.ba", ba)); list.push(("lin.out", out)); }
                DMixer::Attn { q, k, v, o, .. } => { list.push(("at.q", q)); list.push(("at.k", k)); list.push(("at.v", v)); list.push(("at.o", o)); }
            }
            for (n, m) in list {
                if m.rows > hcd || m.cols > hcd { continue; }
                let mut t = [0f64; 2];
                for _ in 0..3 { qmv(g, tab, m, &w.xn, hcd, 0, &w.gate, hcd, 0); let _ = g.sync(); }
                for (j, k) in [10usize, 50].iter().enumerate() {
                    let t0 = std::time::Instant::now();
                    for _ in 0..10 {
                        for _ in 0..*k { qmv(g, tab, m, &w.xn, hcd, 0, &w.gate, hcd, 0); }
                        let _ = g.sync();
                    }
                    t[j] = t0.elapsed().as_secs_f64() * 1e5;
                }
                eprintln!("bench: layer {il} {n} kind {} {} rows x {} cols: {:.1} us per qmv", m.kind, m.rows, m.cols, (t[1] - t[0]) / 40.0);
            }
        }
    }


    /// `LB_Q4_BENCHB=1`: n tokens through one matrix, n single-token launches against the batched kernel (device-bound: one wait per rep).
    pub fn bench_batch(&self) {
        let (g, wb, tab) = (&self.gpu, &self.wb, &self.tab);
        let c = &self.m.cfg;
        let (ne, hcd) = (c.n_embd, c.hc_dim());
        let dl = &self.layers[0];
        let attn = self.layers.iter().find_map(|l| if let DMixer::Attn { q, .. } = &l.mixer { Some(q) } else { None }).unwrap();
        let list: Vec<(&str, &IqMat, usize)> = vec![
            ("hc.down+inject", dl.hc_attn.dn_inj.as_ref().unwrap(), hcd),
            ("hc.up", &dl.hc_attn.up, 256),
            ("lin.qkv+z", if let DMixer::Lin { qz, .. } = &dl.mixer { qz } else { unreachable!() }, ne),
            ("attn.q", attn, ne),
            ("shared gu", &dl.shgu, ne),
            ("router", &dl.rt, ne),
            ("output head", self.output.as_ref().expect("bench needs the head card"), ne),
        ];
        let n = wb.cap.min(16);
        for (name, m, cols) in list {
            let reps = if m.rows > 100000 { 3 } else { 20 };
            let sx = cols.max(64).div_ceil(64) * 64;
            let so = m.rows.div_ceil(64) * 64;
            let (xb, ob) = (lb_q4_gpu_zeros(g, n * sx), lb_q4_gpu_zeros(g, n * so));
            for i in 0..n {
                qmv(g, tab, m, &xb, n * sx, i * sx, &ob, n * so, i * so);
            }
            qmvn(g, tab, m, n, &xb, n * sx, 0, sx, &ob, n * so, 0, so);
            let _ = g.sync();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                for i in 0..n {
                    qmv(g, tab, m, &xb, n * sx, i * sx, &ob, n * so, i * so);
                }
                let _ = g.sync();
            }
            let t_single = t0.elapsed().as_secs_f64() / reps as f64;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                qmvn(g, tab, m, n, &xb, n * sx, 0, sx, &ob, n * so, 0, so);
                let _ = g.sync();
            }
            let t_batch = t0.elapsed().as_secs_f64() / reps as f64;
            eprintln!("benchb: {name} {} rows x {} cols kind {}: {n} single launches {:.0} us, batched {:.0} us ({:.2}x)", m.rows, m.cols, m.kind, t_single * 1e6, t_batch * 1e6, t_single / t_batch);
        }
    }

    pub fn expert_stats(&self) -> (u64, u64) {
        (self.slots.hits, self.slots.misses)
    }

    /// (hits on pinned slots, bytes copied to the card for misses, host seconds packing + queueing the copies)
    pub fn stream_stats(&self) -> (u64, u64, f64) {
        (self.slots.pinned_hits, self.slots.bytes_in, self.slots.fill_s)
    }

    fn count_route(&self, il: usize, e: usize) {
        self.counts.borrow_mut()[il * self.n_expert + e] += 1;
    }

    /// The routing of one token in layer `il`: into the profile, and into the scrape when that is on.
    fn count_routes(&self, il: usize, pos: usize, ids: &[usize]) {
        for &e in ids {
            self.count_route(il, e);
        }
        self.scrape_routes(il, pos, ids, self.m.cfg.n_used);
    }

    /// Those of a layer's routed experts the card does not have are wanted from the disk now.
    fn need(disk: Option<&mut crate::stage::Stage>, pins: &[Option<PinLayer>], il: usize, ids: &[usize]) {
        if let Some(d) = disk {
            let bank = &pins[il].as_ref().expect("a banked layer").bank.as_ref().expect("a bank").0;
            let gone: Vec<usize> = ids.iter().copied().filter(|&e| bank.idx[e] == u32::MAX).collect();
            d.ram.need(il, &gone, 1.0, &|t, e| heat_of(&pins[t], e));
        }
    }

    /// The router's picks of layer `il` for consecutive positions `pos0..`, `kk` experts a token, into the NautiBurn scrape (when on).
    fn scrape_routes(&self, il: usize, pos0: usize, ids: &[usize], kk: usize) {
        let s = scraper();
        if !s.enabled() || kk == 0 {
            return;
        }
        let routes: Vec<lb_capture::scrape::Route> = ids.chunks(kk).map(|c| lb_capture::scrape::Route { experts: c.to_vec(), ..Default::default() }).collect();
        s.record(il, pos0, &routes);
    }

    /// Reset the hit / miss / byte counters (not the routing profile).
    pub fn reset_stream_stats(&mut self) {
        self.slots.hits = 0;
        self.slots.misses = 0;
        self.slots.pinned_hits = 0;
        self.slots.bytes_in = 0;
        self.slots.fill_s = 0.0;
    }


    /// Before a pass over `n` cells from `pos0` on of the sequence `tokens`: its rotary places go to the card if it has pictures in it.
    fn place(&self, tokens: &[u32], pos0: usize, n: usize) -> Result<()> {
        let p = self.m.pics.places(&tokens[..pos0 + n]);
        if let Some(at) = p.as_ref().and_then(|p| p.missing(pos0)) {
            bail!("the picture at token {at} has no vectors yet");
        }
        *self.places.borrow_mut() = p;
        self.send_places(pos0, n);
        Ok(())
    }

    /// The places of `n` cells from `pos0` on, and of the block of the sparse attention's index the first of them is in.
    fn send_places(&self, pos0: usize, n: usize) {
        let c = &self.m.cfg;
        let p = self.places.borrow();
        let first = pos0 - pos0 % c.kpool.max(1);
        let at: Option<Vec<crate::pics::At>> = p.as_ref().map(|p| (first..pos0 + n).map(|i| p.at(i)).collect());
        self.gpu.set_places(at.as_ref().map(|a| (first, &a[..], c.eps, c.rope_base.powf(-2.0 / c.n_rot as f32))));
    }

    /// What the attention of token `pos` selects from: the complete blocks, and the entries it takes. `None` while it takes them all.
    fn picks(&self, pos: usize) -> Option<[u32; 2]> {
        let c = &self.m.cfg;
        let blocks = (pos + 1).checked_div(c.kpool)?;
        (blocks > c.idx_top_k / c.kpool).then(|| [blocks as u32, (c.idx_top_k + (pos + 1 - blocks * c.kpool)) as u32])
    }

    /// One token's attention in a layer with QSA on the card. `cur` = the layer input `[n_embd]`; the caller has run the q / k / v
    /// projections (`proj`). The token's indexer key is stored (and its block's pooled key, when it completes one). While the complete
    /// blocks fit the budget the attention is the dense one. Beyond that: block scores on the card, the block pick on the card
    /// (or on the host with the function the CPU path uses: the reference), and the attention kernel gathers only the selected cells.
    #[allow(clippy::too_many_arguments)]
    fn attn_qsa(&self, ix: &DIdx, cur: &Handle, proj: (&Handle, &Handle, &Handle), kv: (&Handle, &Handle, &Handle, &Handle), q8: (Option<&Handle>, Option<&Handle>), pos_h: &Handle, cnt: &Handle, pos: usize) -> Result<Handle> {
        let c = &self.m.cfg;
        let (g, tab, w) = (&self.gpu, &self.tab, &self.ws);
        let (qf, kraw, vraw) = proj;
        let (qn, kn, kc, vc) = kv;
        let (nh, nkv, hd, ne, kp) = (c.n_head, c.n_head_kv, c.head_dim, c.n_embd, c.kpool);
        let ts = c.rope_base.powf(-2.0 / c.n_rot as f32);
        let half = c.n_rot / 2;
        let blocks = (self.cap / kp).max(1);
        qmv(g, tab, &ix.kk, cur, ne, 0, &w.ikraw, 128, 0);
        g.qsa_key(&w.ikraw, &ix.kn, &ix.ring, &ix.pool, pos_h, (kp, half, blocks), c.eps, ts);
        let n = pos + 1;
        // q8_0 cache (`LB_Q4_KV=q8`): `kc` / `vc` hold the words, `q8` the scales
        let q8kv = match q8 {
            (Some(ks), Some(vs)) => Some((kc, ks, vc, vs)),
            _ => None,
        };
        let Some([nv, n_sel]) = self.picks(pos).map(|v| v.map(|v| v as usize)) else {
            return Ok(match q8kv {
                Some(kv8) => g.qw_attention_q8(qf, kraw, vraw, qn, kn, kv8, pos_h, (nh, nkv, hd, half, self.cap), c.eps, ts),
                None => g.qw_attention(qf, kraw, vraw, qn, kn, kc, vc, pos_h, (nh, nkv, hd, half, self.cap), c.eps, ts),
            });
        };
        let smax = c.idx_top_k + kp;
        qmv(g, tab, &ix.kq, cur, ne, 0, &w.iq, c.idx_heads * 128, 0);
        let sc = g.qsa_scores(&w.iq, &ix.qn, &ix.pool, pos_h, cnt, nv, (c.idx_heads, half, blocks), c.eps, ts);
        let (qo, gate) = match q8kv {
            Some(kv8) => g.qsa_attn_prep_q8(qf, kraw, vraw, qn, kn, kv8, pos_h, (nh, nkv, hd, half, self.cap), c.eps, ts),
            None => g.qsa_attn_prep(qf, kraw, vraw, qn, kn, kc, vc, pos_h, (nh, nkv, hd, half, self.cap), c.eps, ts),
        };
        // The block pick. On the card (the default): no read-back, so the token's layers queue without waiting for the card.
        // `LB_Q4_QSA_PICK=host`, or a selection trace, takes the reference path: scores to the host, `qsa::cells_from_scores`,
        // the list written back. Both give the same list (checked by `qwen4-gpu-check --pick-check`).
        if qsa_pick_on_card() && sel_trace_margin().is_none() {
            g.qsa_select(&sc, &ix.sel, cnt, (kp, c.idx_top_k / kp, blocks, smax));
            self.qsa_tokens.set(self.qsa_tokens.get() + 1);
            return Ok(match q8kv {
                Some(kv8) => g.qsa_attention_sel_q8(&qo, &gate, kv8, &ix.sel, cnt, (nh, nkv, hd, self.cap, smax)),
                None => g.qsa_attention_sel(&qo, &gate, kc, vc, &ix.sel, cnt, (nh, nkv, hd, self.cap, smax)),
            });
        }
        let scores = g.read_all(vec![(sc, nv)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        // LB_Q4_TRACE_SEL=<margin>: print every selection whose last kept and first dropped block score closer than the margin
        // (a near tie: float noise of another path or engine can keep the other block there)
        if let Some(thr) = sel_trace_margin() {
            let mut sorted = scores.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let n_top = c.idx_top_k / kp;
            let gap = sorted[n_top - 1] - sorted[n_top];
            if gap < thr {
                eprintln!("selection near-tie: token {pos}: score of the last kept block {:.7}, of the first dropped {:.7}, gap {:.2e}", sorted[n_top - 1], sorted[n_top], gap);
            }
        }
        let cells = crate::qsa::cells_from_scores(c, &scores, n).expect("more complete blocks than the budget");
        assert_eq!(cells.len(), n_sel);
        let mut sel: Vec<u32> = cells.iter().map(|&t| t as u32).collect();
        sel.resize(smax, 0);
        g.qw_write_u32(&ix.sel, &sel);
        self.qsa_tokens.set(self.qsa_tokens.get() + 1);
        Ok(match q8kv {
            Some(kv8) => g.qsa_attention_sel_q8(&qo, &gate, kv8, &ix.sel, cnt, (nh, nkv, hd, self.cap, smax)),
            None => g.qsa_attention_sel(&qo, &gate, kc, vc, &ix.sel, cnt, (nh, nkv, hd, self.cap, smax)),
        })
    }

    /// Copy the sequence state after `len` tokens to the host (waits for the card).
    pub fn checkpoint(&self, len: usize) -> Result<DevCheckpoint> {
        self.checkpoint_after(len, None)
    }

    /// [`checkpoint`](Self::checkpoint), given an earlier one of the same sequence: its K/V cells are shared, only those after it are read.
    pub fn checkpoint_after(&self, len: usize, base: Option<&DevCheckpoint>) -> Result<DevCheckpoint> {
        if kv_q8() {
            bail!("checkpoints (prefix reuse, MTP rollback) copy the f32 KV cache; LB_Q4_KV=q8 does not support them yet");
        }
        let c = &self.m.cfg;
        let (ch, cell) = (c.conv_channels(), c.n_head_kv * c.head_dim);
        let base = base.filter(|b| b.len <= len);
        let from = base.map_or(0, |b| b.len);
        let mut hs: Vec<(Handle, usize)> = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                DMixer::Lin { st2, s, .. } => {
                    hs.push((st2.clone(), 2 * 3 * ch));
                    hs.push((s.clone(), c.n_v_heads * c.head_k * c.head_k));
                }
                DMixer::Attn { kc, vc, idx, .. } => {
                    // exactly these cells: a read copies all a handle names, here it would be the whole context
                    if len > from {
                        for h in [kc, vc] {
                            hs.push((cut(h, from * cell, (len - from) * cell, self.cap * cell), (len - from) * cell));
                        }
                    }
                    if let Some(ix) = idx {
                        hs.push((ix.ring.clone(), c.kpool * 128));
                        let n = (len / c.kpool).max(1) * 128;
                        hs.push((cut(&ix.pool, 0, n, (self.cap / c.kpool).max(1) * 128), n));
                    }
                }
            }
            if let (Some(p), Some(pc)) = (&l.ple, &c.ple) {
                hs.push((p.hist.clone(), pc.hist() * c.hc_dim()));
            }
        }
        let any_idx = self.layers.iter().any(|l| matches!(&l.mixer, DMixer::Attn { idx: Some(_), .. }));
        let mut idx = Vec::new();
        let mut out = self.gpu.read_all(hs).map_err(|e| anyhow::anyhow!(e))?.into_iter();
        let (mut lin, mut ple, mut kv) = (Vec::new(), Vec::new(), Vec::new());
        for l in &self.layers {
            match &l.mixer {
                DMixer::Lin { .. } => {
                    let (mut st, s) = (out.next().unwrap(), out.next().unwrap());
                    // the two delta-net kernels keep the conv state in different halves of `st2`: the fused one double-buffers (the token
                    // at position p reads half p % 2 and writes the other, so after `len` tokens the live copy is half len % 2), the
                    // portable one shifts in place in half 0. A checkpoint carries the live copy in both halves, which either kernel
                    // reads correctly; without this a state saved on one path resumed wrong on the other (found 2026-12-10: P100 state
                    // on an AMD card gave a different first token).
                    canon_conv(&mut st, if self.simple_dn { 0 } else { len % 2 });
                    // ... and the recurrent state `[head][128][128]` is stored transposed by the portable kernel (`[head][j][i]`, so that
                    // neighbouring units touch neighbouring words) against the fused kernel's `[head][i][j]`. A checkpoint carries the
                    // fused layout. (The conv-state fix alone still resumed wrong across the two paths; this was the second difference.)
                    let mut s = s;
                    if self.simple_dn {
                        transpose_heads(&mut s, c.n_v_heads, c.head_k);
                    }
                    lin.push((st, s));
                }
                DMixer::Attn { idx: ix, .. } => {
                    if len > from {
                        kv.push((out.next().unwrap(), out.next().unwrap()));
                    }
                    if ix.is_some() {
                        idx.push((out.next().unwrap(), out.next().unwrap()));
                    } else if any_idx {
                        idx.push((Vec::new(), Vec::new()));
                    }
                }
            }
            if l.ple.is_some() {
                ple.push(out.next().unwrap());
            }
        }
        let kv = match base {
            Some(b) if len == from => b.kv.clone(),
            _ => std::sync::Arc::new(KvPart { from, kv, before: base.map(|b| b.kv.clone()) }),
        };
        Ok(DevCheckpoint { len, lin, ple, kv, idx })
    }

    /// Does this checkpoint belong to a model of this shape and fit this context? A checkpoint read from a file may come from another
    /// model, another build or a longer context; [`DevModel::restore`] itself does not look.
    pub fn check_fits(&self, cp: &DevCheckpoint) -> Result<()> {
        let c = &self.m.cfg;
        let (ch, cell) = (c.conv_channels(), c.n_head_kv * c.head_dim);
        if cp.len > self.cap {
            bail!("checkpoint of {} tokens, this context holds {}", cp.len, self.cap);
        }
        let (mut li, mut pi, mut ki) = (0usize, 0usize, 0usize);
        for (il, l) in self.layers.iter().enumerate() {
            match &l.mixer {
                DMixer::Lin { .. } => {
                    let want = (2 * 3 * ch, c.n_v_heads * c.head_k * c.head_k);
                    match cp.lin.get(li) {
                        Some((a, b)) if (a.len(), b.len()) == want => {}
                        other => bail!("checkpoint: delta-net state of layer {il} is {:?}, this model needs {:?}", other.map(|(a, b)| (a.len(), b.len())), want),
                    }
                    li += 1;
                }
                DMixer::Attn { idx, .. } => {
                    let got = cp.parts().iter().try_fold((0, 0), |n, p| p.kv.get(ki).map(|(k, v)| (n.0 + k.len(), n.1 + v.len())));
                    if got != Some((cp.len * cell, cp.len * cell)) {
                        bail!("checkpoint: K/V of layer {il} is {got:?} values, {} tokens of this model need {}", cp.len, cp.len * cell);
                    }
                    if idx.is_some() {
                        // a context beyond the selection budget needs the indexer keys of every block read so far; a checkpoint
                        // taken by a model built for a short context (or an older file) does not have them and they cannot be rebuilt
                        let want = (c.kpool * 128, (cp.len / c.kpool).max(1) * 128);
                        match cp.idx.get(ki) {
                            Some((a, b)) if (a.len(), b.len()) == want => {}
                            other => bail!("checkpoint: QSA indexer state of layer {il} is {:?}, this context (beyond {} cells) needs {:?}; take the checkpoint with the same --cap", other.map(|(a, b)| (a.len(), b.len())), c.idx_top_k, want),
                        }
                    }
                    ki += 1;
                }
            }
            if let (Some(_), Some(pc)) = (&l.ple, &c.ple) {
                match cp.ple.get(pi) {
                    Some(h) if h.len() == pc.hist() * c.hc_dim() => {}
                    other => bail!("checkpoint: PLE history of layer {il} is {:?} values, this model needs {}", other.map(|h| h.len()), pc.hist() * c.hc_dim()),
                }
                pi += 1;
            }
        }
        if (li, pi, ki) != (cp.lin.len(), cp.ple.len(), cp.kv.kv.len()) {
            bail!("checkpoint has {}/{}/{} delta-net / PLE / attention sections, this model has {li}/{pi}/{ki}", cp.lin.len(), cp.ple.len(), cp.kv.kv.len());
        }
        Ok(())
    }

    /// Put a checkpoint back on the card. K/V cells beyond `cp.len` are left as they are (never read: attention stops at the position).
    pub fn restore(&mut self, cp: &DevCheckpoint) {
        self.put_back(cp, true);
    }

    /// [`restore`](Self::restore) when the card still holds the sequence the checkpoint was taken from (or one that begins with the same
    /// `cp.len` tokens): its cells and pooled keys are there, only the running state goes back.
    pub fn restore_same(&mut self, cp: &DevCheckpoint) {
        self.put_back(cp, false);
    }

    fn put_back(&mut self, cp: &DevCheckpoint, cells: bool) {
        assert!(!kv_q8(), "restore with a q8 KV cache");
        let c = &self.m.cfg;
        let (mut li, mut pi, mut ki) = (0usize, 0usize, 0usize);
        for l in &self.layers {
            match &l.mixer {
                DMixer::Lin { st2, s, .. } => {
                    self.gpu.write_f32(st2, &cp.lin[li].0);
                    if self.simple_dn {
                        // the checkpoint holds the fused kernel's `[head][i][j]`; the portable kernel reads `[head][j][i]`
                        let mut t = cp.lin[li].1.clone();
                        transpose_heads(&mut t, c.n_v_heads, c.head_k);
                        self.gpu.write_f32(s, &t);
                    } else {
                        self.gpu.write_f32(s, &cp.lin[li].1);
                    }
                    li += 1;
                }
                DMixer::Attn { kc, vc, idx, .. } => {
                    let cell = c.n_head_kv * c.head_dim;
                    for p in cp.parts().iter().filter(|_| cells) {
                        for (h, x) in [(kc, &p.kv[ki].0), (vc, &p.kv[ki].1)] {
                            if !x.is_empty() {
                                self.gpu.write_f32(&cut(h, p.from * cell, x.len(), self.cap * cell), x);
                            }
                        }
                    }
                    if let (Some(ix), Some((ring, pool))) = (idx, cp.idx.get(ki)) {
                        self.gpu.write_f32(&ix.ring, ring);
                        if cells {
                            self.gpu.write_f32(&cut(&ix.pool, 0, pool.len(), (self.cap / c.kpool).max(1) * 128), pool);
                        }
                    }
                    ki += 1;
                }
            }
            if l.ple.is_some() {
                self.gpu.write_f32(&l.ple.as_ref().unwrap().hist, &cp.ple[pi]);
                pi += 1;
            }
        }
        let _ = self.gpu.sync();
    }

    /// Zero the recurrent state and the PLE history (a new sequence); the K/V caches need no clearing.
    pub fn reset(&mut self) {
        let c = &self.m.cfg;
        if let Some(mt) = &self.mtp {
            // the first token pairs with nothing: the row before position 0
            self.gpu.write_f32(&mt.seen.clone().offset_start(((SEEN - 1) * c.hc_dim() * 4) as u64), &vec![0f32; c.hc_dim()]);
            mt.have.set(0);
        }
        let ch = c.conv_channels();
        for l in &self.layers {
            if let DMixer::Lin { st2, s, .. } = &l.mixer {
                self.gpu.write_f32(st2, &vec![0f32; 2 * 3 * ch]);
                self.gpu.write_f32(s, &vec![0f32; c.n_v_heads * c.head_k * c.head_k]);
            }
            if let Some(p) = &l.ple {
                self.gpu.write_f32(&p.hist, &vec![0f32; c.ple.as_ref().unwrap().hist() * c.hc_dim()]);
            }
        }
    }

    /// The experts layer `il + d` would choose if its input were this layer's: its own router (`LB_Q4_AHEAD_MIXER=1`: also its own mixer).
    /// Queued behind this layer's router; returns the layer and the buffer of (expert, _) pairs. `None` when there is no such layer or it holds all its experts.
    fn early_route(&self, il: usize) -> Option<(usize, Handle)> {
        let lane = self.lane.as_ref()?;
        self.route_early(il, lane.ahead, lane.ahead_mixer, self.m.cfg.n_used).map(|(t, h, _)| (t, h))
    }

    /// The best `k` experts of layer `il + d` by its own router, asked at layer `il`; `mixer`: through its own stream mixer. Returns the layer,
    /// the (expert, _) pairs and the router's probabilities.
    fn route_early(&self, il: usize, d: usize, mixer: bool, k: usize) -> Option<(usize, Handle, Handle)> {
        let t = il + d;
        if d == 0 || t >= self.l1 || self.pins[t].is_none() {
            return None;
        }
        let (c, e, g) = (&self.m.cfg, &self.early, &self.gpu);
        let dl = &self.layers[t - self.l0];
        let input = if mixer {
            self.hc_block_into(&dl.hc_ffn, &self.ws.res, (&e.xn, &e.lo, &e.gate, &e.cur));
            &e.cur
        } else {
            &self.ws.cur
        };
        qmv(g, &self.tab, &dl.rt, input, c.n_embd, 0, &e.logits, c.n_expert + 1, 0);
        let (routes, p) = g.qw_route(&e.logits, c.n_expert, k);
        Some((t, routes, p))
    }

    fn hc_block(&self, h: &DHc, x: &Handle) {
        let w = &self.ws;
        self.hc_block_into(h, x, (&w.xn, &w.lo, &w.gate, &w.cur));
    }

    fn hc_block_into(&self, h: &DHc, x: &Handle, (xn, lo, gate, cur): (&Handle, &Handle, &Handle, &Handle)) {
        let c = &self.m.cfg;
        let (g, tab) = (&self.gpu, &self.tab);
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let lo_len = c.hc_lr + c.hc;
        g.q4_rms_rows(x, &h.norm, xn, hc, ne, hcd, ne, c.eps);
        // one launch for down (+ the injection logits when the block has them), silu folded into the up launch
        match &h.dn_inj {
            Some(m) => qmv(g, tab, m, xn, hcd, 0, lo, lo_len, 0),
            None => qmv(g, tab, &h.down, xn, hcd, 0, lo, lo_len, 0),
        }
        qmv_silu(g, tab, &h.up, lo, lo_len, 0, gate, hcd, 0, 1.0 / hc as f32);
        g.q4_hc_mix(xn, gate, cur, ne, hc);
    }

    /// The card this model runs on (for the launch trace of `qwen4-gpu-check`, `LB_Q4_LAUNCHES`).
    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// The trunk layers this card runs.
    pub fn layer_range(&self) -> std::ops::Range<usize> {
        self.l0..self.l1
    }

    fn has_ple(&self) -> bool {
        self.layers.iter().any(|l| l.ple.is_some())
    }

    /// Input of a stage that does not start the model: the hyper-connection streams of one token (`hc_dim` floats) for `forward_opt`.
    pub fn set_res(&self, v: &[f32]) {
        self.gpu.write_f32(&self.ws.res, v);
    }

    /// Input of a stage that does not start the model: the streams of `n` tokens (`n * hc_dim` floats, `[token][hc_dim]`) for `forward_batch`.
    pub fn set_res_b(&self, v: Vec<f32>) {
        let all = self.wb.cap * self.m.cfg.hc_dim();
        self.gpu.write_f32_owned(&self.wb.res.clone().offset_end(((all - v.len()) * 4) as u64), v);
    }

    /// [`set_res_b`](Self::set_res_b) from another card's `out`.
    pub fn set_res_bytes(&self, b: lb_q4_gpu::Bytes) {
        let all = self.wb.cap * self.m.cfg.hc_dim() * 4;
        self.gpu.write_bytes(&self.wb.res.clone().offset_end((all - b.len()) as u64), b);
    }

    /// One token at `pos` (sequence position, also the K/V slot). Returns the logits.
    pub fn forward(&mut self, tok: u32, pos: usize, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_opt(tok, pos, tokens, true)
    }

    /// `want_logits = false` (prompt tokens whose logits nobody reads) skips the output norm, the 248k-row head matvec and the read-back.
    pub fn forward_opt(&mut self, tok: u32, pos: usize, tokens: &[u32], want_logits: bool) -> Result<Vec<f32>> {
        let m = self.m;
        let c = &m.cfg;
        if pos >= self.cap {
            bail!("position {pos} beyond the device context {}", self.cap);
        }
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        if pos == 0 {
            self.reset();
        }
        self.place(tokens, pos, 1)?;
        self.job_mark(false);
        let began = std::time::Instant::now();
        let mut tl = began;
        self.gpu.qw_write_u32(&self.ws.pos, &[pos as u32]);
        if let Some(v) = self.picks(pos) {
            self.gpu.qw_write_u32(&self.ws.cnt, &v);
        }
        if let (Some(p), Some(t), true) = (&c.ple, &m.ple_table, self.has_ple()) {
            let t0 = std::time::Instant::now();
            let want = crate::ple::rows(p, tokens);
            let mut e = vec![0f32; want.len() * p.dim];
            self.table.read(t, &want, &mut e);
            self.prof.add("host_ple_gather", t0.elapsed().as_secs_f64());
            self.gpu.write_f32(&self.ws.ple_emb, &e);
        }
        // a later stage gets its streams from set_res
        if self.l0 == 0 {
            let mut emb = vec![0f32; ne];
            m.embed(tok, pos, self.places.borrow().as_ref(), &mut emb);
            self.gpu.write_f32(&self.ws.emb, &emb);
            self.gpu.q4_hc_init(&self.ws.emb, &self.ws.res, ne, hc);
        }
        let ts = c.rope_base.powf(-2.0 / c.n_rot as f32);
        self.prof.mark(&self.gpu, "embed+upload");
        // LB_Q4_PIPE=N (default 2, 0 = wait for every resident layer): enqueue a 1-float read after each resident layer and wait for the one N layers back
        // On CUDA, with neither LB_Q4_PIPE nor LB_Q4_SYNC_EVERY set, a token's resident layers are one chain up to the read that ends
        // the token: the waits in between are there for RADV on Vega (a long chain without a wait hangs a gfx job) and cost 3 to 4 %
        // of a token on a P100 (docs/QWEN4.md round 16).
        let no_waits = self.gpu.is_cuda() && std::env::var_os("LB_Q4_PIPE").is_none() && std::env::var_os("LB_Q4_SYNC_EVERY").is_none();
        let pipe_depth: usize = if no_waits { 0 } else { std::env::var("LB_Q4_PIPE").ok().and_then(|v| v.parse().ok()).unwrap_or(2) };
        let pipe = pipe_depth > 0;
        let gref: &Gpu = &self.gpu;
        let mut pend: std::collections::VecDeque<lb_q4_gpu::PendingRead<'_>> = std::collections::VecDeque::new();
        // resident layers keep the router's ids on the card; with the scrape on, their ids come back without a wait, after the layers
        let scraping = scraper().enabled();
        let mut res_reads: Vec<(usize, lb_q4_gpu::PendingRead<'_>)> = Vec::new();
        // experts a later layer's router named early, still being read back
        let mut guesses: Vec<(usize, lb_q4_gpu::PendingRead<'_>)> = Vec::new();
        // the same for the disk, more of them and farther ahead: (asked at layer, for layer, best first)
        let mut far: std::collections::VecDeque<(usize, usize, lb_q4_gpu::PendingRead<'_>)> = Default::default();
        if let Some(d) = &mut self.disk {
            d.ram.tokens += 1;
        }
        // LB_Q4_PAD=N (measuring only): N more small launches in every layer, on a buffer nothing reads. The token's result is the same;
        // the time it adds, divided by N x layers, is what one small launch in the chain costs on this card.
        let pad_n: usize = std::env::var("LB_Q4_PAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let pad_buf = (pad_n > 0).then(|| self.gpu.scratch(256 * 4));
        let w8_everywhere = std::env::var_os("LB_Q4_W8COPY").is_some();
        // Without a break: while the card works on a layer, the launches of the next one are put together and their commands written; they are kept
        // back until the CPU has done its part of the layer (it sees the routing in `mail`), and then only have to be handed over. Not when
        // something else is read back on the way, and not where misses are better copied to the card (a launch for the layer before).
        let flow = self.mail.as_ref().zip(self.near.as_ref()).filter(|_| {
            !self.prof.on && pad_n == 0 && qsa_pick_on_card() && sel_trace_margin().is_none() && self.lane.as_ref().is_some_and(|l| l.ahead == 0 && l.flows()) && self.disk.as_ref().is_none_or(|d| d.ahead.is_empty())
        });
        // the layer whose routing the CPU has not looked at
        let mut open: Option<usize> = None;
        // the CPU's part of layer `$b`; then what was kept back goes to the card, and only then experts are swapped in for later tokens
        macro_rules! cpu_part {
            ($b:expr, $mail:expr) => {{
                let (b, mail) = ($b, $mail);
                let tw = std::time::Instant::now();
                if let Err(e) = mail.wait() {
                    self.gpu.go();
                    bail!("layer {b}: {e}");
                }
                self.lane.as_mut().expect("measured costs").card_behind(tw.elapsed());
                let act: Vec<f32> = mail.read(0, ne).into_iter().map(f32::from_bits).collect();
                let routed = mail.read(ne, 4 * c.n_used);
                let (ids, found) = routed.split_at(2 * c.n_used);
                let ids: Vec<usize> = ids.iter().step_by(2).map(|&e| e as usize).collect();
                self.job_mark(true);
                self.count_routes(b, pos, &ids);
                Self::need(self.disk.as_mut(), &self.pins, b, &ids);
                Self::measured_moe(self.m, (&self.gpu, &self.ws, &self.tab, &self.pin_routes, self.near.as_ref()), self.writer.as_ref(), self.pins[b].as_mut().expect("a banked layer"), self.lane.as_mut().expect("measured costs"), &mut self.slots, self.disk.as_mut(), (b, b - self.l0 == self.res.len()), &ids, &act, Some(found), true);
            }};
        }
        for il in self.l0..self.l1 {
            // li: index into this card's layers (= il on a single card)
            let li = il - self.l0;
            let k = if li == 0 { 2 } else if li - 1 < self.res.len() { 0 } else { 1 };
            let spent = tl.elapsed().as_secs_f64();
            self.layer_s[k].set(self.layer_s[k].get() + spent);
            if let (1, Some(l)) = (k, &mut self.lane) {
                let c = &mut l.layers[(l.missed > 0) as usize];
                *c = (c.0 + 1, c.1 + spent);
            }
            tl = std::time::Instant::now();
            if self.lookup {
                // what a layer before named for a later one has come back by now: bring in what is not here while the card is still busy
                for (t, q) in guesses.drain(..) {
                    let v = gref.read_finish(q).map_err(|e| anyhow::anyhow!(e))?;
                    let named: Vec<usize> = v[0].chunks_exact(4).step_by(2).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
                    Self::bring_early(self.m, &self.gpu, self.writer.as_ref(), t, self.pins[t].as_mut().expect("a banked layer"), self.lane.as_mut().expect("measured costs"), &mut self.slots, &named, &self.side, self.disk.as_mut());
                }
            }
            let (dl, hl) = (&self.layers[li], &m.layers[il]);
            let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
            if let Some(p) = &dl.ple {
                let pc = c.ple.as_ref().unwrap();
                qmv(g, tab, &p.key, &w.ple_emb, 4096, 0, &w.pkey, hcd, 0);
                qmv(g, tab, &p.value, &w.ple_emb, 4096, 0, &w.pval, ne, 0);
                g.q4_ple_a(&w.pkey, &w.pval, &w.res, &p.nk, &p.nq, &p.nc, &w.pgated, &w.pnorm, ne, hc, c.eps);
                g.q4_ple_b(&w.res, &w.pgated, &w.pnorm, &p.cw, &p.hist, hcd, pos, pc.conv_kernel, pc.ngram);
            }
            self.prof.mark(g, "ple");
            self.hc_block(&dl.hc_attn, &w.res);
            self.prof.mark(g, "hc_attn");
            match &dl.mixer {
                DMixer::Attn { q, k, v, o, qn, kn, kc, vc, ks, vs, idx } => {
                    let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
                    qmv(g, tab, q, &w.cur, ne, 0, &w.qf, nh * hd * 2, 0);
                    qmv(g, tab, k, &w.cur, ne, 0, &w.kraw, nkv * hd, 0);
                    qmv(g, tab, v, &w.cur, ne, 0, &w.vraw, nkv * hd, 0);
                    let a = if let Some(ix) = idx {
                        self.attn_qsa(ix, &w.cur, (&w.qf, &w.kraw, &w.vraw), (qn, kn, kc, vc), (ks.as_ref(), vs.as_ref()), &w.pos, &w.cnt, pos)?
                    } else if let (Some(ks), Some(vs)) = (ks, vs) { g.qw_attention_q8(&w.qf, &w.kraw, &w.vraw, qn, kn, (kc, ks, vc, vs), &w.pos, (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts) } else { g.qw_attention(&w.qf, &w.kraw, &w.vraw, qn, kn, kc, vc, &w.pos, (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts) };
                    qmv(g, tab, o, &a, nh * hd, 0, &w.aout, ne, 0);
                }
                DMixer::Lin { qz, qkv: _, z: _, ba, conv, a, dt, norm, out, st2, s } => {
                    let ch = c.conv_channels();
                    // qkv and z are one tensor: one launch into [qkv | z] (`w.z` is a view of the second part)
                    qmv(g, tab, qz, &w.cur, ne, 0, &w.qkv, ch + c.d_inner, 0);
                    qmv(g, tab, ba, &w.cur, ne, 0, &w.ba, 2 * c.n_v_heads, 0);
                    if self.simple_dn {
                        g.q4_delta_net_simple(&w.qkv, &w.z, &w.ba, conv, dt, a, norm, st2, s, &w.conv, &w.dn_out, ch, c.n_k_heads, c.n_v_heads, c.eps);
                        qmv(g, tab, out, &w.dn_out, c.d_inner, 0, &w.aout, ne, 0);
                    } else {
                        let (o, _) = g.qw_delta_net_gate(&w.qkv, &w.z, &w.ba, conv, dt, a, norm, st2, s, &w.pos, (ch, c.d_conv, c.n_k_heads, c.n_v_heads, c.head_k, c.head_k), c.eps, true);
                        qmv(g, tab, out, &o, c.d_inner, 0, &w.aout, ne, 0);
                    }
                }
            }
            self.prof.mark(g, if matches!(dl.mixer, DMixer::Attn { .. }) { "mixer_attn" } else { "mixer_delta" });
            g.q4_hc_combine(&w.res, &w.aout, &w.inj, ne, hc);
            self.hc_block(&dl.hc_ffn, &w.res);
            if let Some(pb) = &pad_buf {
                for _ in 0..pad_n {
                    g.q4_silu_scale(pb, 256, 1.0);
                }
            }
            self.prof.mark(g, "hc_ffn");
            let banked = li >= self.res.len() && self.lane.is_some() && self.pins[il].is_some();
            let lookup = banked && self.lookup;
            if lookup {
                let pl = self.pins[il].as_mut().expect("a banked layer");
                self.lane.as_mut().expect("measured costs").wait_early(|| pl.coming.iter().all(|c| c.2.done()));
                pl.settle(il, self.disk.as_mut());
                pl.show(g);
            }
            // router, shared expert (queued before the read-back so the card works while the host decides)
            qmv(g, tab, &dl.rt, &w.cur, ne, 0, &w.logits_r, c.n_expert + 1, 0);
            let (routes, weights) = g.qw_route(&w.logits_r, c.n_expert, c.n_used);
            let mut asked = None;
            // later layers' routing, asked from here: for the card (`LB_Q4_AHEAD`) and for the RAM in front of the disk
            macro_rules! ask_ahead {
                () => {
                    if let Some((t, h)) = self.early_route(il) {
                        guesses.push((t, gref.read_begin(vec![(h, 8 * c.n_used)])));
                    }
                    if let Some(d) = &self.disk {
                        for &n in &d.ahead {
                            if let Some((t, h, p)) = self.route_early(il, n, true, d.best) {
                                far.push_back((il, t, gref.read_begin(vec![(h, 8 * d.best), (p, 4 * d.best)])));
                            }
                        }
                    }
                };
            }
            if lookup {
                // the routing goes out first; while it travels and the CPU makes up its mind the card works on the experts it has and the shared one
                let pl = self.pins[il].as_ref().expect("a banked layer");
                g.qw_slots(&routes, &pl.table.0, c.n_expert, &self.card_pos, c.n_used);
                if let Some((mail, _)) = flow {
                    g.qw_tell(&w.cur, &routes, &self.card_pos, mail, ne, c.n_used);
                } else {
                    asked = Some(gref.read_begin(vec![(routes.clone(), 8 * c.n_used), (w.cur.clone(), 4 * ne), (self.card_pos.clone(), 8 * c.n_used)]));
                    ask_ahead!();
                }
                experts_on_card(m, (g, w, tab), (&pl.h, pl.words, pl.stride), il, &self.card_pos);
            }
            // the slot paths below combine from `w8`; a resident layer combines from `weights` itself, so it needs no copy
            // (`LB_Q4_W8COPY=1`: the copy in every layer, as before 2026-12-23)
            if li >= self.res.len() || w8_everywhere {
                g.q4_copy(&weights, &w.w8, c.n_used, c.n_used, 0);
            }
            qmv(g, tab, &dl.shgu, &w.cur, ne, 0, &w.sh_g, 2 * c.ff_shexp, 0);
            g.q4_silu_mul(&w.sh_g, &w.sh_u, &w.sh_h, c.ff_shexp);
            qmv(g, tab, &dl.sh_down, &w.sh_h, c.ff_shexp, 0, &w.sh_o, ne, 0);
            if scraping && li < self.res.len() {
                res_reads.push((il, gref.read_begin(vec![(routes.clone(), 8 * c.n_used)])));
            }
            if li < self.res.len() {
                let rl = &self.res;
                // no read-back: the router's ids stay on the card and index the layer's expert buffer
                let r = &rl[li];
                let ff = c.ff_exp;
                let mkm = |ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: r.h.clone(), w_words: r.words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
                let kk = c.n_used;
                let per_g = hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert;
                if hl.gate_exps.ty == hl.up_exps.ty && per_g % 4 == 0 && r.off[1] == per_g && std::env::var_os("LB_Q4_NOGU").is_none() {
                    // gate and up of an expert are adjacent in the file: one launch, outputs [k][gate | up]
                    qmv_multi(g, tab, &mkm(hl.gate_exps.ty, 2 * ff, ne, r.off[0]), &w.cur, ne, 0, &w.eg, 2 * kk * ff, 0, kk, r.stride, 0, &routes, 2 * kk);
                    g.q4_silu_mul_gu(&w.eg, &w.eh, ff, kk);
                } else {
                    qmv_multi(g, tab, &mkm(hl.gate_exps.ty, ff, ne, r.off[0]), &w.cur, ne, 0, &w.eg, kk * ff, 0, kk, r.stride, 0, &routes, 2 * kk);
                    qmv_multi(g, tab, &mkm(hl.up_exps.ty, ff, ne, r.off[1]), &w.cur, ne, 0, &w.eu, kk * ff, 0, kk, r.stride, 0, &routes, 2 * kk);
                    g.q4_silu_mul(&w.eg, &w.eu, &w.eh, kk * ff);
                }
                qmv_multi(g, tab, &mkm(hl.down_exps.ty, ne, ff, r.off[2]), &w.eh, kk * ff, 0, &w.ey, kk * ne, 0, kk, r.stride, ff, &routes, 2 * kk);
                let f = g.qw_moe_combine(&w.zeros, &w.ey, &weights, &w.sh_o, &w.sg, 1, 0, ne, kk);
                g.q4_hc_combine(&w.res, &f, &w.inj, ne, hc);
                self.prof.mark(g, "moe_resident");
                if pipe {
                    if pend.len() >= pipe_depth {
                        let p = pend.pop_front().unwrap();
                        let tw = std::time::Instant::now();
                        let _ = gref.read_finish(p);
                        self.wait_s.set(self.wait_s.get() + tw.elapsed().as_secs_f64());
                        self.job_mark(true);
                    }
                    pend.push_back(gref.read_begin(vec![(w.sg.clone(), 1)]));
                } else if let Some(n) = self.sync_every.filter(|_| !no_waits) {
                    if il % n == 0 {
                        let tw = std::time::Instant::now();
                        let _ = g.sync();
                        self.wait_s.set(self.wait_s.get() + tw.elapsed().as_secs_f64());
                        self.job_mark(true);
                    }
                }
                continue;
            }
            while let Some(p) = pend.pop_front() {
                let _ = gref.read_finish(p);
            }
            if let (true, Some((mail, (from, rows)))) = (lookup, flow) {
                match open.replace(il) {
                    Some(b) => {
                        g.ready();
                        cpu_part!(b, mail);
                    }
                    None => g.submit_now(),
                }
                let (g, w) = (&self.gpu, &self.ws);
                g.hold();
                let f = g.qw_moe_combine_from(&w.zeros, &w.ey, &rows.h, &from.h, &w.w8, &w.sh_o, &w.sg, 1, 0, ne, c.n_used);
                g.q4_hc_combine(&w.res, &f, &w.inj, ne, hc);
                continue;
            }
            if lookup {
                g.submit_now();
            }
            self.prof.mark(g, if lookup { "route+experts+shared" } else { "route+shared" });
            let mut act: Vec<f32> = Vec::new();
            let mut found: Option<Vec<u32>> = None;
            let r: Vec<u32> = if banked {
                // the experts' input comes back in the same wait, for those the CPU will compute; a later layer's routing is queued behind it
                let p = asked.take().unwrap_or_else(|| {
                    let p = gref.read_begin(vec![(routes.clone(), 8 * c.n_used), (w.cur.clone(), 4 * ne)]);
                    ask_ahead!();
                    p
                });
                if let Some(i) = guesses.iter().position(|q| q.0 == il) {
                    // the card works on this layer up to its router: time to bring in what an earlier layer named for it
                    let (_, q) = guesses.swap_remove(i);
                    let v = g.read_finish(q).map_err(|e| anyhow::anyhow!(e))?;
                    let named: Vec<usize> = v[0].chunks_exact(4).step_by(2).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
                    Self::bring_early(self.m, &self.gpu, self.writer.as_ref(), il, self.pins[il].as_mut().expect("a banked layer"), self.lane.as_mut().expect("measured costs"), &mut self.slots, &named, &self.side, self.disk.as_mut());
                }
                let tw = std::time::Instant::now();
                let v = g.read_finish(p).map_err(|e| anyhow::anyhow!(e))?;
                self.lane.as_mut().expect("measured costs").card_behind(tw.elapsed());
                found = v.get(2).map(|b| b.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect());
                act = v[1].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                // what the layers before this one asked about later layers was queued ahead of this layer's own work: it is here
                while far.front().is_some_and(|q| q.0 < il) {
                    let (_, t, q) = far.pop_front().expect("one is there");
                    let named = g.read_finish(q).map_err(|e| anyhow::anyhow!(e))?;
                    let bank = &self.pins[t].as_ref().expect("a banked layer").bank.as_ref().expect("a bank").0;
                    if let (Some(d), true) = (&mut self.disk, t > il) {
                        let word = |b: &[u8]| u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        let p: Vec<f32> = named[1].chunks_exact(4).map(|b| f32::from_bits(word(b))).collect();
                        let last = p[self.m.cfg.n_used.min(p.len()) - 1];
                        let experts = named[0].chunks_exact(4).step_by(2).map(|b| word(b) as usize);
                        d.ram.guess(t, experts.zip(&p).filter(|&(e, _)| bank.idx[e] == u32::MAX).map(|(e, &p)| (crate::stage::kind(p, last), e)));
                    }
                }
                v[0].chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
            } else {
                g.read_u32(&routes, 2 * c.n_used).map_err(|e| anyhow::anyhow!(e))?
            };
            self.job_mark(true);
            let ids: Vec<usize> = (0..c.n_used).map(|k| r[2 * k] as usize).collect();
            let ff = c.ff_exp;
            fn eb<'q>(q: &QuantMat<'q>, e: usize, n_expert: usize) -> (&'q [u8], usize) {
                let per = q.row_bytes() * q.rows / n_expert;
                (&q.bytes[e * per..(e + 1) * per], per)
            }
            self.prof.mark(g, "readback");
            self.count_routes(il, pos, &ids);
            if banked {
                Self::need(self.disk.as_mut(), &self.pins, il, &ids);
                Self::measured_moe(self.m, (&self.gpu, &self.ws, &self.tab, &self.pin_routes, self.near.as_ref()), self.writer.as_ref(), self.pins[il].as_mut().expect("a banked layer"), self.lane.as_mut().expect("measured costs"), &mut self.slots, self.disk.as_mut(), (il, li == self.res.len()), &ids, &act, found.as_deref(), false);
                self.prof.mark(&self.gpu, "moe_measured");
                continue;
            }
            if let Some(pl) = &self.pins[il] {
                // pinned layer: misses go to the staging slots at the end of the layer buffer, then the same three launches as a resident layer
                let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
                let kk = c.n_used;
                let mut pos_ids = vec![0u32; 2 * kk];
                let mut nmiss = 0usize;
                for (k, &e) in ids.iter().enumerate() {
                    let ix = pl.idx[e];
                    if ix != u32::MAX {
                        pos_ids[2 * k] = ix;
                        self.slots.pinned_hits += 1;
                        self.slots.hits += 1;
                    } else {
                        let t0 = std::time::Instant::now();
                        let src = [eb(&hl.gate_exps, e, c.n_expert).0, eb(&hl.up_exps, e, c.n_expert).0, eb(&hl.down_exps, e, c.n_expert).0];
                        let view = pl.h.clone().offset_start(((pl.n + nmiss) * pl.stride) as u64);
                        write_slot(g, &view, src, pl.stride);
                        pos_ids[2 * k] = (pl.n + nmiss) as u32;
                        nmiss += 1;
                        self.slots.misses += 1;
                        self.slots.bytes_in += pl.stride as u64;
                        self.slots.fill_s += t0.elapsed().as_secs_f64();
                    }
                }
                g.write_u32(&self.pin_routes, &pos_ids);
                self.prof.mark(g, "slot_fill");
                self.job_mark(false);
                let r = ResLayer { h: pl.h.clone(), words: pl.words, stride: pl.stride, off: [0, per_part_b(&hl.gate_exps, c.n_expert), per_part_b(&hl.gate_exps, c.n_expert) + per_part_b(&hl.up_exps, c.n_expert)] };
                let ff = c.ff_exp;
                let mkm = |ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: r.h.clone(), w_words: r.words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
                let pr = &self.pin_routes;
                let per_g = hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert;
                if hl.gate_exps.ty == hl.up_exps.ty && per_g % 4 == 0 && r.off[1] == per_g {
                    qmv_multi(g, tab, &mkm(hl.gate_exps.ty, 2 * ff, ne, r.off[0]), &w.cur, ne, 0, &w.eg, 2 * kk * ff, 0, kk, r.stride, 0, pr, 2 * kk);
                    g.q4_silu_mul_gu(&w.eg, &w.eh, ff, kk);
                } else {
                    qmv_multi(g, tab, &mkm(hl.gate_exps.ty, ff, ne, r.off[0]), &w.cur, ne, 0, &w.eg, kk * ff, 0, kk, r.stride, 0, pr, 2 * kk);
                    qmv_multi(g, tab, &mkm(hl.up_exps.ty, ff, ne, r.off[1]), &w.cur, ne, 0, &w.eu, kk * ff, 0, kk, r.stride, 0, pr, 2 * kk);
                    g.q4_silu_mul(&w.eg, &w.eu, &w.eh, kk * ff);
                }
                qmv_multi(g, tab, &mkm(hl.down_exps.ty, ne, ff, r.off[2]), &w.eh, kk * ff, 0, &w.ey, kk * ne, 0, kk, r.stride, ff, pr, 2 * kk);
                let f = g.qw_moe_combine(&w.zeros, &w.ey, &w.w8, &w.sh_o, &w.sg, 1, 0, ne, kk);
                g.q4_hc_combine(&w.res, &f, &w.inj, ne, hc);
                self.prof.mark(g, "moe_pinned");
                continue;
            }
            let slot_of = self.slots.ensure_set(&self.gpu, il, &ids, &|e| [eb(&hl.gate_exps, e, c.n_expert).0, eb(&hl.up_exps, e, c.n_expert).0, eb(&hl.down_exps, e, c.n_expert).0]);
            self.prof.mark(&self.gpu, "slot_fill");
            self.job_mark(false);
            let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
            let mk = |ty: GgmlType, rows: usize, cols: usize, off: usize, s: usize| -> IqMat {
                let rb = ty.row_bytes(cols).unwrap();
                IqMat { w: self.slots.handles[s].clone(), w_words: self.slots.slot_bytes / 4, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: rb, w_off: off }
            };
            let per_g = hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert;
            let per_u = hl.up_exps.row_bytes() * hl.up_exps.rows / c.n_expert;
            let (og, ou, od) = (0usize, per_g.div_ceil(4) * 4, per_g.div_ceil(4) * 4 + per_u.div_ceil(4) * 4);
            for (k, &s) in slot_of.iter().enumerate() {
                qmv(g, tab, &mk(hl.gate_exps.ty, ff, ne, og, s), &w.cur, ne, 0, &w.eg, c.n_used * ff, k * ff);
                qmv(g, tab, &mk(hl.up_exps.ty, ff, ne, ou, s), &w.cur, ne, 0, &w.eu, c.n_used * ff, k * ff);
            }
            g.q4_silu_mul(&w.eg, &w.eu, &w.eh, c.n_used * ff);
            for (k, &s) in slot_of.iter().enumerate() {
                qmv(g, tab, &mk(hl.down_exps.ty, ne, ff, od, s), &w.eh, c.n_used * ff, k * ff, &w.ey, c.n_used * ne, k * ne);
            }
            self.prof.mark(g, "experts");
            let f = g.qw_moe_combine(&w.zeros, &w.ey, &w.w8, &w.sh_o, &w.sg, 1, 0, ne, c.n_used);
            g.q4_hc_combine(&w.res, &f, &w.inj, ne, hc);
            self.prof.mark(g, "moe_combine");
        }
        let k = if self.l1 - self.l0 == self.res.len() { 0 } else { 1 };
        self.layer_s[k].set(self.layer_s[k].get() + tl.elapsed().as_secs_f64());
        tl = std::time::Instant::now();
        while let Some(p) = pend.pop_front() {
            let _ = gref.read_finish(p);
        }
        let mut logits = None;
        if let (Some(b), Some((mail, _))) = (open.take(), flow) {
            logits = want_logits.then(|| self.head_launches()).flatten();
            self.gpu.ready();
            cpu_part!(b, mail);
        }
        // (without the head: the same launches in every token)
        if let Some(d) = &mut self.disk {
            d.took(began.elapsed().as_secs_f64() * 1e3);
        }
        for (il, p) in res_reads {
            if let Ok(v) = gref.read_finish(p) {
                // the ids are the even words, as the read-backs above take them
                let ids: Vec<usize> = v[0].chunks_exact(4).step_by(2).take(c.n_used).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect();
                self.scrape_routes(il, pos, &ids, c.n_used);
            }
        }
        // a stage that does not end the model hands its streams to the next card (whether or not anyone wants logits)
        if self.head.is_none() || self.output.is_none() {
            let r = self.gpu.read_all(vec![(self.ws.res.clone(), hcd)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
            self.job_mark(true);
            return Ok(r);
        }
        if !want_logits {
            self.mtp_saw(&self.ws.res, tokens, pos, 1)?;
            let _ = self.gpu.sync_recycle();
            self.job_mark(true);
            return Ok(Vec::new());
        }
        let logits = logits.or_else(|| self.head_launches()).expect("this card has the head");
        self.prof.mark(&self.gpu, "head");
        let l = self.gpu.read_all(vec![(logits, c.vocab)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        self.layer_s[3].set(self.layer_s[3].get() + tl.elapsed().as_secs_f64());
        self.mtp_saw(&self.ws.res, tokens, pos, 1)?;
        self.job_mark(true);
        Ok(l)
    }

    /// The output mixer and the head behind the last layer; where the logits will be. `None`: another card has them.
    fn head_launches(&self) -> Option<Handle> {
        let (g, w, c) = (&self.gpu, &self.ws, &self.m.cfg);
        let (head, output) = self.head.as_ref().zip(self.output.as_ref())?;
        self.hc_block(head, &w.res);
        Some(match &self.head_nat {
            // one small launch puts the activation in the order that kernel reads, then the head
            Some(nat) => nat.launch(g, &w.cur, 1),
            None => {
                qmv(g, &self.tab, output, &w.cur, c.n_embd, 0, &w.logits, c.vocab, 0);
                w.logits.clone()
            }
        })
    }

    /// The routed experts of a layer whose experts are only partly on the card (`LB_Q4_LANE=1`). `act` = the experts' input on the host.
    /// Misses are split between the CPU and a copy by the costs measured at load; the card computes its experts meanwhile. Afterwards an
    /// expert the CPU had to compute takes the slot of one used less, when the difference in recent use pays for the copy.
    /// With another machine ([`crate::lane::FarSide`]) a share of the misses goes there first and is collected last ([`Lane::split`]).
    /// `flow`: what adds the experts up is among the launches that are kept back, so nothing is copied to the card, and then they are let go.
    #[allow(clippy::too_many_arguments)]
    fn measured_moe(m: &Model<'a>, (g, w, tab, pin_routes, near): (&Gpu, &Ws, &Handle, &Handle, Option<&(HostBuf, HostBuf)>), writer: Option<&BarWriter>, pl: &mut PinLayer, lane: &mut Lane, slots: &mut Slots, mut disk: Option<&mut crate::stage::Stage>, (il, first): (usize, bool), ids: &[usize], act: &[f32], found: Option<&[u32]>, flow: bool) {
        let c = &m.cfg;
        let (ne, hc, ff, kk) = (c.n_embd, c.hc, c.ff_exp, c.n_used);
        let hl = &m.layers[il];
        pl.settle(il, disk.as_deref_mut());
        let (bank, ci) = pl.bank.as_mut().expect("a bank");
        if first {
            lane.begin(1);
        }
        bank.fade(lane.fades);
        // was each guess for this layer right? By rank among the guesses that were not on the card
        for (rank, e) in pl.guessed.drain(..) {
            let at = ids.iter().position(|&x| x == e);
            lane.guess[rank].0 += 1;
            lane.guess[rank].1 += at.is_some() as u64;
            lane.in_time += at.is_some_and(|k| found.is_some_and(|f| f[2 * k] != NO_EXPERT)) as u64;
        }
        let (words, stride) = (pl.words, pl.stride);
        let slot_h = |h: &Handle, s: usize| h.clone().offset_start((s * stride) as u64);
        let mut miss: Vec<usize> = Vec::new();
        for (k, &e) in ids.iter().enumerate() {
            bank.heat[e] += 1.0;
            // what the card looked up itself (`found`) counts: an expert that has arrived since is one it did not have
            if found.map_or(bank.idx[e], |f| f[2 * k]) == NO_EXPERT { miss.push(k) }
        }
        slots.hits += (kk - miss.len()) as u64;
        slots.pinned_hits += (kk - miss.len()) as u64;
        slots.misses += miss.len() as u64;
        lane.missed = miss.len();
        // the experts used most lately are the ones worth a copy
        miss.sort_by(|&a, &b| bank.heat[ids[a]].total_cmp(&bank.heat[ids[b]]));
        // the shares: what the other machine takes leaves first and is computed while this one does the rest
        let link = lane.far.as_ref().map(|f| f.link.clone());
        let turn = link.as_ref().filter(|_| !miss.is_empty()).and_then(|l| l.turn());
        let absent = |k: usize| disk.as_deref().is_some_and(|d| d.ram.ready(il, ids[k]).is_none());
        let n_absent = if turn.is_some() { miss.iter().filter(|&&k| absent(k)).count() } else { 0 };
        let mut away: Vec<usize> = turn.as_ref().map_or(Vec::new(), |t| miss.iter().copied().filter(|&k| t.holds(il, ids[k])).collect());
        // those that would wait for the disk before the others, then those used least
        away.sort_by_key(|&k| !absent(k));
        let mut share = lane.split(*ci, miss.len(), n_absent, away.len(), !flow);
        away.truncate(share.far);
        let sent = turn.filter(|_| share.far > 0).and_then(|t| t.send(&Ask { layer: il as u16, ids: away.iter().map(|&k| ids[k] as u16).collect(), x: act }));
        if sent.is_none() && share.far > 0 {
            away.clear();
            share = lane.split(*ci, miss.len(), n_absent, 0, !flow);
        }
        let rest: Vec<usize> = miss.iter().copied().filter(|k| !away.contains(k)).collect();
        let (cpu, copy) = rest.split_at(rest.len() - share.copy);
        // the rows that come from the host, whoever computed them
        let host: Vec<usize> = miss.iter().copied().filter(|k| !copy.contains(k)).collect();
        for &k in copy {
            let (s, _) = bank.victim(ids).expect("more slots than experts a token");
            write_slot(g, &slot_h(&pl.h, s), expert_bytes(m, disk.as_deref(), il, ids[k]), stride);
            bank.put(ids[k], s);
            slots.bytes_in += stride as u64;
            lane.n_copy += 1;
        }
        // the card: one launch for all it has, which leaves out those the CPU computes; it has begun when it looked them up itself
        let list = |on_it: &dyn Fn(usize) -> bool| -> Vec<u32> { (0..2 * kk).map(|i| if i % 2 == 1 { 0 } else if on_it(i / 2) { bank.idx[ids[i / 2]] } else { NO_EXPERT }).collect() };
        if let Some((from, _)) = near {
            // SAFETY: the launches that read it are those of the layer before; they have ended (this layer's routing was read back behind them)
            unsafe { from.write(0, &list(&|k| !host.contains(&k))) };
        }
        let mut queued = false;
        if found.is_some() {
            if !copy.is_empty() {
                g.write_u32(pin_routes, &list(&|k| copy.contains(&k)));
                experts_on_card(m, (g, w, tab), (&pl.h, words, stride), il, pin_routes);
                queued = true;
            }
        } else if host.len() < kk {
            let pr = match near {
                Some((from, _)) => &from.h,
                None => {
                    g.write_u32(pin_routes, &list(&|k| !host.contains(&k)));
                    pin_routes
                }
            };
            experts_on_card(m, (g, w, tab), (&pl.h, words, stride), il, pr);
            queued = true;
        }
        if !host.is_empty() {
            // the card works on its experts meanwhile
            if queued {
                g.submit_now();
            }
            // a function, not a closure: the bytes of each round are borrowed for that round only
            fn mat<'s>(q: &QuantMat<'_>, n: usize, bytes: &'s [u8]) -> QuantMat<'s> {
                QuantMat { ty: q.ty, rows: q.rows / n, cols: q.cols, bytes }
            }
            let put = |k: usize, y: &[f32]| match near {
                // SAFETY: as above, only the layer before read it; the launch below is submitted after this
                Some((_, rows)) => unsafe { rows.write(k * ne, y) },
                None => g.write_f32(&w.ey.clone().offset_start((k * ne * 4) as u64), y),
            };
            let here = |lane: &mut Lane, mut todo: Vec<usize>| {
                let (late, mut disk_ms) = (if disk.is_some() { todo.iter().filter(|&&k| absent(k)).count() } else { 0 }, 0.0);
                while !todo.is_empty() {
                    // what is in RAM first; the rest is on its way from the disk meanwhile
                    let (now, from_map, ms) = crate::stage::Stage::next(disk.as_deref(), il, &mut todo, |k| ids[k]);
                    if disk.is_some() {
                        lane.waited(now.len(), ms);
                        disk_ms += ms;
                    }
                    let mats: Vec<_> = now.iter().map(|&k| { let [x, y, z] = expert_bytes(m, disk.as_deref(), il, ids[k]); (mat(&hl.gate_exps, c.n_expert, x), mat(&hl.up_exps, c.n_expert, y), mat(&hl.down_exps, c.n_expert, z)) }).collect();
                    lane.compute(*ci, &mats, act, from_map);
                    now.iter().enumerate().for_each(|(j, &k)| put(k, &lane.out[j][..ne]));
                }
                lane.disk_took(late, disk_ms);
            };
            here(lane, cpu.to_vec());
            if let Some(sent) = sent {
                let (y, took) = sent.collect();
                lane.far_took(*ci, away.len(), took, y.is_some());
                match y {
                    Some(y) => away.iter().zip(y.chunks_exact(ne)).for_each(|(&k, y)| put(k, y)),
                    None => here(lane, std::mem::take(&mut away)),
                }
            }
        }
        if flow {
            g.go();
        } else {
            let f = match near {
                Some((from, rows)) if !host.is_empty() => g.qw_moe_combine_from(&w.zeros, &w.ey, &rows.h, &from.h, &w.w8, &w.sh_o, &w.sg, 1, 0, ne, kk),
                _ => g.qw_moe_combine(&w.zeros, &w.ey, &w.w8, &w.sh_o, &w.sg, 1, 0, ne, kk),
            };
            g.q4_hc_combine(&w.res, &f, &w.inj, ne, hc);
        }
        // for the coming tokens
        let margin = lane.margin(*ci);
        for &k in host.iter().rev() {
            if lane.swapped_now >= lane.swaps { break }
            let e = ids[k];
            if bank.idx[e] != u32::MAX || pl.coming.iter().any(|c| c.0 == e) { continue }
            let Some((s, cold)) = bank.victim(ids) else { break };
            if bank.heat[e] < cold + margin { break }
            // the other machine computed it while its bytes are still on their way here: not worth waiting for
            if away.contains(&k) && disk.as_deref().is_some_and(|d| d.ram.ready(il, e).is_none()) { continue }
            let t = std::time::Instant::now();
            swap_in(m, g, writer, (&pl.h, stride, pl.place.as_ref(), &mut pl.coming), bank, disk.as_deref_mut(), il, e, s);
            slots.bytes_in += stride as u64;
            lane.swapped_now += 1;
            lane.n_swap += 1;
            lane.swap_s += t.elapsed().as_secs_f64();
        }
    }

    /// Experts named early for layer `il` (best first) that are not on the card: copied on a stream of their own, so the card's work goes on.
    /// Only ranks that have been right often enough to pay for a copy.
    #[allow(clippy::too_many_arguments)]
    fn bring_early(m: &Model<'a>, g: &Gpu, writer: Option<&BarWriter>, il: usize, pl: &mut PinLayer, lane: &mut Lane, slots: &mut Slots, named: &[usize], side: &lb_q4_gpu::SideStream, mut disk: Option<&mut crate::stage::Stage>) {
        let ts = std::time::Instant::now();
        pl.settle(il, disk.as_deref_mut());
        let (h, stride, guessed) = (&pl.h, pl.stride, &mut pl.guessed);
        let (bk, ci) = pl.bank.as_mut().expect("a bank");
        guessed.clear();
        let need = lane.ahead_p.unwrap_or_else(|| lane.costs[*ci].guess_pays());
        for (rank, &e) in named.iter().enumerate() {
            if bk.idx[e] != u32::MAX {
                continue;
            }
            guessed.push((rank, e));
            // from the disk it would hold up this thread; it is asked for by the farther guesses, and the CPU computes it if it comes too late
            let here = disk.as_ref().is_none_or(|d| d.ram.ready(il, e).is_some());
            if !here || lane.guess_right(rank) < need || pl.coming.iter().any(|c| c.0 == e) { continue }
            let Some((s, _)) = bk.victim(named) else { break };
            let mut put = || swap_in(m, g, writer, (h, stride, pl.place.as_ref(), &mut pl.coming), bk, disk.as_deref_mut(), il, e, s);
            if lane.ahead_side { g.on_stream(side, put) } else { put() }
            slots.bytes_in += stride as u64;
            lane.n_early += 1;
        }
        lane.early_s += ts.elapsed().as_secs_f64();
    }

    /// What the measured misses did so far (`None` without `LB_Q4_LANE`).
    pub fn lane_report(&self) -> Option<String> {
        self.lane.as_ref().map(|l| l.report() + &self.disk.as_ref().map_or(String::new(), |d| format!("\n{}{}", d.ram.report(), if std::env::var_os("LB_Q4_STAGE_KINDS").is_some() { format!("\nguesses by kind: {}", d.ram.kinds()) } else { String::new() })))
    }

    /// Tokens a call of [`forward_batch`](Self::forward_batch) should get at most: the buffers' size (`LB_Q4_BATCH`), less when some layers'
    /// experts go through the slot ring and it could not hold all the experts of a layer that many tokens may pick.
    pub fn batch_cap(&self) -> usize {
        let slots = self.slots.handles.len();
        if self.lane.is_some() {
            return self.wb.cap; // what the ring cannot hold at once goes through it in rounds
        }
        if self.res.len() < self.layers.len() && slots < self.n_expert {
            return self.wb.cap.min((slots / self.m.cfg.n_used).max(1));
        }
        self.wb.cap
    }

    /// True when `wb.cur_h` has the result too, in half precision.
    fn hc_block_b(&self, h: &DHc, x: &Handle, t0: usize, t1: usize) -> bool {
        let c = &self.m.cfg;
        let (g, wb, tab) = (&self.gpu, &self.wb, &self.tab);
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let n = t1 - t0;
        let vw = |h: &Handle, i: usize, st: usize| h.clone().offset_start((i * st * 4) as u64);
        let dn = h.dn_inj.as_ref().unwrap_or(&h.down);
        if t0 == 0 && n >= 64 && g.hc_half_ok(ne) && hcd % 64 == 0 && gemm_pays(g, dn, n) && takes_half(g, dn) {
            // the normed streams and the block's input are made in half precision once, for all the products that take them
            g.hc_rms_half(x, &h.norm, &wb.xn, n * hc, ne, ne, hc, c.eps);
            iq_gemm_ready(g, tab, dn, n, &wb.xn, &wb.lo, wb.cap * wb.s_lo, 0, wb.s_lo);
            mm_silu(g, tab, &h.up, n, &wb.lo, wb.cap * wb.s_lo, 0, wb.s_lo, &wb.gate, wb.cap * hcd, 0, hcd, 1.0 / hc as f32);
            g.hc_mix_half(&wb.xn, &wb.gate, &wb.cur, &wb.cur_h, ne, hc, n);
            return true;
        }
        g.q4_rms_rows_b(&vw(x, t0, hcd), &h.norm, &vw(&wb.xn, t0, hcd), n * hc, ne, hcd, ne, hc, c.eps);
        mm(g, tab, dn, n, &wb.xn, wb.cap * hcd, t0 * hcd, hcd, &wb.lo, wb.cap * wb.s_lo, t0 * wb.s_lo, wb.s_lo);
        mm_silu(g, tab, &h.up, n, &wb.lo, wb.cap * wb.s_lo, t0 * wb.s_lo, wb.s_lo, &wb.gate, wb.cap * hcd, t0 * hcd, hcd, 1.0 / hc as f32);
        g.q4_b_hc_mix(&vw(&wb.xn, t0, hcd), &vw(&wb.gate, t0, hcd), &vw(&wb.cur, t0, ne), ne, hc, n);
        false
    }

    /// Whether a [`HostIn`] made on another thread can serve this card's next batch: it starts the model and reads the n-gram table from the file.
    pub fn takes_input_ahead(&self) -> bool {
        self.l0 == 0 && !self.table.is_far()
    }

    pub(crate) fn model(&self) -> &'m Model<'a> {
        self.m
    }

    pub fn has_ngrams(&self) -> bool {
        self.has_ple()
    }

    /// The input of the next [`forward_batch`](Self::forward_batch) (used only when position and length are its own).
    pub fn give_input(&mut self, i: HostIn) {
        self.next_in = Some(i);
    }

    /// `toks.len()` consecutive tokens at positions `pos0..` through the whole model, layer by layer: the dense matvecs run once for the whole
    /// batch (the weights of a row are decoded once for up to 8 tokens), the order-dependent parts (delta-net state, attention, PLE history) run
    /// token after token on the same queue. `tokens` is the sequence up to and including the last token of the batch (for the n-gram hash).
    pub fn forward_batch(&mut self, toks: &[u32], pos0: usize, tokens: &[u32], want: Want) -> Result<Vec<f32>> {
        let n = toks.len();
        if n == 0 || n > self.wb.cap {
            bail!("batch of {n} tokens: capacity {}", self.wb.cap);
        }
        if !matches!(want, Want::None | Want::Last) && n > logit_rows() {
            bail!("logits of every position: at most {} tokens a batch, got {n}", logit_rows());
        }
        if pos0 + n > self.cap {
            bail!("position {} beyond the device context {}", pos0 + n, self.cap);
        }
        if pos0 == 0 {
            self.reset();
        }
        let t_in = std::time::Instant::now();
        let ahead = self.next_in.take();
        self.place(tokens, pos0, n)?;
        self.job_mark(false);
        if let Some(d) = &mut self.disk {
            d.pause();
        }
        let check = matches!(want, Want::Check | Want::CheckAll) && n > 1;
        if check {
            self.make_keep(n)?;
        }
        let m = self.m;
        let c = &m.cfg;
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let (g, wb, tab) = (&self.gpu, &self.wb, &self.tab);
        if check {
            if n > self.check_most() {
                bail!("a pass of {n} tokens cannot be taken back in this context: at most {}", self.check_most());
            }
            for (l, saved) in self.layers.iter().zip(&self.keep.as_ref().unwrap().ring) {
                if let (DMixer::Attn { idx: Some(ix), .. }, Some(saved)) = (&l.mixer, saved) {
                    g.q4_copy(&ix.ring, saved, c.kpool * 128, c.kpool * 128, 0);
                }
            }
        }
        let gref: &Gpu = &self.gpu;
        let nb = wb.cap;
        let vw = |h: &Handle, i: usize, st: usize| h.clone().offset_start((i * st * 4) as u64);
        // made ahead by the pipe while the card did the batch before, or made here
        let input = match ahead.filter(|i| i.pos0 == pos0 && i.n == n) {
            Some(i) => i,
            None => HostIn::new(m, &self.table, toks, pos0, tokens, self.has_ple(), self.l0 == 0),
        };
        if let Some(e) = input.ple {
            g.write_f32_owned(&wb.ple_emb.clone().offset_end(((nb - n) * 4096 * 4) as u64), e);
        }
        // a later stage gets its streams from set_res_b
        if let Some(emb) = input.emb {
            g.write_f32_owned(&wb.emb.clone().offset_end(((nb - n) * ne * 4) as u64), emb);
            g.q4_hc_init_rows(&wb.emb, &wb.res, ne, hc, n);
        }
        let ts = c.rope_base.powf(-2.0 / c.n_rot as f32);
        let pipe_depth = self.batch_pipe;
        // a short pass on CUDA runs through without a read between the layers, as the one-token path does
        let no_waits = short_runs_through(self.gpu.is_cuda(), n, waits_asked());
        let mut pend: std::collections::VecDeque<lb_q4_gpu::PendingRead<'_>> = std::collections::VecDeque::new();
        let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
        let ch = c.conv_channels();
        let mut tlap = std::time::Instant::now();
        let bp = &self.bprof;
        bp[8].set(bp[8].get() + (tlap - t_in).as_secs_f64());
        // `LB_Q4_BPROF=1`: wait for the card after every section; `=host`: only the time the host needs to queue it
        let bsync = std::env::var("LB_Q4_BPROF").is_ok_and(|v| v != "host");
        let early = self.prof.flush;
        let mut lap = |k: usize| {
            if bsync {
                let _ = gref.sync();
            } else if early {
                gref.flush_queue();
            }
            let now = std::time::Instant::now();
            bp[k].set(bp[k].get() + (now - tlap).as_secs_f64());
            tlap = now;
        };
        let (ff, kk) = (c.ff_exp, c.n_used);
        let inj = |i: usize| wb.lo.clone().offset_start(((i * wb.s_lo + c.hc_lr) * 4) as u64);
        // whole-batch recurrent and attention kernels (32-wide subgroups only), and experts grouped over the batch from `GROUP_FROM` tokens
        let rows_kernels = n > 1 && batch_kernels(&self.gpu);
        // `LB_Q4_QSA_ROWS=0`: attention past the selection budget token by token, as before; a selection trace needs that path
        let qsa_rows = g.qsa_rows_ok() && qsa_pick_on_card() && sel_trace_margin().is_none() && std::env::var("LB_Q4_QSA_ROWS").map(|v| v != "0").unwrap_or(true);
        // a position a token: only the paths that go token by token read them
        let by_token = !rows_kernels || self.layers.iter().any(|l| matches!(&l.mixer, DMixer::Attn { ks, idx, .. } if ks.is_some() || (idx.is_some() && !qsa_rows)));
        if by_token {
            for i in 0..n {
                g.qw_write_u32(&wb.pos[i], &[(pos0 + i) as u32]);
            }
        }
        let (rows_ok, has_lane, n_res) = (batch_rows(), self.lane.is_some(), self.res.len());
        let grouped_from = |li: usize| rows_ok && (n >= group_from() || (has_lane && li >= n_res));
        let (pp1, pp2) = (g.upload_u32(vec![pos0 as u32]), g.upload_u32(vec![pos0 as u32, n as u32]));
        for il in self.l0..self.l1 {
            let li = il - self.l0;
            let (dl, hl) = (&self.layers[li], &m.layers[il]);
            if let Some(p) = &dl.ple {
                let pc = c.ple.as_ref().unwrap();
                mm(g, tab, &p.key, n, &wb.ple_emb, nb * 4096, 0, 4096, &wb.pkey, nb * hcd, 0, hcd);
                mm(g, tab, &p.value, n, &wb.ple_emb, nb * 4096, 0, 4096, &wb.pval, nb * ne, 0, ne);
                if check {
                    let k = self.keep.as_ref().unwrap().ple.as_ref().unwrap();
                    g.q4_copy(&k.0, &k.1, k.2, k.2, 0);
                }
                g.q4_ple_rows(&wb.pkey, &wb.pval, &wb.res, (&p.nk, &p.nq, &p.nc), &wb.pgated, &wb.pnorm, &p.cw, &p.hist, (ne, hc), pos0, n, pc.conv_kernel, pc.ngram, c.eps);
            }
            lap(0);
            let ready = self.hc_block_b(&dl.hc_attn, &wb.res, 0, n);
            lap(1);
            match &dl.mixer {
                DMixer::Attn { q, k, v, o, qn, kn, kc, vc, ks, vs, idx } => {
                    mmc(g, tab, ready.then_some(&wb.cur_h), q, n, &wb.cur, nb * ne, 0, ne, &wb.qf, nb * wb.s_qf, 0, wb.s_qf);
                    mmc(g, tab, ready.then_some(&wb.cur_h), k, n, &wb.cur, nb * ne, 0, ne, &wb.kraw, nb * wb.s_kv, 0, wb.s_kv);
                    mmc(g, tab, ready.then_some(&wb.cur_h), v, n, &wb.cur, nb * ne, 0, ne, &wb.vraw, nb * wb.s_kv, 0, wb.s_kv);
                    if rows_kernels && idx.is_none() && ks.is_none() {
                        assert!(wb.s_qf == nh * hd * 2 && wb.s_kv == nkv * hd, "attention strides");
                        let a = g.qp_attention(&wb.qf, &wb.kraw, &wb.vraw, qn, kn, kc, vc, &pp1, n, (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts);
                        mm(g, tab, o, n, &a, n * nh * hd, 0, nh * hd, &wb.aout, nb * ne, 0, ne);
                    } else if let (true, true, Some(ix), None) = (rows_kernels, qsa_rows, idx, ks) {
                        // a context past the selection budget: the indexer, the block pick and the gather attention for the whole batch
                        assert!(wb.s_qf == nh * hd * 2 && wb.s_kv == nkv * hd, "attention strides");
                        let ge = QsaGeom { kp: c.kpool, n_top: c.idx_top_k / c.kpool, blocks: (self.cap / c.kpool).max(1), nq: c.idx_heads, half: c.n_rot / 2, eps: c.eps, theta_scale: ts };
                        let ik = g.scratch(n * 128 * 4);
                        mmc(g, tab, ready.then_some(&wb.cur_h), &ix.kk, n, &wb.cur, nb * ne, 0, ne, &ik, n * 128, 0, 128);
                        g.qsa_keys_rows(&ik, &ix.kn, &ix.ring, &ix.pool, &pp2, pos0, n, ge);
                        let (qo, gate) = g.qp_attn_prep_rows(&wb.qf, &wb.kraw, &wb.vraw, qn, kn, kc, vc, &pp1, n, (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts);
                        let iq = ((pos0 + n) / c.kpool > ge.n_top).then(|| {
                            let iq = g.scratch(n * c.idx_heads * 128 * 4);
                            mmc(g, tab, ready.then_some(&wb.cur_h), &ix.kq, n, &wb.cur, nb * ne, 0, ne, &iq, n * c.idx_heads * 128, 0, c.idx_heads * 128);
                            iq
                        });
                        let sel = g.qsa_select_rows(iq.as_ref(), &ix.qn, &ix.pool, &pp2, pos0, n, ge);
                        let a = g.qsa_attention_rows(&qo, &gate, kc, vc, &sel, &pp2, pos0 + n, n, (nh, nkv, hd, self.cap), ge);
                        mm(g, tab, o, n, &a, n * nh * hd, 0, nh * hd, &wb.aout, nb * ne, 0, ne);
                    } else {
                    for i in 0..n {
                        let a = if let Some(ix) = idx {
                            if let Some(v) = self.picks(pos0 + i) {
                                g.qw_write_u32(&wb.cnt[i], &v);
                            }
                            self.attn_qsa(ix, &vw(&wb.cur, i, ne), (&vw(&wb.qf, i, wb.s_qf), &vw(&wb.kraw, i, wb.s_kv), &vw(&wb.vraw, i, wb.s_kv)), (qn, kn, kc, vc), (ks.as_ref(), vs.as_ref()), &wb.pos[i], &wb.cnt[i], pos0 + i)?
                        } else if let (Some(ks), Some(vs)) = (ks, vs) { g.qw_attention_q8(&vw(&wb.qf, i, wb.s_qf), &vw(&wb.kraw, i, wb.s_kv), &vw(&wb.vraw, i, wb.s_kv), qn, kn, (kc, ks, vc, vs), &wb.pos[i], (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts) } else { g.qw_attention(&vw(&wb.qf, i, wb.s_qf), &vw(&wb.kraw, i, wb.s_kv), &vw(&wb.vraw, i, wb.s_kv), qn, kn, kc, vc, &wb.pos[i], (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts) };
                        g.q4_copy(&a, &wb.att, nh * hd, nb * wb.s_att, i * wb.s_att);
                    }
                    mm(g, tab, o, n, &wb.att, nb * wb.s_att, 0, wb.s_att, &wb.aout, nb * ne, 0, ne);
                    }
                }
                DMixer::Lin { qz, qkv: _, z: _, ba, conv, a, dt, norm, out, st2, s } if rows_kernels => {
                    // [qkv | z] is one tensor: its two row ranges go to two dense arrays, `z` behind the batch's `qkv`
                    assert!(wb.s_ba == 2 * c.n_v_heads && c.d_conv == 4, "delta-net strides");
                    let (zo, ql) = (nb * ch, nb * wb.s_qkv);
                    mmc(g, tab, ready.then_some(&wb.cur_h), &view(qz, 0, ch), n, &wb.cur, nb * ne, 0, ne, &wb.qkv, ql, 0, ch);
                    mmc(g, tab, ready.then_some(&wb.cur_h), &view(qz, ch, c.d_inner), n, &wb.cur, nb * ne, 0, ne, &wb.qkv, ql, zo, c.d_inner);
                    mmc(g, tab, ready.then_some(&wb.cur_h), ba, n, &wb.cur, nb * ne, 0, ne, &wb.ba, nb * wb.s_ba, 0, wb.s_ba);
                    let z = wb.qkv.clone().offset_start((zo * 4) as u64);
                    let kept = if check { self.keep.as_ref().unwrap().lin[li].as_ref() } else { None };
                    if let Some((c0, q0, _)) = kept {
                        g.q4_copy(st2, c0, 6 * ch, 6 * ch, 0);
                        g.q4_copy(&wb.qkv, q0, n * ch, self.keep.as_ref().unwrap().n * ch, 0);
                    }
                    let o = g.qp_delta_net_gate(&wb.qkv, &z, &wb.ba, conv, dt, a, norm, st2, s, &pp2, n, (ch, c.n_k_heads, c.n_v_heads, c.head_k), c.eps, true, kept.map(|k| &k.2));
                    mm(g, tab, out, n, &o, n * c.d_inner, 0, c.d_inner, &wb.aout, nb * ne, 0, ne);
                }
                DMixer::Lin { qz, qkv: _, z: _, ba, conv, a, dt, norm, out, st2, s } => {
                    mmc(g, tab, ready.then_some(&wb.cur_h), qz, n, &wb.cur, nb * ne, 0, ne, &wb.qkv, nb * wb.s_qkv, 0, wb.s_qkv);
                    mmc(g, tab, ready.then_some(&wb.cur_h), ba, n, &wb.cur, nb * ne, 0, ne, &wb.ba, nb * wb.s_ba, 0, wb.s_ba);
                    for i in 0..n {
                        let qkv_i = vw(&wb.qkv, i, wb.s_qkv);
                        let z_i = wb.qkv.clone().offset_start(((i * wb.s_qkv + ch) * 4) as u64);
                        let ba_i = vw(&wb.ba, i, wb.s_ba);
                        if self.simple_dn {
                            g.q4_delta_net_simple(&qkv_i, &z_i, &ba_i, conv, dt, a, norm, st2, s, &wb.conv, &vw(&wb.dn_out, i, wb.s_dn), ch, c.n_k_heads, c.n_v_heads, c.eps);
                        } else {
                            let (o, _) = g.qw_delta_net_gate(&qkv_i, &z_i, &ba_i, conv, dt, a, norm, st2, s, &wb.pos[i], (ch, c.d_conv, c.n_k_heads, c.n_v_heads, c.head_k, c.head_k), c.eps, true);
                            g.q4_copy(&o, &wb.dn_out, c.d_inner, nb * wb.s_dn, i * wb.s_dn);
                        }
                    }
                    mm(g, tab, out, n, &wb.dn_out, nb * wb.s_dn, 0, wb.s_dn, &wb.aout, nb * ne, 0, ne);
                }
            }
            lap(if matches!(dl.mixer, DMixer::Attn { .. }) { 7 } else { 2 });
            g.q4_b_hc_combine(&wb.res, &wb.aout, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
            let ready = self.hc_block_b(&dl.hc_ffn, &wb.res, 0, n);
            lap(1);
            mmc(g, tab, ready.then_some(&wb.cur_h), &dl.rt, n, &wb.cur, nb * ne, 0, ne, &wb.logits_r, nb * wb.s_rt, 0, wb.s_rt);
            mmc(g, tab, ready.then_some(&wb.cur_h), &dl.shgu, n, &wb.cur, nb * ne, 0, ne, &wb.sh_g, nb * wb.s_shg, 0, wb.s_shg);
            g.qw_route_into(&wb.logits_r, nb * wb.s_rt, &wb.routes, nb * 64, &wb.weights, nb * 64, n, wb.s_rt, 64, 64, c.n_expert, kk);
            g.q4_b_silu_gu(&wb.sh_g, nb * wb.s_shg, &wb.sh_h, nb * wb.s_shh, c.ff_shexp, 1, wb.s_shg, wb.s_shh, n);
            mm(g, tab, &dl.sh_down, n, &wb.sh_h, nb * wb.s_shh, 0, wb.s_shh, &wb.sh_o, nb * ne, 0, ne);
            lap(3);
            // gate and up of every (token, expert) pair and their product: in one launch with outputs [token][k][gate | up], or two into buffers of their own
            let pairs_gu = |gu: &[(IqMat, usize)], stride: usize, ids: &Handle, ids_len: usize| {
                if let [(one, _)] = gu {
                    qmv_pairs(g, tab, one, &wb.cur, nb * ne, 0, &wb.eg, nb * wb.s_eg, 0, n * kk, stride, ne, kk, ids, ids_len, kk, 64);
                    g.q4_b_silu_gu(&wb.eg, nb * wb.s_eg, &wb.eh, nb * wb.s_eh, ff, kk, wb.s_eg, wb.s_eh, n);
                } else {
                    for ((m, _), out) in gu.iter().zip([&wb.eg, &wb.eu]) {
                        qmv_pairs(g, tab, m, &wb.cur, nb * ne, 0, out, n * kk * ff, 0, n * kk, stride, ne, kk, ids, ids_len, kk, 64);
                    }
                    g.q4_silu_mul(&wb.eg, &wb.eu, &wb.eh, n * kk * ff);
                }
            };
            if grouped_from(li) {
                // each expert once for every (token, rank) slot that picked it: the picks come to the host, which sorts them
                while let Some(p) = pend.pop_front() {
                    let _ = gref.read_finish(p);
                }
                let per_g = hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert;
                let per_u = hl.up_exps.row_bytes() * hl.up_exps.rows / c.n_expert;
                assert!(wb.s_eg == 2 * kk * ff && wb.s_eh == kk * ff && wb.s_ey == kk * ne, "expert buffer strides");
                let tw = std::time::Instant::now();
                let banked = self.lane.is_some() && li >= self.res.len();
                let mut act: Vec<f32> = Vec::new();
                let rt: Vec<u32> = if banked {
                    // the costs move here, before anything is decided on them: whether the input comes back and who computes must agree
                    if li == self.res.len() {
                        self.lane.as_mut().expect("measured costs").begin(n);
                    }
                    // only this batch's rows: a read fetches all a handle covers, and these buffers hold the longest batch
                    let mut want = vec![(wb.routes.clone().offset_end(((nb - n) * 64 * 4) as u64), n * 64 * 4)];
                    // the experts' input comes back in the same wait, for those the CPU will compute, if it may get any
                    if self.rows_at.is_some() || self.lane.as_ref().is_some_and(|l| l.costs.iter().any(|c| c.copy_from() > 1)) {
                        want.push((wb.cur.clone().offset_end(((nb - n) * ne * 4) as u64), n * ne * 4));
                    }
                    let v = g.read_finish(g.read_begin(want)).map_err(|e| anyhow::anyhow!(e))?;
                    act = v.get(1).map_or(&[][..], |b| &b[..]).chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                    v[0].chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
                } else {
                    g.read_u32(&wb.routes, n * 64).map_err(|e| anyhow::anyhow!(e))?
                };
                g.recycle(); // everything queued before the read is done: the layer's scratch can be used again
                self.wait_s.set(self.wait_s.get() + tw.elapsed().as_secs_f64());
                self.job_mark(true);
                let ids: Vec<u32> = (0..n * kk).map(|s| rt[(s / kk) * 64 + 2 * (s % kk)]).collect();
                // every layer, resident or not, into the scrape (the profile counts above stay the slot-path layers' only)
                self.scrape_routes(il, pos0, &ids.iter().map(|&e| e as usize).collect::<Vec<_>>(), kk);
                // with a bank the slots are numbered another way below, and only when the batch is long enough for the grouped kernel
                let grp = if banked { None } else { Some(if li < self.res.len() { Groups::classed(g, &ids, c.n_expert) } else { Groups::new(g, &ids, c.n_expert) }) };
                lap(6);
                let mke = |h: &Handle, words: usize, ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: h.clone(), w_words: words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
                let (leg, leh, ley) = (nb * wb.s_eg, nb * wb.s_eh, nb * wb.s_ey);
                if li < self.res.len() {
                    let r = &self.res[li];
                    let grp = grp.expect("grouped");
                    for (gu, row) in gate_up(hl, &r.h, r.words, (ff, ne), r.off[0], r.off[1]) {
                        iq_gemm_classes(g, tab, &gu, &grp, r.stride, kk, ready.then_some(&wb.cur_h), &wb.cur, nb * ne, 0, ne, &wb.eg, leg, row, 2 * ff);
                    }
                    g.q4_b_silu_gu(&wb.eg, leg, &wb.eh, leh, ff, kk, wb.s_eg, wb.s_eh, n);
                    iq_gemm_classes(g, tab, &mke(&r.h, r.words, hl.down_exps.ty, ne, ff, r.off[2]), &grp, r.stride, 1, None, &wb.eh, leh, 0, ff, &wb.ey, ley, 0, ne);
                } else {
                    // experts in the slot ring: a buffer each, so a launch an expert
                    let uniq: Vec<usize> = match &grp {
                        Some(g) => g.experts.iter().map(|e| e.0 as usize).collect(),
                        None => { let mut v: Vec<usize> = ids.iter().map(|&e| e as usize).collect(); v.sort_unstable(); v.dedup(); v }
                    };
                    let mut pin = if banked { self.pins[il].take() } else { None };
                    if let Some(p) = &mut pin {
                        // what is still on its way here was sent a pass ago
                        while p.coming.iter().any(|c| !c.2.done()) {
                            std::hint::spin_loop();
                        }
                        p.settle(il, self.disk.as_mut());
                    }
                    let bank = pin.as_mut().and_then(|p| { let PinLayer { h, words, stride, bank, place, coming, .. } = p; bank.as_mut().map(|b| (h.clone(), *words, *stride, b, place.as_ref(), coming)) });
                    if bank.is_none() && uniq.len() > self.slots.handles.len() {
                        bail!("a batch of {n} tokens picks {} experts of layer {il}, the slot ring holds {}: lower LB_Q4_BATCH or raise LB_Q4_SLOTS", uniq.len(), self.slots.handles.len());
                    }
                    for &e in ids.iter() {
                        self.count_route(il, e as usize);
                    }
                    fn eb<'q>(q: &QuantMat<'q>, e: usize, n_expert: usize) -> &'q [u8] {
                        let per = q.row_bytes() * q.rows / n_expert;
                        &q.bytes[e * per..(e + 1) * per]
                    }
                    if let Some((ph, pwords, pstride, (bk, ci), place, coming)) = bank {
                        let lane = self.lane.as_mut().expect("measured costs");
                        bk.fade(lane.fades);
                        let mut uses = vec![0usize; c.n_expert];
                        for &e in &ids {
                            uses[e as usize] += 1;
                            bk.heat[e as usize] += 1.0;
                        }
                        let up_at = per_part_b(&hl.gate_exps, c.n_expert);
                        let odb = up_at + per_part_b(&hl.up_exps, c.n_expert);
                        let (mut here, gone): (Vec<u32>, Vec<u32>) = uniq.iter().map(|&e| e as u32).partition(|&e| bk.idx[e as usize] != u32::MAX);
                        self.slots.hits += here.len() as u64;
                        self.slots.pinned_hits += here.len() as u64;
                        if let Some(d) = &mut self.disk {
                            if li == self.res.len() {
                                d.ram.tokens += n as u64;
                            }
                            let mut gone: Vec<usize> = gone.iter().map(|&e| e as usize).collect();
                            gone.sort_by_key(|&e| std::cmp::Reverse(uses[e]));
                            let pins = &self.pins;
                            d.ram.need(il, &gone, 0.0, &|t, e| if t == il { if bk.idx[e] == u32::MAX { bk.heat[e] } else { -1.0 } } else { heat_of(&pins[t], e) });
                        }
                        if let (Some(w), Some(_), Some(rows_at), Some(stage_at), Some((stage, ring))) = (&self.writer, place, &self.rows_at, &self.stage_at, &self.stage) {
                            // three at once: the card computes the experts it has, the CPU the uses of others, and the writer brings the rest in
                            let run = |h: &Handle, words: usize, places: usize, at: &dyn Fn(usize) -> u32| {
                                let at: Vec<u32> = ids.iter().map(|&e| at(e as usize)).collect();
                                let (gu, dn) = (gate_up(hl, h, words, (ff, ne), 0, up_at), mke(h, words, hl.down_exps.ty, ne, ff, odb));
                                if at.iter().all(|&p| p == NO_EXPERT) {
                                } else if n < group_from() {
                                    let mut pos = vec![NO_EXPERT; n * 64];
                                    for (s, &p) in at.iter().enumerate() {
                                        pos[(s / kk) * 64 + 2 * (s % kk)] = p;
                                    }
                                    let pos = g.upload_u32(pos);
                                    pairs_gu(&gu, pstride, &pos, n * 64);
                                    qmv_pairs(g, tab, &dn, &wb.eh, leh, 0, &wb.ey, ley, 0, n * kk, pstride, ff, 1, &pos, n * 64, kk, 64);
                                } else {
                                    let grp = Groups::new(g, &at.iter().map(|&p| p.min(places as u32)).collect::<Vec<_>>(), places + 1);
                                    let tiles: usize = grp.experts.iter().filter(|x| (x.0 as usize) < places).map(|x| x.2).sum();
                                    for (gu, row) in &gu {
                                        iq_gemm_grouped(g, tab, gu, &grp, (0, tiles), pstride, kk, &wb.cur, nb * ne, 0, ne, &wb.eg, leg, *row, 2 * ff);
                                    }
                                    g.q4_b_silu_gu(&wb.eg, leg, &wb.eh, leh, ff, kk, wb.s_eg, wb.s_eh, n);
                                    iq_gemm_grouped(g, tab, &dn, &grp, (0, tiles), pstride, 1, &wb.eh, leh, 0, ff, &wb.ey, ley, 0, ne);
                                }
                            };
                            let n_bank = bk.owner.len();
                            run(&ph, pwords, n_bank, &|e| bk.idx[e]);
                            g.submit_now();
                            // brought in while the CPU computes, most uses first, until that takes as long as what is left for the CPU: to a place of the
                            // layer's own when that holds an expert used less, else to one of the stage for this batch
                            let mut gone: Vec<usize> = gone.iter().map(|&e| e as usize).collect();
                            gone.sort_by_key(|&e| std::cmp::Reverse(uses[e]));
                            let (write_ms, use_ms) = (w.ms(pstride), lane.use_ms(*ci));
                            // the other machine's share leaves first: what would wait for the disk, then what is used least
                            let link = lane.far.as_ref().map(|f| f.link.clone());
                            let mut far_part: Vec<usize> = Vec::new();
                            let mut asked = None;
                            if let (Some(turn), Some(far_ms)) = (link.as_ref().filter(|_| !act.is_empty()).and_then(|l| l.turn()), lane.far_batch_ms()) {
                                let disk = self.disk.as_ref();
                                let absent = |e: usize| disk.is_some_and(|d| d.ram.ready(il, e).is_none());
                                let mut order: Vec<(bool, usize)> = gone.iter().rev().filter(|&&e| turn.holds(il, e)).map(|&e| (absent(e), e)).collect();
                                order.sort_by_key(|x| !x.0);
                                let sums: Vec<usize> = std::iter::once(0).chain(order.iter().scan(0, |s, x| { *s += uses[x.1]; Some(*s) })).collect();
                                let most = (0..sums.len()).rev().find(|&f| sums[f] <= FAR_USES).unwrap_or(0);
                                let all: usize = gone.iter().map(|&e| uses[e]).sum();
                                let n_absent = order.iter().filter(|x| x.0).count();
                                let f = lb_expert_host::route::share(most, |f| far_ms(sums[f]), |f| {
                                    // the writer and the CPU work towards each other
                                    let (mut spent, mut left) = (0.0, use_ms * (all - sums[f]) as f64);
                                    for &e in gone.iter().filter(|&&e| !order[..f].iter().any(|x| x.1 == e)) {
                                        if spent + write_ms >= left { break }
                                        spent += write_ms;
                                        left -= use_ms * uses[e] as f64;
                                    }
                                    left.max(spent) + n_absent.saturating_sub(f) as f64 * lane.disk_ms
                                });
                                if f > 0 {
                                    far_part = order[..f].iter().map(|x| x.1).collect();
                                    asked = ask_batch(turn.within(std::time::Duration::from_secs_f64(far_ms(sums[f]) * 4e-3)), il, &far_part, &ids, kk, &act, ne);
                                    if asked.is_none() { far_part.clear() }
                                    gone.retain(|e| !far_part.contains(e));
                                }
                            }
                            let (mut spent, mut left) = (0.0, use_ms * gone.iter().map(|&e| uses[e]).sum::<usize>() as f64);
                            let mut staged: Vec<(usize, Put)> = Vec::new();
                            let mut k = 0;
                            while k < gone.len() && spent + write_ms < left {
                                let e = gone[k];
                                match bk.victim(&uniq) {
                                    Some((s, cold)) if bk.heat[e] > cold => swap_in(m, g, Some(w), (&ph, pstride, place, coming), bk, self.disk.as_mut(), il, e, s),
                                    _ if staged.len() < *ring => {
                                        let from = expert_bytes(m, self.disk.as_ref(), il, e);
                                        // SAFETY: the launches that read the stage were those of the layers before, and they have ended; `from` stays as in `swap_in`
                                        let put = unsafe { w.put(stage_at, staged.len() * pstride, from) };
                                        if let Some(d) = &mut self.disk {
                                            d.ram.hold(il, e);
                                        }
                                        staged.push((e, put));
                                    }
                                    _ => break,
                                }
                                spent += write_ms;
                                left -= use_ms * uses[e] as f64;
                                k += 1;
                            }
                            lane.n_copy += k as u64;
                            self.slots.misses += k as u64;
                            self.slots.bytes_in += (k * pstride) as u64;
                            let todo: Vec<usize> = gone.split_off(k);
                            let mut hot = todo.clone();
                            hot.extend(&far_part);
                            let xs: Vec<&[f32]> = act.chunks_exact(ne).collect();
                            let mat = |q: &QuantMat<'a>| (q.ty, q.rows / c.n_expert, q.cols);
                            let kinds = [mat(&hl.gate_exps), mat(&hl.up_exps), mat(&hl.down_exps)];
                            let on_cpu = |lane: &mut Lane, mut todo: Vec<usize>| {
                                while !todo.is_empty() {
                                    // what is in RAM first; the rest is on its way from the disk meanwhile
                                    let (now, _, ms) = crate::stage::Stage::next(self.disk.as_ref(), il, &mut todo, |e| e);
                                    if self.disk.is_some() {
                                        lane.waited(now.len(), ms);
                                    }
                                    let rows: Vec<usize> = (0..n * kk).filter(|&s| now.contains(&(ids[s] as usize))).collect();
                                    let jobs: Vec<_> = rows.iter().map(|&s| {
                                        let b = expert_bytes(m, self.disk.as_ref(), il, ids[s] as usize);
                                        let [x, y, z] = [0, 1, 2].map(|i| { let (ty, rows, cols) = kinds[i]; QuantMat { ty, rows, cols, bytes: b[i] } });
                                        ((x, y, z), s / kk)
                                    }).collect();
                                    lane.compute_jobs(&jobs, &xs);
                                    for (j, &s) in rows.iter().enumerate() {
                                        // SAFETY: the launches queued above leave the rows of experts the card does not have alone, those of the layers before
                                        // have ended, and what reads the rows is submitted after this
                                        unsafe { rows_at.write(s * ne, &lane.out[j][..ne]) };
                                    }
                                }
                            };
                            on_cpu(lane, todo);
                            if let Some((sent, picks)) = asked {
                                let (y, took) = sent.collect();
                                lane.far_batch_took(picks.len(), took, y.is_some());
                                match y {
                                    // SAFETY: as above
                                    Some(y) => picks.iter().zip(y.chunks_exact(ne)).for_each(|(&s, y)| unsafe { rows_at.write(s * ne, y) }),
                                    None => on_cpu(lane, far_part.clone()),
                                }
                            }
                            if k > 0 {
                                while coming.iter().any(|c| !c.2.done()) || staged.iter().any(|s| !s.1.done()) {
                                    std::hint::spin_loop();
                                }
                                settle(bk, coming, il, self.disk.as_mut());
                                run(&ph, pwords, n_bank, &|e| if gone.contains(&e) { bk.idx[e] } else { NO_EXPERT });
                                run(stage, ring * self.slots.slot_bytes / 4, *ring, &|e| staged.iter().position(|s| s.0 == e).map_or(NO_EXPERT, |p| p as u32));
                                if let Some(d) = &mut self.disk {
                                    staged.iter().for_each(|s| d.ram.release(il, s.0));
                                }
                            }
                            // for the coming tokens, as after a single token
                            let margin = lane.margin(*ci);
                            hot.sort_by(|&a, &b| bk.heat[b].total_cmp(&bk.heat[a]));
                            for e in hot {
                                if lane.swapped_now >= lane.swaps * n { break }
                                let Some((s, cold)) = bk.victim(&uniq) else { break };
                                if bk.heat[e] < cold + margin { break }
                                if far_part.contains(&e) && self.disk.as_ref().is_some_and(|d| d.ram.ready(il, e).is_none()) { continue }
                                swap_in(m, g, Some(w), (&ph, pstride, place, coming), bk, self.disk.as_mut(), il, e, s);
                                self.slots.bytes_in += pstride as u64;
                                lane.swapped_now += 1;
                                lane.n_swap += 1;
                            }
                            self.pins[il] = pin;
                            g.q4_b_moe_combine(&wb.ey, ley, &wb.weights, nb * 64, &wb.sh_o, nb * ne, &wb.logits_r, nb * wb.s_rt, &wb.fo, ne, kk, n, 64, wb.s_ey, ne, wb.s_rt, c.n_expert);
                            g.q4_b_hc_combine(&wb.res, &wb.fo, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
                            lap(5);
                            continue;
                        }
                        // few uses: the CPU computes them; many: the expert is copied, for good when it is used more than one that is here
                        let from = if act.is_empty() { 1 } else { lane.costs[*ci].copy_from() };
                        let (mut gone, by_cpu): (Vec<_>, Vec<_>) = gone.into_iter().partition(|&e| uses[e as usize] >= from);
                        if self.disk.is_some() {
                            gone.sort_by_key(|&e| std::cmp::Reverse(uses[e as usize])); // the order they are read in
                        }
                        let mut away: Vec<u32> = Vec::new();
                        for x in gone {
                            let e = x as usize;
                            match bk.victim(&uniq) {
                                Some((s, cold)) if bk.heat[e] > cold => {
                                    write_slot(g, &ph.clone().offset_start((s * pstride) as u64), expert_bytes(m, self.disk.as_ref(), il, e), pstride);
                                    bk.put(e, s);
                                    self.slots.misses += 1;
                                    self.slots.bytes_in += pstride as u64;
                                    here.push(x);
                                }
                                _ => away.push(x),
                            }
                            lane.n_copy += 1;
                        }
                        let on_cpu = |e: u32| by_cpu.contains(&e);
                        let cpu: Vec<usize> = (0..n * kk).filter(|&s| on_cpu(ids[s])).collect();
                        // a few tokens: the kernel for (token, expert) pairs, as for the whole layers; it needs every expert in this one buffer (a pair
                        // the CPU computes reads slot 0, its row is replaced below)
                        let pairs = n < group_from() && away.is_empty();
                        if pairs && !here.is_empty() {
                            let mut pos = vec![0u32; n * 64];
                            for (s, &e) in ids.iter().enumerate() {
                                pos[(s / kk) * 64 + 2 * (s % kk)] = if bk.idx[e as usize] == u32::MAX { 0 } else { bk.idx[e as usize] };
                            }
                            let pos = g.upload_u32(pos);
                            pairs_gu(&gate_up(hl, &ph, pwords, (ff, ne), 0, up_at), pstride, &pos, n * 64);
                            qmv_pairs(g, tab, &mke(&ph, pwords, hl.down_exps.ty, ne, ff, odb), &wb.eh, leh, 0, &wb.ey, ley, 0, n * kk, pstride, ff, 1, &pos, n * 64, kk, 64);
                        }
                        let (stage, ring) = self.stage.clone().expect("a bank comes with a stage");
                        let sw = ring * self.slots.slot_bytes / 4;
                        let rounds = away.len().div_ceil(ring).max(1);
                        if !pairs {
                        // the groups numbered by slot: those on the card are one launch; then the ring's, last the CPU's
                        let n_bank = bk.owner.len();
                        let place: Vec<u32> = ids.iter().map(|&e| match bk.idx[e as usize] {
                            u32::MAX if on_cpu(e) => (n_bank + away.len()) as u32,
                            u32::MAX => (n_bank + away.iter().position(|&x| x == e).expect("on the card, in the ring or on the CPU")) as u32,
                            s => s,
                        }).collect();
                        let grp = Groups::new(g, &place, n_bank + away.len() + 1);
                        let here_tiles: usize = grp.experts.iter().filter(|x| (x.0 as usize) < n_bank).map(|x| x.2).sum();
                        for r in 0..rounds {
                            let part = &away[(r * ring).min(away.len())..((r + 1) * ring).min(away.len())];
                            // this round's experts one after another in the stage, their picks grouped by that place (all others: `ring`)
                            let away_grp = (!part.is_empty()).then(|| {
                                let mut at = vec![ring as u32; c.n_expert];
                                for (j, &x) in part.iter().enumerate() {
                                    let e = x as usize;
                                    at[e] = j as u32;
                                    write_slot(g, &stage.clone().offset_start((j * pstride) as u64), expert_bytes(m, self.disk.as_ref(), il, e), pstride);
                                    self.slots.misses += 1;
                                    self.slots.bytes_in += pstride as u64;
                                }
                                let grp = Groups::new(g, &ids.iter().map(|&e| at[e as usize]).collect::<Vec<_>>(), ring + 1);
                                let tiles: usize = grp.experts.iter().filter(|x| (x.0 as usize) < ring).map(|x| x.2).sum();
                                (grp, tiles)
                            });
                            let bank_now = r == 0 && here_tiles > 0;
                            if bank_now {
                                for (gu, row) in gate_up(hl, &ph, pwords, (ff, ne), 0, up_at) {
                                    iq_gemm_grouped(g, tab, &gu, &grp, (0, here_tiles), pstride, kk, &wb.cur, nb * ne, 0, ne, &wb.eg, leg, row, 2 * ff);
                                }
                            }
                            if let Some((ag, tiles)) = &away_grp {
                                for (gu, row) in gate_up(hl, &stage, sw, (ff, ne), 0, up_at) {
                                    iq_gemm_grouped(g, tab, &gu, ag, (0, *tiles), pstride, kk, &wb.cur, nb * ne, 0, ne, &wb.eg, leg, row, 2 * ff);
                                }
                            }
                            if bank_now || !part.is_empty() {
                                g.q4_b_silu_gu(&wb.eg, leg, &wb.eh, leh, ff, kk, wb.s_eg, wb.s_eh, n);
                            }
                            if bank_now {
                                iq_gemm_grouped(g, tab, &mke(&ph, pwords, hl.down_exps.ty, ne, ff, odb), &grp, (0, here_tiles), pstride, 1, &wb.eh, leh, 0, ff, &wb.ey, ley, 0, ne);
                            }
                            if let Some((ag, tiles)) = &away_grp {
                                iq_gemm_grouped(g, tab, &mke(&stage, sw, hl.down_exps.ty, ne, ff, odb), ag, (0, *tiles), pstride, 1, &wb.eh, leh, 0, ff, &wb.ey, ley, 0, ne);
                            }
                        }
                        }
                        let mut far_part: Vec<usize> = Vec::new();
                        if !cpu.is_empty() {
                            // the other machine's share leaves first: what would wait for the disk, then what is used least
                            let link = lane.far.as_ref().map(|f| f.link.clone());
                            let mut asked = None;
                            if let (Some(turn), Some(far_ms)) = (link.as_ref().and_then(|l| l.turn()), lane.far_batch_ms()) {
                                let disk = self.disk.as_ref();
                                let mut order: Vec<(bool, usize)> = by_cpu.iter().map(|&e| e as usize).filter(|&e| turn.holds(il, e)).map(|e| (disk.is_some_and(|d| d.ram.ready(il, e).is_none()), e)).collect();
                                order.sort_by_key(|x| (!x.0, uses[x.1]));
                                let sums: Vec<usize> = std::iter::once(0).chain(order.iter().scan(0, |s, x| { *s += uses[x.1]; Some(*s) })).collect();
                                let most = (0..sums.len()).rev().find(|&f| sums[f] <= FAR_USES).unwrap_or(0);
                                let (n_absent, use_ms) = (order.iter().filter(|x| x.0).count(), lane.use_ms(*ci));
                                let f = lb_expert_host::route::share(most, |f| far_ms(sums[f]), |f| use_ms * (cpu.len() - sums[f]) as f64 + n_absent.saturating_sub(f) as f64 * lane.disk_ms);
                                if f > 0 {
                                    far_part = order[..f].iter().map(|x| x.1).collect();
                                    asked = ask_batch(turn.within(std::time::Duration::from_secs_f64(far_ms(sums[f]) * 4e-3)), il, &far_part, &ids, kk, &act, ne);
                                    if asked.is_none() { far_part.clear() }
                                }
                            }
                            // the card starts on its part while this machine and the other one do theirs
                            if asked.is_some() {
                                g.submit_now();
                            }
                            let xs: Vec<&[f32]> = act.chunks_exact(ne).collect();
                            let mat = |q: &QuantMat<'a>| (q.ty, q.rows / c.n_expert, q.cols);
                            let kinds = [mat(&hl.gate_exps), mat(&hl.up_exps), mat(&hl.down_exps)];
                            let on_cpu = |lane: &mut Lane, mut todo: Vec<u32>| {
                                while !todo.is_empty() {
                                    // what is in RAM first; the rest is on its way from the disk meanwhile
                                    let (now, _, ms) = crate::stage::Stage::next(self.disk.as_ref(), il, &mut todo, |e| e as usize);
                                    if self.disk.is_some() {
                                        lane.waited(now.len(), ms);
                                    }
                                    let rows: Vec<usize> = cpu.iter().copied().filter(|&s| now.contains(&ids[s])).collect();
                                    let jobs: Vec<_> = rows.iter().map(|&s| {
                                        let b = expert_bytes(m, self.disk.as_ref(), il, ids[s] as usize);
                                        let [x, y, z] = [0, 1, 2].map(|i| { let (ty, rows, cols) = kinds[i]; QuantMat { ty, rows, cols, bytes: b[i] } });
                                        ((x, y, z), s / kk)
                                    }).collect();
                                    lane.compute_jobs(&jobs, &xs);
                                    put_rows(g, &wb.ey, ne, &rows, &|j| &lane.out[j][..ne]);
                                }
                            };
                            on_cpu(lane, by_cpu.iter().copied().filter(|&e| !far_part.contains(&(e as usize))).collect());
                            if let Some((sent, picks)) = asked {
                                let (y, took) = sent.collect();
                                lane.far_batch_took(picks.len(), took, y.is_some());
                                match y {
                                    Some(y) => {
                                        let mut at: Vec<(usize, usize)> = picks.iter().copied().enumerate().map(|(i, s)| (s, i)).collect();
                                        at.sort_unstable();
                                        put_rows(g, &wb.ey, ne, &at.iter().map(|x| x.0).collect::<Vec<_>>(), &|j| &y[at[j].1 * ne..(at[j].1 + 1) * ne]);
                                    }
                                    None => on_cpu(lane, far_part.iter().map(|&e| e as u32).collect()),
                                }
                            }
                        }
                        // for the coming tokens, as after a single token
                        let margin = lane.margin(*ci);
                        let mut hot: Vec<usize> = by_cpu.iter().map(|&x| x as usize).collect();
                        hot.sort_by(|&a, &b| bk.heat[b].total_cmp(&bk.heat[a]));
                        for e in hot {
                            if lane.swapped_now >= lane.swaps * n { break }
                            if coming.iter().any(|c| c.0 == e) { continue }
                            let Some((s, cold)) = bk.victim(&uniq) else { break };
                            if bk.heat[e] < cold + margin { break }
                            if far_part.contains(&e) && self.disk.as_ref().is_some_and(|d| d.ram.ready(il, e).is_none()) { continue }
                            let t = std::time::Instant::now();
                            swap_in(m, g, self.writer.as_ref(), (&ph, pstride, place, coming), bk, self.disk.as_mut(), il, e, s);
                            self.slots.bytes_in += pstride as u64;
                            lane.swapped_now += 1;
                            lane.n_swap += 1;
                            lane.swap_s += t.elapsed().as_secs_f64();
                        }
                        self.pins[il] = pin;
                        g.q4_b_moe_combine(&wb.ey, ley, &wb.weights, nb * 64, &wb.sh_o, nb * ne, &wb.logits_r, nb * wb.s_rt, &wb.fo, ne, kk, n, 64, wb.s_ey, ne, wb.s_rt, c.n_expert);
                        g.q4_b_hc_combine(&wb.res, &wb.fo, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
                        lap(5);
                        continue;
                    }
                    let grp = grp.expect("grouped");
                    let slot = self.slots.ensure_set(&self.gpu, il, &uniq, &|e| [eb(&hl.gate_exps, e, c.n_expert), eb(&hl.up_exps, e, c.n_expert), eb(&hl.down_exps, e, c.n_expert)]);
                    let (w, od) = (self.slots.slot_bytes / 4, per_g.div_ceil(4) * 4 + per_u.div_ceil(4) * 4);
                    for (x, &sl) in grp.experts.iter().zip(&slot) {
                        for (gu, row) in gate_up(hl, &self.slots.handles[sl], w, (ff, ne), 0, per_g.div_ceil(4) * 4) {
                            iq_gemm_grouped(g, tab, &gu, &grp, (x.1, x.2), 0, kk, &wb.cur, nb * ne, 0, ne, &wb.eg, leg, row, 2 * ff);
                        }
                    }
                    g.q4_b_silu_gu(&wb.eg, leg, &wb.eh, leh, ff, kk, wb.s_eg, wb.s_eh, n);
                    for (x, &sl) in grp.experts.iter().zip(&slot) {
                        iq_gemm_grouped(g, tab, &mke(&self.slots.handles[sl], w, hl.down_exps.ty, ne, ff, od), &grp, (x.1, x.2), 0, 1, &wb.eh, leh, 0, ff, &wb.ey, ley, 0, ne);
                    }
                }
                g.q4_b_moe_combine(&wb.ey, ley, &wb.weights, nb * 64, &wb.sh_o, nb * ne, &wb.logits_r, nb * wb.s_rt, &wb.fo, ne, kk, n, 64, wb.s_ey, ne, wb.s_rt, c.n_expert);
                g.q4_b_hc_combine(&wb.res, &wb.fo, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
                lap(if li < self.res.len() { 4 } else { 5 });
                continue;
            }
            if li < self.res.len() && scraper().enabled() {
                // a resident layer keeps its picks on the card; for the scrape they come back here (one wait a resident layer, only
                // with the scrape on; the buffer is shared by every layer, so a read that finishes later could see the next layer's)
                let rt = g.read_u32(&wb.routes, n * 64).map_err(|e| anyhow::anyhow!(e))?;
                let ids: Vec<usize> = (0..n * kk).map(|s| rt[(s / kk) * 64 + 2 * (s % kk)] as usize).collect();
                self.scrape_routes(il, pos0, &ids, kk);
            }
            if li < self.res.len() && scraper().enabled() {
                // resident layers keep the router's ids on the card; with the scrape on, read them (one wait a layer a batch)
                let r = g.read_u32(&wb.routes, nb * 64).map_err(|e| anyhow::anyhow!(e))?;
                let mut ids: Vec<usize> = Vec::with_capacity(n * kk);
                for i in 0..n {
                    for k in 0..kk {
                        ids.push(r[i * 64 + 2 * k] as usize);
                    }
                }
                self.scrape_routes(il, pos0, &ids, kk);
            }
            if li < self.res.len() {
                let r = &self.res[li];
                let mkm = |ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: r.h.clone(), w_words: r.words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
                assert!(wb.s_eg == 2 * kk * ff && wb.s_eh == kk * ff && wb.s_ey == kk * ne, "expert buffer strides");
                pairs_gu(&gate_up(hl, &r.h, r.words, (ff, ne), r.off[0], r.off[1]), r.stride, &wb.routes, nb * 64);
                qmv_pairs(g, tab, &mkm(hl.down_exps.ty, ne, ff, r.off[2]), &wb.eh, nb * wb.s_eh, 0, &wb.ey, nb * wb.s_ey, 0, n * kk, r.stride, ff, 1, &wb.routes, nb * 64, kk, 64);
                g.q4_b_moe_combine(&wb.ey, nb * wb.s_ey, &wb.weights, nb * 64, &wb.sh_o, nb * ne, &wb.logits_r, nb * wb.s_rt, &wb.fo, ne, kk, n, 64, wb.s_ey, ne, wb.s_rt, c.n_expert);
                g.q4_b_hc_combine(&wb.res, &wb.fo, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
                lap(4);
                if no_waits {
                } else if pipe_depth > 0 {
                    if pend.len() >= pipe_depth {
                        let p = pend.pop_front().unwrap();
                        let tw = std::time::Instant::now();
                        let _ = gref.read_finish(p);
                        self.wait_s.set(self.wait_s.get() + tw.elapsed().as_secs_f64());
                        self.job_mark(true);
                    }
                    pend.push_back(gref.read_begin(vec![(wb.logits_r.clone(), 1)]));
                    lap(6);
                } else {
                    let _ = g.sync();
                    self.job_mark(true);
                }
                continue;
            }
            while let Some(p) = pend.pop_front() {
                let _ = gref.read_finish(p);
            }
            let r = g.read_u32(&wb.routes, nb * 64).map_err(|e| anyhow::anyhow!(e))?;
            self.job_mark(true);
            fn eb<'q>(q: &QuantMat<'q>, e: usize, n_expert: usize) -> &'q [u8] {
                let per = q.row_bytes() * q.rows / n_expert;
                &q.bytes[e * per..(e + 1) * per]
            }
            // every expert any token of the batch uses is slot-resident (and protected) before the batch's expert kernels are queued
            let mut all: Vec<usize> = Vec::with_capacity(n * kk);
            for i in 0..n {
                for k in 0..kk {
                    let e = r[i * 64 + 2 * k] as usize;
                    self.count_route(il, e);
                    all.push(e);
                }
            }
            self.scrape_routes(il, pos0, &all, kk);
            let flat = self.slots.ensure_set(&self.gpu, il, &all, &|e| [eb(&hl.gate_exps, e, c.n_expert), eb(&hl.up_exps, e, c.n_expert), eb(&hl.down_exps, e, c.n_expert)]);
            let slot_of: Vec<Vec<usize>> = flat.chunks(kk).map(|c| c.to_vec()).collect();
            self.job_mark(false);
            let mk = |ty: GgmlType, rows: usize, cols: usize, off: usize, s: usize| -> IqMat {
                let rb = ty.row_bytes(cols).unwrap();
                IqMat { w: self.slots.handles[s].clone(), w_words: self.slots.slot_bytes / 4, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: rb, w_off: off }
            };
            let per_g = hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert;
            let per_u = hl.up_exps.row_bytes() * hl.up_exps.rows / c.n_expert;
            let (og, ou, od) = (0usize, per_g.div_ceil(4) * 4, per_g.div_ceil(4) * 4 + per_u.div_ceil(4) * 4);
            for i in 0..n {
                for (k, &s) in slot_of[i].iter().enumerate() {
                    qmv(g, tab, &mk(hl.gate_exps.ty, ff, ne, og, s), &wb.cur, nb * ne, i * ne, &wb.eg, nb * wb.s_eg, i * wb.s_eg + k * ff);
                    qmv(g, tab, &mk(hl.up_exps.ty, ff, ne, ou, s), &wb.cur, nb * ne, i * ne, &wb.eu, nb * wb.s_eh, i * wb.s_eh + k * ff);
                }
                g.q4_silu_mul(&vw(&wb.eg, i, wb.s_eg), &vw(&wb.eu, i, wb.s_eh), &vw(&wb.eh, i, wb.s_eh), kk * ff);
                for (k, &s) in slot_of[i].iter().enumerate() {
                    qmv(g, tab, &mk(hl.down_exps.ty, ne, ff, od, s), &wb.eh, nb * wb.s_eh, i * wb.s_eh + k * ff, &wb.ey, nb * wb.s_ey, i * wb.s_ey + k * ne);
                }
            }
            g.q4_b_moe_combine(&wb.ey, nb * wb.s_ey, &wb.weights, nb * 64, &wb.sh_o, nb * ne, &wb.logits_r, nb * wb.s_rt, &wb.fo, ne, kk, n, 64, wb.s_ey, ne, wb.s_rt, c.n_expert);
            g.q4_b_hc_combine(&wb.res, &wb.fo, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
            lap(5);
        }
        while let Some(p) = pend.pop_front() {
            let _ = gref.read_finish(p);
        }
        // a stage that does not end the model hands the streams of all n tokens to the next card
        let (Some(head), Some(output)) = (&self.head, &self.output) else {
            let t = std::time::Instant::now();
            if self.keep_out {
                let b = g.read_bytes(&wb.res.clone().offset_end(((nb - n) * hcd * 4) as u64)).map_err(|e| anyhow::anyhow!(e))?;
                bp[9].set(bp[9].get() + t.elapsed().as_secs_f64());
                self.job_mark(true);
                self.out = Some(b);
                return Ok(Vec::new());
            }
            let r = g.read_all(vec![(wb.res.clone().offset_end(((nb - n) * hcd * 4) as u64), n * hcd)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
            bp[9].set(bp[9].get() + t.elapsed().as_secs_f64());
            self.job_mark(true);
            return Ok(r);
        };
        if want == Want::None {
            self.mtp_saw(&wb.res, tokens, pos0, n)?;
            let _ = self.gpu.sync_recycle();
            self.job_mark(true);
            return Ok(Vec::new());
        }
        let t0 = if want == Want::Last { n - 1 } else { 0 };
        self.hc_block_b(head, &wb.res, t0, n);
        mm(g, tab, output, n - t0, &wb.cur, nb * ne, t0 * ne, ne, &wb.logits, nb.min(logit_rows()) * c.vocab, 0, c.vocab);
        if matches!(want, Want::Argmax | Want::Check) {
            let ix = g.qw_argmax_rows(&wb.logits, n, c.vocab);
            let l = g.read_all(vec![(ix, n)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
            self.mtp_saw(&wb.res, tokens, pos0, n)?;
            self.job_mark(true);
            return Ok(l);
        }
        let l = g.read_all(vec![(wb.logits.clone(), (n - t0) * c.vocab)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        self.mtp_saw(&wb.res, tokens, pos0, n)?;
        self.job_mark(true);
        Ok(l)
    }

    /// Buffers for passes that check up to `n` tokens.
    fn make_keep(&mut self, n: usize) -> Result<()> {
        if !batch_kernels(&self.gpu) {
            bail!("Want::Check needs the whole-batch delta-net kernels");
        }
        if self.keep.as_ref().is_some_and(|k| k.n >= n) {
            return Ok(());
        }
        let c = &self.m.cfg;
        let (ch, st) = (c.conv_channels(), c.n_v_heads * c.head_k * c.head_k);
        let g = &self.gpu;
        let lin = self.layers.iter().map(|l| matches!(l.mixer, DMixer::Lin { .. }).then(|| (zeros(g, 6 * ch), zeros(g, n * ch), zeros(g, (n - 1) * st)))).collect();
        let ple = self.layers.iter().find_map(|l| l.ple.as_ref()).zip(c.ple.as_ref()).map(|(p, pc)| {
            let len = pc.hist() * c.hc_dim();
            (p.hist.clone(), zeros(g, len), len)
        });
        let ring = self.layers.iter().map(|l| matches!(l.mixer, DMixer::Attn { idx: Some(_), .. }).then(|| zeros(g, c.kpool * 128))).collect();
        self.keep = Some(SpecKeep { n, ring, lin, ple });
        Ok(())
    }

    /// After a [`Want::Check`] pass of `n` tokens at `pos0`: make the state that of its first `keep` tokens (1 ..= n). Nothing is computed again.
    /// The K/V cells past them need nothing: they are written before they are read.
    pub fn keep_first(&self, pos0: usize, n: usize, keep: usize) {
        assert!(keep >= 1 && keep <= n);
        if keep == n {
            return;
        }
        let c = &self.m.cfg;
        let g = &self.gpu;
        let (ch, st, hcd) = (c.conv_channels(), c.n_v_heads * c.head_k * c.head_k, c.hc_dim());
        let k = self.keep.as_ref().expect("a Want::Check pass came before");
        let pp = g.upload_u32(vec![pos0 as u32, keep as u32]);
        for (l, kl) in self.layers.iter().zip(&k.lin) {
            if let (DMixer::Lin { st2, s, .. }, Some((c0, q0, h))) = (&l.mixer, kl) {
                g.q4_copy(c0, st2, 6 * ch, 6 * ch, 0);
                g.qp_conv_state(q0, k.n, st2, &pp, ch);
                g.q4_copy(&h.clone().offset_start(((keep - 1) * st * 4) as u64), s, st, st, 0);
            }
        }
        for (l, saved) in self.layers.iter().zip(&k.ring) {
            if let (DMixer::Attn { idx: Some(ix), .. }, Some(saved)) = (&l.mixer, saved) {
                // the raw keys the dropped tokens overwrote (a pass writes a slot once: `check_most`); a block only they completed is
                // written again before it is counted
                for t in pos0 + keep..pos0 + n {
                    let o = (t % c.kpool) * 128;
                    g.q4_copy(&saved.clone().offset_start((o * 4) as u64), &ix.ring, 128, c.kpool * 128, o);
                }
            }
        }
        if let (Some((live, saved, len)), Some(pc)) = (&k.ple, &c.ple) {
            // the ring columns the dropped tokens overwrote
            for t in pos0 + keep..pos0 + n {
                let o = (t % pc.hist()) * hcd;
                g.q4_copy(&saved.clone().offset_start((o * 4) as u64), live, hcd, *len, o);
            }
        }
    }

    /// After a pass that failed (the card was full): what it should have written counts as never written, and every later pass that touches it is
    /// skipped. So give the scratch buffers back, write every buffer the passes write, and forget which experts the slots hold. The sequence
    /// on the card is gone.
    pub fn recover(&mut self) {
        self.gpu.free_spare();
        self.keep = None;
        self.next_in = None;
        self.last_pass = None;
        let mut v = [self.early.all(), self.ws.all(), self.wb.all()].concat();
        v.extend([&self.pin_routes, &self.card_pos]);
        for l in self.layers.iter().chain(self.mtp.iter().map(|m| &m.layer)) {
            match &l.mixer {
                DMixer::Attn { kc, vc, ks, vs, idx, .. } => {
                    v.extend([kc, vc]);
                    v.extend(ks.iter().chain(vs));
                    v.extend(idx.iter().flat_map(|i| [&i.ring, &i.pool, &i.sel]));
                }
                DMixer::Lin { st2, s, .. } => v.extend([st2, s]),
            }
            v.extend(l.ple.iter().map(|p| &p.hist));
        }
        if let Some(m) = &self.mtp {
            v.extend([&m.en, &m.hn, &m.inp, &m.hsrc, &m.seen, &m.hout]);
        }
        for i in 0..self.slots.handles.len() {
            if !self.slots.pinned[i] {
                self.slots.owner[i].take().map(|o| self.slots.map.remove(&o));
                v.push(&self.slots.handles[i]);
            }
        }
        v.extend(self.stage.iter().map(|s| &s.0));
        for h in v {
            self.gpu.write_u32_owned(h, vec![0u32; (h.size() / 4) as usize]);
            // one at a time: the host copies wait for the card
            let _ = self.gpu.sync();
        }
    }
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// The value in use of a setting that can change between passes; `None` where this load has no such setting.
    pub fn live(&self, knob: &str) -> Option<String> {
        match knob {
            // off CUDA the wait inside a pass keeps the card's job short: not a matter of speed
            "LB_Q4_BATCH_PIPE" if self.gpu.is_cuda() => Some(self.batch_pipe.to_string()),
            "LB_Q4_FLUSH" => Some((self.prof.flush as usize).to_string()),
            "LB_Q4_SWAPS" => self.lane.as_ref().map(|l| l.swaps.to_string()),
            _ => None,
        }
    }

    /// Change a setting [`live`](Self::live) knows, from the next pass on. False: not here, or not a number.
    pub fn set_live(&mut self, knob: &str, value: &str) -> bool {
        let (true, Ok(v)) = (self.live(knob).is_some(), value.parse::<usize>()) else { return false };
        match knob {
            "LB_Q4_BATCH_PIPE" => self.batch_pipe = v,
            "LB_Q4_FLUSH" => self.prof.flush = v != 0,
            _ => self.lane.as_mut().unwrap().swaps = v,
        }
        true
    }

    pub fn config(&self) -> &crate::Config {
        &self.m.cfg
    }

    /// The most tokens a pass may have that can be taken back; 0 where the whole-batch kernels do not run.
    pub fn check_most(&self) -> usize {
        if !batch_kernels(&self.gpu) {
            return 0;
        }
        let c = &self.m.cfg;
        let most = self.wb.cap.min(LOGIT_ROWS);
        // the PLE history and the ring of raw indexer keys take one token a column
        let most = c.ple.as_ref().map_or(most, |p| most.min(p.hist()));
        if self.cap > c.idx_top_k { most.min(c.kpool) } else { most }
    }

    /// One pass over `x` and `drafts` that can be taken back with [`take_back`](Self::take_back): the logits after each of them
    /// (`[token][vocab]`), or with `argmax` the most likely token as u32 bit patterns. `seq` = the tokens before `x`; all are appended.
    pub fn check(&mut self, seq: &mut Vec<u32>, x: u32, drafts: &[u32], argmax: bool) -> Result<Vec<f32>> {
        let p1 = seq.len();
        seq.push(x);
        seq.extend_from_slice(drafts);
        let batch = seq[p1..].to_vec();
        let l = self.forward_batch(&batch, p1, seq, if argmax { Want::Check } else { Want::CheckAll })?;
        self.last_pass = Some((p1, batch.len()));
        Ok(l)
    }

    /// The MTP block over `toks.len()` tokens at positions `pos0..`; `mtp.hsrc` rows `0..n` hold the trunk stream state each token is paired with.
    /// Fills the block's K/V cells for those positions. Leaves the last row's output state in `mtp.hout`.
    fn mtp_batch(&self, toks: &[u32], pos0: usize, want: Want) -> Result<Vec<f32>> {
        let mt = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no MTP block loaded (LB_Q4_MTP=1)"))?;
        let mm = self.m.mtp.as_ref().unwrap();
        let m = self.m;
        let c = &m.cfg;
        let n = toks.len();
        let (g, wb, tab) = (&self.gpu, &self.wb, &self.tab);
        let (ne, hc, hcd, nb) = (c.n_embd, c.hc, c.hc_dim(), wb.cap);
        let (nh, nkv, hd, kk, ff) = (c.n_head, c.n_head_kv, c.head_dim, c.n_used, c.ff_exp);
        let vw = |h: &Handle, i: usize, st: usize| h.clone().offset_start((i * st * 4) as u64);
        let mut emb = vec![0f32; n * ne];
        for (i, &t) in toks.iter().enumerate() {
            m.embed(t, pos0 + i, self.places.borrow().as_ref(), &mut emb[i * ne..(i + 1) * ne]);
        }
        // these cells need not be those of the trunk's last pass
        self.send_places(pos0, n);
        g.write_f32_owned(&wb.emb.clone().offset_end(((nb - n) * ne * 4) as u64), emb);
        g.q4_rms_rows_b(&wb.emb, &mt.enorm, &mt.en, n, ne, ne, 0, 1, c.eps);
        g.q4_rms_rows_b(&mt.hsrc, &mt.hnorm, &mt.hn, n * hc, ne, hcd, ne, hc, c.eps);
        g.q4_mtp_cat(&mt.en, &mt.hn, &mt.inp, ne, hc, n);
        qmvn(g, tab, &mt.eh, n * hc, &mt.inp, nb * hc * 2 * ne, 0, 2 * ne, &wb.res, nb * hcd, 0, ne);
        let ts = c.rope_base.powf(-2.0 / c.n_rot as f32);
        let (dl, hl) = (&mt.layer, &mm.layer);
        self.hc_block_b(&dl.hc_attn, &wb.res, 0, n);
        match &dl.mixer {
            DMixer::Attn { q, k, v, o, qn, kn, kc, vc, ks, vs, idx: _ } => {
                qmvn(g, tab, k, n, &wb.cur, nb * ne, 0, ne, &wb.kraw, nb * wb.s_kv, 0, wb.s_kv);
                qmvn(g, tab, v, n, &wb.cur, nb * ne, 0, ne, &wb.vraw, nb * wb.s_kv, 0, wb.s_kv);
                let rows = batch_kernels(g) && ks.is_none() && wb.s_qf == nh * hd * 2 && wb.s_kv == nkv * hd;
                let geo = (nh, nkv, hd, c.n_rot / 2, self.cap);
                let pp = g.upload_u32(vec![pos0 as u32]);
                if rows && want == Want::None && mtp_kv_only() {
                    // catch-up: only the K/V cells are read later (the query is not worked out: what is in its place is not looked at)
                    g.qp_attn_prep_rows(&wb.qf, &wb.kraw, &wb.vraw, qn, kn, kc, vc, &pp, n, geo, c.eps, ts);
                    return Ok(Vec::new());
                }
                qmvn(g, tab, q, n, &wb.cur, nb * ne, 0, ne, &wb.qf, nb * wb.s_qf, 0, wb.s_qf);
                if rows {
                    let a = g.qp_attention(&wb.qf, &wb.kraw, &wb.vraw, qn, kn, kc, vc, &pp, n, geo, c.eps, ts);
                    qmvn(g, tab, o, n, &a, n * nh * hd, 0, nh * hd, &wb.aout, nb * ne, 0, ne);
                } else {
                    for i in 0..n {
                        g.qw_write_u32(&wb.pos[i], &[(pos0 + i) as u32]);
                        let a = if let (Some(ks), Some(vs)) = (ks, vs) { g.qw_attention_q8(&vw(&wb.qf, i, wb.s_qf), &vw(&wb.kraw, i, wb.s_kv), &vw(&wb.vraw, i, wb.s_kv), qn, kn, (kc, ks, vc, vs), &wb.pos[i], (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts) } else { g.qw_attention(&vw(&wb.qf, i, wb.s_qf), &vw(&wb.kraw, i, wb.s_kv), &vw(&wb.vraw, i, wb.s_kv), qn, kn, kc, vc, &wb.pos[i], (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts) };
                        g.q4_copy(&a, &wb.att, nh * hd, nb * wb.s_att, i * wb.s_att);
                    }
                    qmvn(g, tab, o, n, &wb.att, nb * wb.s_att, 0, wb.s_att, &wb.aout, nb * ne, 0, ne);
                }
            }
            DMixer::Lin { .. } => unreachable!("the MTP block is an attention layer"),
        }
        if want == Want::None && mtp_kv_only() {
            // catch-up: only the K/V cells written above are read later (a chain starts from the kept streams, not from `hout`)
            let _ = g.sync_recycle();
            return Ok(Vec::new());
        }
        g.q4_b_hc_combine(&wb.res, &wb.aout, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
        self.hc_block_b(&dl.hc_ffn, &wb.res, 0, n);
        qmvn(g, tab, &dl.rt, n, &wb.cur, nb * ne, 0, ne, &wb.logits_r, nb * wb.s_rt, 0, wb.s_rt);
        qmvn(g, tab, &dl.shgu, n, &wb.cur, nb * ne, 0, ne, &wb.sh_g, nb * wb.s_shg, 0, wb.s_shg);
        g.qw_route_into(&wb.logits_r, nb * wb.s_rt, &wb.routes, nb * 64, &wb.weights, nb * 64, n, wb.s_rt, 64, 64, c.n_expert, kk);
        g.q4_b_silu_gu(&wb.sh_g, nb * wb.s_shg, &wb.sh_h, nb * wb.s_shh, c.ff_shexp, 1, wb.s_shg, wb.s_shh, n);
        qmvn(g, tab, &dl.sh_down, n, &wb.sh_h, nb * wb.s_shh, 0, wb.s_shh, &wb.sh_o, nb * ne, 0, ne);
        let r = &mt.res;
        let mkm = |ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: r.h.clone(), w_words: r.words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
        let per_g = hl.gate_exps.row_bytes() * hl.gate_exps.rows / c.n_expert;
        if !(hl.gate_exps.ty == hl.up_exps.ty && per_g % 4 == 0 && r.off[1] == per_g) {
            bail!("MTP experts: gate and up must be one type, adjacent");
        }
        qmv_pairs(g, tab, &mkm(hl.gate_exps.ty, 2 * ff, ne, r.off[0]), &wb.cur, nb * ne, 0, &wb.eg, nb * wb.s_eg, 0, n * kk, r.stride, ne, kk, &wb.routes, nb * 64, kk, 64);
        g.q4_b_silu_gu(&wb.eg, nb * wb.s_eg, &wb.eh, nb * wb.s_eh, ff, kk, wb.s_eg, wb.s_eh, n);
        let rd = &mt.res_d;
        let mkd = IqMat { w: rd.h.clone(), w_words: rd.words, kind: lb_q4_gpu::iq::kind_of(hl.down_exps.ty).unwrap(), rows: ne, cols: ff, row_bytes: hl.down_exps.ty.row_bytes(ff).unwrap(), w_off: 0 };
        qmv_pairs(g, tab, &mkd, &wb.eh, nb * wb.s_eh, 0, &wb.ey, nb * wb.s_ey, 0, n * kk, rd.stride, ff, 1, &wb.routes, nb * 64, kk, 64);
        g.q4_b_moe_combine(&wb.ey, nb * wb.s_ey, &wb.weights, nb * 64, &wb.sh_o, nb * ne, &wb.logits_r, nb * wb.s_rt, &wb.fo, ne, kk, n, 64, wb.s_ey, ne, wb.s_rt, c.n_expert);
        g.q4_b_hc_combine(&wb.res, &wb.fo, nb * ne, &wb.lo, nb * wb.s_lo, ne, hc, n, c.hc_lr, wb.s_lo, ne);
        g.q4_copy(&vw(&wb.res, n - 1, hcd), &mt.hout, hcd, hcd, 0);
        if want == Want::None {
            let _ = g.sync_recycle();
            return Ok(Vec::new());
        }
        let t0 = if matches!(want, Want::Last | Want::Argmax) { n - 1 } else { 0 };
        self.hc_block_b(&mt.head, &wb.res, t0, n);
        let whole = self.output.as_ref().unwrap();
        if want == Want::Argmax {
            // a guess that is checked anyway: only the words with the lower numbers, which are the frequent ones
            let rows = mtp_words().min(c.vocab);
            qmv(g, tab, &IqMat { rows, ..whole.clone() }, &wb.cur, nb * ne, t0 * ne, &wb.logits, rows, 0);
            let ix = g.qw_argmax_p(&wb.logits, rows);
            return g.read_all(vec![(ix, 2)]).map(|mut v| v.remove(0)).map_err(|e| anyhow::anyhow!(e));
        }
        qmvn(g, tab, whole, n - t0, &wb.cur, nb * ne, t0 * ne, ne, &wb.logits, nb.min(logit_rows()) * c.vocab, 0, c.vocab);
        let l = g.read_all(vec![(wb.logits.clone(), (n - t0) * c.vocab)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        Ok(l)
    }

    /// Rows `from ..= to` of the draft layer's input: the streams of the token before each.
    fn mtp_pair(&self, mt: &DevMtp, from: usize, to: usize) {
        let hcd = self.m.cfg.hc_dim();
        let (mut p, mut row) = (from, 0);
        while p <= to {
            // (position 0 pairs with row SEEN - 1, zeros)
            let at = (p + SEEN - 1) % SEEN;
            let n = (to + 1 - p).min(SEEN - at);
            self.gpu.q4_copy(&mt.seen.clone().offset_start((at * hcd * 4) as u64), &mt.hsrc, n * hcd, self.wb.cap * hcd, row * hcd);
            (p, row) = (p + n, row + n);
        }
    }

    /// After every pass of the trunk over the `n` tokens of `tokens` from `pos0` on, `res` = its streams: keep them for the draft layer, and let
    /// it catch up where too many wait. Nothing without a draft layer.
    fn mtp_saw(&self, res: &Handle, tokens: &[u32], pos0: usize, n: usize) -> Result<()> {
        let Some(mt) = &self.mtp else { return Ok(()) };
        let hcd = self.m.cfg.hc_dim();
        // (a sequence taken back: its cells from there on are another text's)
        mt.have.set(mt.have.get().min(pos0));
        let long = n > SEEN / 2;
        if long {
            // the first of them pairs with the token before the pass, the others with each other. (Tokens of short passes that still wait
            // here, at most SEEN / 2, keep what is in their cells: drafts only.)
            self.mtp_pair(mt, pos0, pos0);
            self.gpu.q4_copy(res, &mt.hsrc, (n - 1) * hcd, self.wb.cap * hcd, hcd);
        }
        let last = n.min(SEEN);
        let mut i = n - last;
        while i < n {
            let at = (pos0 + i) % SEEN;
            let k = (n - i).min(SEEN - at);
            self.gpu.q4_copy(&res.clone().offset_start((i * hcd * 4) as u64), &mt.seen, k * hcd, SEEN * hcd, at * hcd);
            i += k;
        }
        let end = pos0 + n;
        if long {
            self.mtp_batch(&tokens[pos0..end], pos0, Want::None)?;
            mt.have.set(end);
        } else if end - mt.have.get() > SEEN / 2 {
            let from = mt.have.get();
            self.mtp_pair(mt, from, end - 1);
            self.mtp_batch(&tokens[from..end], from, Want::None)?;
            mt.have.set(end);
        }
        Ok(())
    }

    /// Drafts for what follows `x`, the token after `seq` (which the trunk has processed): each with the probability the draft layer gives it.
    /// `more` is asked before every draft, with the probabilities so far. The layer catches up on the way: one batch with the first draft.
    pub fn mtp_drafts(&self, seq: &[u32], x: u32, most: usize, more: &mut dyn FnMut(&[f32]) -> bool) -> Result<(Vec<u32>, Vec<f32>)> {
        let mt = self.mtp.as_ref().ok_or_else(|| anyhow::anyhow!("no MTP block loaded (LB_Q4_MTP=1)"))?;
        let (p, hcd) = (seq.len(), self.m.cfg.hc_dim());
        let (mut drafts, mut said) = (Vec::new(), Vec::new());
        while drafts.len() < most && p + drafts.len() + 1 < self.cap && more(&said) {
            let r = if drafts.is_empty() {
                let mut from = mt.have.get().min(p).max((p + 1).saturating_sub(SEEN));
                if p - from > 3 && mtp_kv_only() {
                    // after a rest: only the last one makes a draft, of the others the cells are enough. (The whole block over 5 or 17 rows
                    // also compiled kernels of its own in the middle of an answer: 458 and 346 ms, T10 + P100, 2026-12-27.)
                    self.mtp_pair(mt, from, p - 1);
                    self.mtp_batch(&seq[from..p], from, Want::None)?;
                    from = p;
                }
                self.mtp_pair(mt, from, p);
                let toks: Vec<u32> = seq[from..].iter().copied().chain([x]).collect();
                let r = self.mtp_batch(&toks, from, Want::Argmax)?;
                mt.have.set(p + 1);
                r
            } else {
                // a draft pairs with what the layer itself made of the one before; its cell is written again if the draft is right
                self.gpu.q4_copy(&mt.hout, &mt.hsrc, hcd, self.wb.cap * hcd, 0);
                self.mtp_batch(&[*drafts.last().unwrap()], p + drafts.len(), Want::Argmax)?
            };
            drafts.push(r[0].to_bits());
            said.push(r[1]);
        }
        Ok((drafts, said))
    }

    /// Take the last [`check`](Self::check) back to a sequence of `len` tokens (at least its first token stays). Only directly after it.
    pub fn take_back(&mut self, len: usize) {
        let (p1, n) = self.last_pass.expect("a checking pass came before");
        assert!(len > p1 && len <= p1 + n);
        self.keep_first(p1, n, len - p1);
    }
}

/// The experts of a layer as two device buffers: gate+up of every expert (stride `pg + pu`), and down (stride `pd`).
fn build_res_split(gpu: &Gpu, c: &Config, l: &Layer<'_>) -> (ResLayer, ResLayer) {
    let per_part = |q: &QuantMat<'_>| (q.row_bytes() * q.rows / c.n_expert).div_ceil(4) * 4;
    let (pg, pu, pd) = (per_part(&l.gate_exps), per_part(&l.up_exps), per_part(&l.down_exps));
    let mut gu = vec![0u8; (pg + pu) * c.n_expert];
    let mut dn = vec![0u8; pd * c.n_expert];
    for e in 0..c.n_expert {
        let per = |q: &QuantMat<'_>| q.row_bytes() * q.rows / c.n_expert;
        let (g, u, d) = (per(&l.gate_exps), per(&l.up_exps), per(&l.down_exps));
        gu[e * (pg + pu)..e * (pg + pu) + g].copy_from_slice(&l.gate_exps.bytes[e * g..(e + 1) * g]);
        gu[e * (pg + pu) + pg..e * (pg + pu) + pg + u].copy_from_slice(&l.up_exps.bytes[e * u..(e + 1) * u]);
        dn[e * pd..e * pd + d].copy_from_slice(&l.down_exps.bytes[e * d..(e + 1) * d]);
    }
    let up = |b: Vec<u8>, stride: usize, off: [usize; 3]| {
        let words: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let n = words.len();
        ResLayer { h: gpu.upload_u32(words), words: n, stride, off }
    };
    let r1 = up(gu, pg + pu, [0, pg, 0]);
    let _ = gpu.sync();
    let r2 = up(dn, pd, [0, 0, 0]);
    (r1, r2)
}

/// All 256 experts of a layer on the card (see `ResLayer`).
fn build_res(gpu: &Gpu, c: &Config, l: &Layer<'_>) -> ResLayer {
    let per_part = |q: &QuantMat<'_>| (q.row_bytes() * q.rows / c.n_expert).div_ceil(4) * 4;
    let (pg, pu, pd) = (per_part(&l.gate_exps), per_part(&l.up_exps), per_part(&l.down_exps));
    let stride = pg + pu + pd;
    let mut buf = vec![0u8; stride * c.n_expert];
    for e in 0..c.n_expert {
        let o = e * stride;
        for (q, off) in [(&l.gate_exps, 0), (&l.up_exps, pg), (&l.down_exps, pg + pu)] {
            let per = q.row_bytes() * q.rows / c.n_expert;
            buf[o + off..o + off + per].copy_from_slice(&q.bytes[e * per..(e + 1) * per]);
        }
    }
    let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n = words.len();
    ResLayer { h: gpu.upload_u32(words), words: n, stride, off: [0, pg, pg + pu] }
}

/// Upload one layer's dense weights (the experts stay with the caller) and its state buffers.
fn build_dlayer(gpu: &Gpu, c: &Config, l: &Layer<'_>, il: usize, cap: usize, bytes: &mut usize) -> Result<DLayer> {
    let (nkv, hd, ch) = (c.n_head_kv, c.head_dim, c.conv_channels());
            let mixer = match &l.mixer {
                Mixer::Attn(w) => {
                    let idx = match &w.idx {
                        Some(iw) if cap > c.idx_top_k && c.ratios[il] > 0 => {
                            if c.idx_dim != 128 {
                                bail!("QSA on the device handles an indexer key length of 128; this file has {}", c.idx_dim);
                            }
                            let blocks = (cap / c.kpool).max(1);
                            *bytes += (iw.q_norm.len() + iw.k_norm.len() + c.kpool * 128 + blocks * 128 + c.idx_top_k + c.kpool) * 4;
                            Some(DIdx { kq: up(gpu, &iw.q_proj, bytes)?, kk: up(gpu, &iw.k_proj, bytes)?, qn: f32h(gpu, &iw.q_norm), kn: f32h(gpu, &iw.k_norm), ring: zeros(gpu, c.kpool * 128), pool: zeros(gpu, blocks * 128), sel: gpu.upload_u32(vec![0u32; c.idx_top_k + c.kpool]) })
                        }
                        _ => None,
                    };
                    *bytes += (w.q_norm.len() + w.k_norm.len()) * 4 + 2 * cap * nkv * hd * 4;
                    DMixer::Attn { q: up(gpu, &w.q, bytes)?, k: up(gpu, &w.k, bytes)?, v: up(gpu, &w.v, bytes)?, o: up(gpu, &w.o, bytes)?, qn: f32h(gpu, &w.q_norm), kn: f32h(gpu, &w.k_norm), kc: zeros(gpu, if kv_q8() { cap * nkv * hd / 4 } else { cap * nkv * hd }), vc: zeros(gpu, if kv_q8() { cap * nkv * hd / 4 } else { cap * nkv * hd }), ks: kv_q8().then(|| zeros(gpu, cap * nkv * hd / 32)), vs: kv_q8().then(|| zeros(gpu, cap * nkv * hd / 32)), idx }
                }
                Mixer::Lin(w) => {
                    let qz = up(gpu, &w.qkv_z, bytes)?;
                    *bytes += (w.conv.len() + w.a.len() + w.dt_bias.len() + w.norm.len()) * 4 + (2 * 3 * ch + c.n_v_heads * c.head_k * c.head_k) * 4;
                    DMixer::Lin { qkv: view(&qz, 0, ch), z: view(&qz, ch, c.d_inner), qz: qz.clone(), ba: up(gpu, &w.beta_alpha, bytes)?, conv: f32h(gpu, &w.conv), a: f32h(gpu, &w.a), dt: f32h(gpu, &w.dt_bias), norm: f32h(gpu, &w.norm), out: up(gpu, &w.out, bytes)?, st2: zeros(gpu, 2 * 3 * ch), s: zeros(gpu, c.n_v_heads * c.head_k * c.head_k) }
                }
            };
            let ple = match (&l.ple, &c.ple) {
                (Some(w), Some(p)) => Some(up_ple(gpu, w, p.hist(), c.hc_dim(), bytes)?),
                _ => None,
            };
            *bytes += l.router.len() * 4;
            Ok(DLayer {
                hc_attn: up_hc(gpu, &l.hc_attn, bytes)?,
                hc_ffn: up_hc(gpu, &l.hc_ffn, bytes)?,
                mixer,
                ple,
                rt: f32mat(gpu, &[&l.router[..], &l.sh_gate_inp[..]].concat(), c.n_expert + 1, c.n_embd)?,
                shgu: {
                    let b = [l.sh_gate.bytes, l.sh_up.bytes].concat();
                    IqMat::upload(gpu, l.sh_gate.ty, l.sh_gate.rows + l.sh_up.rows, l.sh_gate.cols, &b).map_err(|e| anyhow::anyhow!(e))?
                },
                router: f32mat(gpu, &l.router, c.n_expert, c.n_embd)?,
                sh_gate: up(gpu, &l.sh_gate, bytes)?,
                sh_up: up(gpu, &l.sh_up, bytes)?,
                sh_down: up(gpu, &l.sh_down, bytes)?,
                sh_gate_inp: f32mat(gpu, &l.sh_gate_inp, 1, c.n_embd)?,
            })
}

fn up_ple(gpu: &Gpu, w: &PleW<'_>, hist_cols: usize, hcd: usize, bytes: &mut usize) -> Result<DPle> {
    *bytes += (w.norm_key.len() * 3 + w.conv.len() + hist_cols * hcd) * 4;
    Ok(DPle { key: up(gpu, &w.key, bytes)?, value: up(gpu, &w.value, bytes)?, nk: f32h(gpu, &w.norm_key), nq: f32h(gpu, &w.norm_query), nc: f32h(gpu, &w.norm_conv), cw: f32h(gpu, &w.conv), hist: zeros(gpu, hist_cols * hcd) })
}

#[allow(dead_code)]
/// `LB_Q4_KV=q8`: K and V of the attention layers are kept as q8_0 (8.5 bits a value) instead of f32.
pub fn kv_q8() -> bool {
    std::env::var("LB_Q4_KV").is_ok_and(|v| v == "q8" || v == "q8_0")
}

fn _unused(_: &Config, _: &Layer<'_>) {}

/// Open the card named by `LB_CUDA_DEVICE` (CUDA build) or `LB_WGPU_DEVICE` (wgpu / Vulkan), as every engine here does.
pub fn open_gpu() -> Result<Gpu> {
    lb_q4_gpu::bar::prefer_direct();
    Gpu::open().map_err(|e| anyhow::anyhow!(e))
}

/// The NautiBurn routing scrape of this process (`NAUTIBURN_SCRAPE_DIR` switches it on; `NAUTIBURN_MODEL_ID`, default `qwen4-35b-a3b`,
/// the name the routing store already keeps Qwen4 under; `NAUTIBURN_CLASS_ID`, default `lb-qwen4`). One for every DevModel of a pipe,
/// so the stages of a split model write one file a request. The server flushes it after each request.
pub fn scraper() -> &'static lb_capture::scrape::Scraper {
    static S: std::sync::OnceLock<lb_capture::scrape::Scraper> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let s = lb_capture::scrape::Scraper::from_env("qwen4-35b-a3b");
        if std::env::var_os("NAUTIBURN_CLASS_ID").is_none() {
            s.set_class_id("lb-qwen4".into());
        }
        s
    })
}

/// Routing profile file: "LBQ4PRF1", n_layer u32, n_expert u32, then `[layer][expert]` u32 counts (little endian).
pub fn load_profile(path: &std::path::Path, n_layer: usize, n_expert: usize) -> Result<Vec<u32>> {
    let b = std::fs::read(path).map_err(|e| anyhow::anyhow!("profile {}: {e}", path.display()))?;
    if b.len() < 16 || &b[..8] != b"LBQ4PRF1" {
        bail!("{} is not a routing profile", path.display());
    }
    let (nl, ne) = (u32::from_le_bytes(b[8..12].try_into()?) as usize, u32::from_le_bytes(b[12..16].try_into()?) as usize);
    if nl != n_layer || ne != n_expert || b.len() != 16 + 4 * nl * ne {
        bail!("profile is {nl} layers x {ne} experts, the model has {n_layer} x {n_expert}");
    }
    Ok(b[16..].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

pub fn save_profile(path: &std::path::Path, n_layer: usize, n_expert: usize, counts: &[u32]) -> Result<()> {
    let mut b = b"LBQ4PRF1".to_vec();
    b.extend_from_slice(&(n_layer as u32).to_le_bytes());
    b.extend_from_slice(&(n_expert as u32).to_le_bytes());
    for c in counts {
        b.extend_from_slice(&c.to_le_bytes());
    }
    std::fs::write(path, b)?;
    Ok(())
}

impl Drop for DevModel<'_, '_> {
    fn drop(&mut self) {
        drop(self.writer.take());
        if let Ok(f) = std::env::var("LB_Q4_PROFILE_OUT") {
            let mut c = self.counts.borrow().clone();
            let n = c.len() / self.n_expert;
            // accumulate onto an existing profile of the same shape (several runs make one profile)
            if let Ok(old) = load_profile(std::path::Path::new(&f), n, self.n_expert) {
                for (a, b) in c.iter_mut().zip(old) {
                    *a += b;
                }
            }
            match save_profile(std::path::Path::new(&f), n, self.n_expert, &c) {
                Ok(()) => eprintln!("qwen4 device: routing profile of {} picks written to {f}", c.iter().map(|&x| x as u64).sum::<u64>()),
                Err(e) => eprintln!("qwen4 device: profile not written: {e}"),
            }
        }
    }
}

#[cfg(test)]
mod ckp_tests {
    use super::*;

    fn rnd(n: usize, seed: u64) -> Vec<f32> {
        let mut st = seed | 1;
        (0..n)
            .map(|_| {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                ((st >> 40) as f32 / 16777216.0 * 2.0 - 1.0) * 3.0
            })
            .collect()
    }

    fn sample(len: usize) -> DevCheckpoint {
        let cell = 512;
        DevCheckpoint {
            len,
            lin: (0..3).map(|i| (rnd(96, 10 + i), rnd(640, 20 + i))).collect(),
            ple: vec![rnd(72, 30)],
            kv: std::sync::Arc::new(KvPart { from: 0, kv: (0..2).map(|i| (rnd(len * cell, 40 + i), rnd(len * cell, 50 + i))).collect(), before: None }),
            idx: Vec::new(),
        }
    }

    /// The same checkpoint with its cells in parts that end at `cuts`.
    fn in_parts(cp: &DevCheckpoint, cuts: &[usize]) -> DevCheckpoint {
        let cell = 512;
        let mut before = None;
        let mut from = 0;
        for &to in cuts.iter().chain([&cp.len]) {
            let kv = cp.kv.kv.iter().map(|(k, v)| (k[from * cell..to * cell].to_vec(), v[from * cell..to * cell].to_vec())).collect();
            before = Some(std::sync::Arc::new(KvPart { from, kv, before: before.take() }));
            from = to;
        }
        DevCheckpoint { len: cp.len, lin: cp.lin.clone(), ple: cp.ple.clone(), kv: before.unwrap(), idx: cp.idx.clone() }
    }

    #[test]
    fn a_short_pass_on_cuda_runs_through_unless_a_depth_was_set() {
        assert!(short_runs_through(true, 1, false) && short_runs_through(true, 8, false));
        assert!(!short_runs_through(true, 9, false), "a long batch keeps its bound");
        assert!(!short_runs_through(false, 2, false), "the other runtime needs its waits");
        assert!(!short_runs_through(true, 2, true), "a depth set by hand counts");
    }

    #[test]
    fn cells_in_parts_write_the_same_file_and_are_counted_once() {
        let cp = sample(9);
        let parts = in_parts(&cp, &[2, 3, 8]);
        assert_eq!(parts.parts().iter().map(|p| p.from).collect::<Vec<_>>(), [0, 2, 3, 8]);
        assert_eq!((parts.bytes(), parts.bytes_split()), (cp.bytes(), cp.bytes_split()));
        for enc in [KvEnc::F32, KvEnc::F16, KvEnc::Q8] {
            let (mut a, mut b) = (Vec::new(), Vec::new());
            cp.write_to(&mut a, enc).unwrap();
            parts.write_to(&mut b, enc).unwrap();
            assert_eq!(a, b);
        }
        // a later checkpoint of the same sequence shares the parts of the one before it
        let last = std::sync::Arc::new(KvPart { from: 9, kv: vec![(rnd(1024, 70), rnd(1024, 71)); 2], before: Some(parts.kv.clone()) });
        let later = DevCheckpoint { len: 11, lin: cp.lin.clone(), ple: cp.ple.clone(), kv: last, idx: Vec::new() };
        let mut all: std::collections::HashMap<usize, usize> = parts.pieces().into_iter().collect();
        let before = all.values().sum::<usize>();
        all.extend(later.pieces());
        let fixed = cp.bytes_split().0;
        assert_eq!(all.values().sum::<usize>() - before, fixed + 4 * 4 * 1024);
        // the shared part outlives the checkpoint it came with
        drop(parts);
        assert_eq!(later.parts().len(), 5);
    }

    #[test]
    fn a_long_chain_of_parts_goes_without_running_out_of_stack() {
        let mut p = None;
        for from in 0..200_000 {
            p = Some(std::sync::Arc::new(KvPart { from, kv: Vec::new(), before: p.take() }));
        }
        drop(p);
    }

    fn round_trip(cp: &DevCheckpoint, enc: KvEnc) -> (DevCheckpoint, usize) {
        let mut buf = Vec::new();
        let n = cp.write_to(&mut buf, enc).unwrap();
        assert_eq!(n as usize, buf.len());
        let (back, e) = DevCheckpoint::read_from(&mut &buf[..]).unwrap();
        assert_eq!(e, enc);
        (back, buf.len())
    }

    #[test]
    fn f32_file_is_bit_exact() {
        let cp = sample(7);
        let (b, n) = round_trip(&cp, KvEnc::F32);
        assert_eq!(b.len, 7);
        let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (x, y) in cp.lin.iter().zip(&b.lin) {
            assert_eq!((bits(&x.0), bits(&x.1)), (bits(&y.0), bits(&y.1)));
        }
        assert_eq!(bits(&cp.ple[0]), bits(&b.ple[0]));
        for (x, y) in cp.kv.kv.iter().zip(&b.kv.kv) {
            assert_eq!((bits(&x.0), bits(&x.1)), (bits(&y.0), bits(&y.1)));
        }
        // header 8 + 5*4 + 8, one u64 count per vector, then the data
        assert_eq!(n, 36 + 8 * (3 * 2 + 1 + 2 * 2) + cp.bytes());
    }

    #[test]
    fn f16_and_q8_keep_the_fixed_state_exact_and_round_only_kv() {
        let cp = sample(5);
        let (fixed, kvb) = cp.bytes_split();
        for (enc, kv_bytes) in [(KvEnc::F16, kvb / 2), (KvEnc::Q8, kvb / 4 / 32 * 34)] {
            let (b, n) = round_trip(&cp, enc);
            assert_eq!(n, 36 + 8 * 11 + fixed + kv_bytes);
            assert_eq!(cp.lin[2].1.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.lin[2].1.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
            for (x, y) in cp.kv.kv.iter().zip(&b.kv.kv) {
                for (orig, got) in [(&x.0, &y.0), (&x.1, &y.1)] {
                    assert_eq!(orig.len(), got.len());
                    for (blk_o, blk_g) in orig.chunks(32).zip(got.chunks(32)) {
                        let amax = blk_o.iter().fold(0f32, |m, v| m.max(v.abs()));
                        // f16: relative rounding 2^-11. q8_0 (ggml's): the value is rounded with the exact step d = amax/127 (half a step
                        // at most) but decoded with d stored as f16, which is off by up to d * 2^-11; times |q| <= 127 that adds
                        // 127 / 2048 = 0.062 of a step. Bound: 0.562 d, taken as 0.57.
                        let tol = if enc == KvEnc::F16 { amax * 6e-4 } else { amax / 127.0 * 0.57 };
                        for (o, g) in blk_o.iter().zip(blk_g) {
                            assert!((o - g).abs() <= tol, "{enc:?}: {o} vs {g}, tol {tol}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn q8_matches_ggml_rounding_on_a_known_block() {
        let mut x = vec![0f32; 32];
        x[0] = 1.27;
        x[1] = -0.635;
        x[2] = 0.004; // below half a step (0.01 / 2): rounds to 0
        let raw = KvEnc::Q8.encode(&x).unwrap();
        assert_eq!(raw.len(), 34);
        assert_eq!((raw[2] as i8, raw[3] as i8, raw[4] as i8), (127, -64, 0));
        let back = KvEnc::Q8.decode(&raw, 32);
        assert!((back[0] - 1.27).abs() < 1e-3 && (back[1] + 0.64).abs() < 1e-3 && back[2] == 0.0);
    }

    #[test]
    fn conv_state_is_made_canonical() {
        // 2 x 3 x ch with ch = 2: half 0 = 1..6, half 1 = 7..12
        let st: Vec<f32> = (1..=12).map(|v| v as f32).collect();
        let (mut a, mut b) = (st.clone(), st.clone());
        canon_conv(&mut a, 0);
        canon_conv(&mut b, 1);
        assert_eq!(a, [1., 2., 3., 4., 5., 6., 1., 2., 3., 4., 5., 6.]);
        assert_eq!(b, [7., 8., 9., 10., 11., 12., 7., 8., 9., 10., 11., 12.]);
        // a version-1 file (fused path: live half = len % 2) comes back canonical; a version-2 file is taken as it is
        let mut cp = sample(5);
        cp.lin[0].0 = (1..=96).map(|v| v as f32).collect();
        let mut buf = Vec::new();
        cp.write_to(&mut buf, KvEnc::F32).unwrap();
        let (v2, _) = DevCheckpoint::read_from(&mut &buf[..]).unwrap();
        assert_eq!(v2.lin[0].0, cp.lin[0].0);
        // the same bytes as a version-1 file: that header has three section counts (no indexer count at bytes 24..28)
        buf[7] = b'1';
        buf.drain(24..28);
        let (v1, _) = DevCheckpoint::read_from(&mut &buf[..]).unwrap();
        assert_eq!(v1.lin[0].0[..48], cp.lin[0].0[48..]); // len 5 is odd: half 1 is live
        assert_eq!(v1.lin[0].0[48..], cp.lin[0].0[48..]);
    }

    #[test]
    fn indexer_state_round_trips_and_stays_f32() {
        let mut cp = sample(9);
        cp.idx = vec![(rnd(4 * 128, 60), rnd(2 * 128, 61)), (Vec::new(), Vec::new())];
        for enc in [KvEnc::F32, KvEnc::Q8] {
            let (b, _) = round_trip(&cp, enc);
            assert_eq!(b.idx.len(), 2);
            let bits = |v: &Vec<f32>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!((bits(&cp.idx[0].0), bits(&cp.idx[0].1)), (bits(&b.idx[0].0), bits(&b.idx[0].1)));
            assert!(b.idx[1].0.is_empty() && b.idx[1].1.is_empty());
        }
        // the current block counts as fixed state, the pooled keys as growing state
        let (fixed0, grow0) = sample(9).bytes_split();
        let (fixed, grow) = cp.bytes_split();
        assert_eq!((fixed - fixed0, grow - grow0), (4 * 4 * 128, 4 * 2 * 128));
    }

    #[test]
    fn head_blocks_transpose_in_place() {
        // two heads of 3 x 3
        let mut s: Vec<f32> = (0..18).map(|v| v as f32).collect();
        let orig = s.clone();
        transpose_heads(&mut s, 2, 3);
        assert_eq!(s, [0., 3., 6., 1., 4., 7., 2., 5., 8., 9., 12., 15., 10., 13., 16., 11., 14., 17.]);
        transpose_heads(&mut s, 2, 3);
        assert_eq!(s, orig);
    }

    #[test]
    fn foreign_and_cut_files_are_refused() {
        assert!(DevCheckpoint::read_from(&mut &b"GGUF\0\0\0\0rest"[..]).is_err());
        let mut buf = Vec::new();
        sample(4).write_to(&mut buf, KvEnc::F16).unwrap();
        buf.truncate(buf.len() - 9);
        assert!(DevCheckpoint::read_from(&mut &buf[..]).is_err());
        assert!(KvEnc::Q8.encoded_len(33).is_err());
        assert!(KvEnc::parse("q4").is_err());
    }
}
