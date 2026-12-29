//! The cards as an [`Engine`]: the big matrix products of the `nemochonk` trunk on one or more cards (CubeCL), the routed
//! experts in tiers. The kernels: for the Q8_0 matrices `lb_q4_gpu::q8mv` (tuned on a P100) or the generic `lb_q4_gpu::iq`,
//! whichever the card's profile names (`LB_Q8MV_LANES`, 0 = generic); for the MXFP4 experts `lb_q4_gpu::mxmv`
//! (`LB_MXMV_LANES_SHORT` / `_LONG` for rows of up to 1024 values / longer). Everything between the products stays on the
//! host, and so does the state of a sequence.
//!
//! Two ways of running, the same numbers:
//! * a layer in ONE trip to its card (`Engine::token`, the default): the card chains the mixer's output product, the read of the
//!   streams after that write (`nanochonk_ops::affine_norm`: the read is linear in the updates the card has just made), the
//!   feed-forward with its activation, the routed experts with their weighted sum, and the products of the NEXT layer's mixer
//!   on its input; the host gets back the two updates and those products. Between trips the processor does, side by side, the
//!   mixer's own step (delta-net state or attention, `fast::host`) and the router with the experts no card holds. A layer and
//!   its experts live on one card (`tiers::plan_at`); a token is one trip a layer plus one a card;
//! * product by product (`Engine::group` and `Engine::moe`, `Knobs::chain` off): the pass of `model.rs` with only the products
//!   on the cards, about 145 trips a token. Kept as the plain form to compare with.
//!
//! The tiers of the routed experts (`tiers.rs` decides, most picked first):
//! 1. on a card, in a bank a layer and card: the picked ones of a token run as one routed launch (`MxMat::multi`);
//! 2. in RAM, a copy of their own: the processor does them while the cards work;
//! 3. in the weight file (on c4: the Optane copy): computed straight from the mapped file, so what the page cache holds costs
//!    no copy and the rest is read by the kernel when touched. With `direct` (past the page cache: what the disk itself
//!    gives) or `disk_dir` (the same file names in another folder: the SSD copy) an expert is read with `pread` first.
//!
//! Numbers: the same as the processor path with llama.cpp's rounding off, up to the order of f32 sums in the kernels.

use crate::engine::Engine;
use crate::fast::host;
use crate::fast::kern::{self, Simd};
use crate::math::DeltaGeom;
use crate::model::State;
use crate::tiers::{self, Counts, Place, Plan, Served};
use crate::weights::{sub, FfnW, Layer, MixerW, Moe, Port};
use crate::{math, prof, Model};
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::mxmv::MxMat;
use lb_q4_gpu::nanochonk_ops::{self as ops, DeltaNet, DeltaShape, Terms};
use lb_q4_gpu::q8mv::Q8Mat;
use lb_q4_gpu::{Gpu, Handle};
use rayon::prelude::*;
use std::collections::HashMap;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

type R<T> = Result<T, String>;

/// Most routed experts of one token on one card.
const MAX_K: usize = 16;

/// The knobs of a run.
#[derive(Clone, Debug)]
pub struct Knobs {
    /// What each card may hold in all (dense matrices and experts), MB. One entry a card.
    pub card_mb: Vec<usize>,
    /// What the RAM tier may hold, MB.
    pub ram_mb: usize,
    /// Put the dense matrices on the cards (first card first). Off: only experts go on cards.
    pub dense: bool,
    /// Read the file tier from the files of the same names in this folder instead of the model's own.
    pub disk_dir: Option<PathBuf>,
    /// Read the file tier past the page cache (O_DIRECT): what the disk itself gives.
    pub direct: bool,
    /// A layer in one trip to its card. Off: product by product.
    pub chain: bool,
    /// The first layer of the second and every further card; empty: layers are shared out by the cards' budgets.
    pub split: Vec<usize>,
    /// The delta-net layers' own step and state on the cards (needs `chain`). Off: on the processor, state in `State`.
    pub delta_on_card: bool,
}

/// What the cards and tiers hold after loading.
#[derive(Clone, Debug, Default)]
pub struct Loaded {
    pub dense_bytes: Vec<usize>,
    pub expert_bytes: Vec<usize>,
    pub experts_on_card: Vec<usize>,
    pub experts_in_ram: usize,
    pub experts_on_disk: usize,
    pub ram_bytes: usize,
    pub load_s: f64,
    /// the first layer of each card
    pub first_layer: Vec<usize>,
    pub chain: bool,
    pub delta_on_card: bool,
}

/// What a run did, shared with whoever started it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub served: Served,
    /// trips to a card (a read that waits for the products before it), and the seconds spent waiting in them
    pub trips: u64,
    pub trip_s: f64,
    /// seconds the processor spent on experts of the RAM and file tiers
    pub cpu_expert_s: f64,
}

struct Bank {
    up: MxMat,
    down: MxMat,
}

/// A dense matrix on a card, under the kernel the card's profile picked.
enum Dense {
    Iq(IqMat),
    Q8(Q8Mat),
}

impl Dense {
    fn rows(&self) -> usize {
        match self {
            Dense::Iq(m) => m.rows,
            Dense::Q8(m) => m.rows,
        }
    }
    /// Rows `r0 .. r0 + rows` as a matrix of their own, the same memory.
    fn view(&self, r0: usize, rows: usize) -> Dense {
        match self {
            Dense::Iq(m) => Dense::Iq(IqMat { rows, w_off: m.w_off + r0 * m.row_bytes, ..m.clone() }),
            Dense::Q8(m) => Dense::Q8(m.view(r0, rows)),
        }
    }
}

/// Matrices of a layer that meet the same input and are stored as one, so that they are one launch: the mixer's products on the
/// layer's input, and the router with the narrowing to the latent.
const GROUP: u8 = 0;
const ROUTER: u8 = 1;

/// The kernel choices of one card: its profile, the environment on top (`lb-card-profile`).
#[derive(Clone, Copy, Debug)]
pub struct Tune {
    /// units a row in `q8mv`; 0 = the generic `iq::qmv`
    pub q8_lanes: usize,
    /// units a row in `mxmv` for rows of up to 1024 values, and for longer ones
    pub mx_short: usize,
    pub mx_long: usize,
    /// `mxmv`'s form that reads a code as a float's bits (CUDA only)
    pub mx_sub: bool,
}

impl Tune {
    pub fn of(g: &Gpu) -> Self {
        let n = |name: &str, d: usize| g.knob(name).and_then(|v| v.parse().ok()).unwrap_or(d);
        // not measured on a card of this kind: q8mv's own default on CUDA (found on a P100), the generic kernel elsewhere
        let q8 = n("LB_Q8MV_LANES", if g.is_cuda() { lb_q4_gpu::q8mv::LANES } else { 0 });
        Tune { q8_lanes: q8, mx_short: n("LB_MXMV_LANES_SHORT", lb_q4_gpu::mxmv::LANES), mx_long: n("LB_MXMV_LANES_LONG", lb_q4_gpu::mxmv::LANES), mx_sub: g.is_cuda() && n("LB_MXMV_SUB", 0) != 0 }
    }
    fn mx(&self, m: &MxMat, nk: usize) -> usize {
        let want = if m.cols <= 1024 { self.mx_short } else { self.mx_long };
        // the nearest lane count the rows fill
        (0..8).map(|s| want.max(1).next_power_of_two() << s).find(|&l| m.lanes_ok(l, nk)).unwrap_or(128)
    }
}

struct Card {
    gpu: Gpu,
    tune: Tune,
    tab: Handle,
    /// input buffers by their length in floats
    inputs: HashMap<usize, Handle>,
    ids: Handle,
    zero: Handle,
    /// the picked experts' activations for the `down` launch, `MAX_K * ff` floats (by `ff`)
    hbuf: HashMap<usize, Handle>,
    /// key = address of the matrix's bytes in the mapped file
    dense: HashMap<usize, Dense>,
    /// (layer, `GROUP` or `ROUTER`) -> the matrices as one; each is in `dense` too, as a view
    stacks: HashMap<(usize, u8), Dense>,
    /// the delta-net layers this card runs itself, with the state of the sequence being read
    nets: HashMap<usize, DeltaNet>,
    banks: HashMap<usize, Bank>,
    bufs: Bufs,
}

/// A card's own buffers for the layers it runs in one trip. `out` is what the host reads: the mixer's update at 0, the
/// feed-forward's (shared expert or plain) at `n`, the widened routed experts at `2n`, the next mixer's products from `3n`,
/// the next layer's router scores at `r_at` and its narrow input at `nar_at` (the card reads that one itself a trip later).
struct Bufs {
    r_at: usize,
    nar_at: usize,
    /// a delta-net layer's convolved q, k and v, and its output before the output product
    mx: Handle,
    mx_len: usize,
    y: Handle,
    y_len: usize,
    /// the next layer's router input
    rt: Handle,
    /// what the host sends with a trip
    hin: Handle,
    hin_len: usize,
    out: Handle,
    out_len: usize,
    /// the feed-forward's input
    cur: Handle,
    /// the feed-forward's hidden values
    h: Handle,
    h_len: usize,
    /// the routed experts' hidden values and outputs, `MAX_K` of each
    hx: Handle,
    hx_len: usize,
    ys: Handle,
    ys_len: usize,
    /// the routed experts' normed sum in the latent
    lat: Handle,
    /// the next layer's input (or the head's)
    nxt: Handle,
    logits: Handle,
}

impl Card {
    fn input(&mut self, n: usize) -> Handle {
        let g = &self.gpu;
        self.inputs.entry(n).or_insert_with(|| g.upload_f32(&vec![0f32; n])).clone()
    }
    fn h(&mut self, ff: usize) -> Handle {
        let g = &self.gpu;
        self.hbuf.entry(ff).or_insert_with(|| g.upload_f32(&vec![0f32; MAX_K * ff])).clone()
    }
    /// Launch `out = W . x` for the dense matrix under `k`; `x` holds `n` floats.
    fn mv(&self, k: usize, x: &Handle, n: usize) -> (Handle, usize) {
        let rows = self.dense[&k].rows();
        let o = self.gpu.scratch(rows * 4);
        self.mv_at(k, x, n, 0, &o, rows, 0);
        (o, rows)
    }
    /// Launch `out[o_off ..] = W . x[x_off ..]`; `x_len` and `out_len` are the buffers' lengths in floats. Returns the rows.
    #[allow(clippy::too_many_arguments)]
    fn mv_at(&self, k: usize, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) -> usize {
        match &self.dense[&k] {
            Dense::Iq(m) => iq::qmv(&self.gpu, &self.tab, m, x, x_len, x_off, out, out_len, o_off),
            Dense::Q8(m) => m.go(&self.gpu, x, x_len, (x_off, 0, 1), out, out_len, (o_off, 0), 1, &self.zero, 2, self.tune.q8_lanes),
        }
        self.dense[&k].rows()
    }
    /// The matrices `ws` of layer `il` on one input, outputs one after the other from `o_off`: one launch when they are stored as
    /// one, else one each. Returns the rows written.
    #[allow(clippy::too_many_arguments)]
    fn mv_many(&self, il: usize, kind: u8, ws: &[&QuantMat<'_>], x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) -> usize {
        match self.stacks.get(&(il, kind)) {
            Some(Dense::Iq(m)) => {
                iq::qmv(&self.gpu, &self.tab, m, x, x_len, x_off, out, out_len, o_off);
                m.rows
            }
            Some(Dense::Q8(m)) => {
                m.go(&self.gpu, x, x_len, (x_off, 0, 1), out, out_len, (o_off, 0), 1, &self.zero, 2, self.tune.q8_lanes);
                m.rows
            }
            None => ws.iter().fold(0, |at, w| at + self.mv_at(key(w), x, x_len, x_off, out, out_len, o_off + at)),
        }
    }
}

/// One shard of the weight file for the file tier.
struct Shard {
    base: usize,
    len: usize,
    file: std::fs::File,
}

/// What the processor needs between trips: the two halves of a layer's processor work read it side by side.
struct HostSide {
    simd: Simd,
    plan: Plan,
    /// (layer, expert) -> (up bytes, down bytes)
    ram: HashMap<(usize, usize), (Vec<u8>, Vec<u8>)>,
    shards: Vec<Shard>,
    direct: bool,
    /// The file tier computes straight from the mapped file (what is in the page cache costs no copy; the rest the kernel reads
    /// from the disk when touched). Off with `direct` or another folder: then an expert is read into memory first.
    mapped: bool,
    /// the card of each layer
    layer_card: Vec<usize>,
    /// per delta layer: the convolution's weights a tap (`host::conv_taps`)
    taps: Vec<Vec<f32>>,
}

/// What a trip brings back for the next layer: its mixer's products on its input and, for an expert layer, the router's scores
/// and the narrow input.
struct Carry {
    group: Vec<Vec<f32>>,
    router: Option<(Vec<f32>, Vec<f32>)>,
    /// the card went on through the layer's delta-net itself: the mixer's output lies in its `y`
    mixed: bool,
}

/// What the processor prepared of a layer's routed experts before the layer's trip.
struct MoePre {
    /// the picked experts on the layer's card: their slots in its bank and their weights
    slots: Vec<u32>,
    w_hot: Vec<f32>,
    /// the weighted sum of the picked experts no card holds
    cold_sum: Vec<f32>,
    served: Served,
    cpu_s: f64,
}

/// The delta-net layers' state of one sequence, fetched from the cards: (layer, convolution window, heads' states).
type Fetched = Vec<(usize, Vec<f32>, Vec<f32>)>;

pub struct DevEngine {
    cards: Vec<Card>,
    host: HostSide,
    chain: bool,
    /// Which sequence's delta-net state the cards hold (`State::card`; 0: none), the last number given out, whether some `State`
    /// holds a copy of it, and the states of sequences that had to make room before anyone fetched them.
    owner: u64,
    stamp: u64,
    owner_saved: bool,
    stash: Vec<(u64, Fetched)>,
    delta_on_card: bool,
    latent: usize,
    stats: Arc<Mutex<Stats>>,
}

fn key(w: &QuantMat<'_>) -> usize {
    w.bytes.as_ptr() as usize
}

/// The products of a layer's mixer on the layer's input, in the order the host gets them back.
fn group_ws<'m, 'a>(l: &'m Layer<'a>) -> Vec<&'m QuantMat<'a>> {
    match &l.mixer {
        MixerW::Delta(d) => vec![&d.wq, &d.wk, &d.wv, &d.beta, &d.alpha, &d.wg],
        MixerW::Attn(a) => vec![&a.wq, &a.wk, &a.wv],
    }
}

/// The router and the narrowing to the latent of an expert layer: both meet the streams as they were before the mixer wrote.
fn router_ws<'m, 'a>(l: &'m Layer<'a>) -> Vec<&'m QuantMat<'a>> {
    match &l.ffn {
        FfnW::Moe { moe, .. } => vec![&moe.gate_inp, &moe.latent_down],
        _ => Vec::new(),
    }
}

/// The mixer's output product.
fn wo_of<'m, 'a>(l: &'m Layer<'a>) -> &'m QuantMat<'a> {
    match &l.mixer {
        MixerW::Delta(d) => &d.wo,
        MixerW::Attn(a) => &a.wo,
    }
}

/// The feed-forward's port and the norm of its read.
fn ffn_port<'m>(l: &'m Layer<'_>) -> Option<(&'m Port, &'m [f32])> {
    match &l.ffn {
        FfnW::None => None,
        FfnW::Dense { norm, port, .. } => Some((port, norm)),
        FfnW::Moe { norm, port, .. } => Some((port, norm)),
    }
}

/// The dense matrices of one layer in running order (the small ones of the indexer stay on the processor).
pub fn dense_of_layer<'m, 'a>(l: &'m Layer<'a>) -> Vec<&'m QuantMat<'a>> {
    let mut v = group_ws(l);
    v.extend(router_ws(l));
    v.push(wo_of(l));
    match &l.ffn {
        FfnW::None => {}
        FfnW::Dense { up, down, .. } => v.extend([up, down]),
        FfnW::Moe { moe, .. } => v.extend([&moe.up_shexp, &moe.down_shexp, &moe.latent_up]),
    }
    v
}

/// The dense matrices of the model in running order, each once; the head last.
pub fn dense_list<'m, 'a>(m: &'m Model<'a>) -> Vec<&'m QuantMat<'a>> {
    let mut v: Vec<&QuantMat<'a>> = m.w.layers.iter().flat_map(|l| dense_of_layer(l)).collect();
    v.push(&m.w.output);
    v
}

/// The expert layers and the bytes of one routed expert (its `up` and its `down`).
pub fn expert_layers(m: &Model<'_>) -> (Vec<usize>, usize) {
    let mut layers = Vec::new();
    let mut bytes = 0usize;
    for (il, l) in m.w.layers.iter().enumerate() {
        if let FfnW::Moe { moe, .. } = &l.ffn {
            layers.push(il);
            bytes = (moe.up_exps.bytes.len() + moe.down_exps.bytes.len()) / m.cfg.n_expert;
        }
    }
    (layers, bytes)
}

/// `out[r] = W[r] . x` on the processor.
fn cpu_mv(w: &QuantMat<'_>, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; w.rows];
    out.par_iter_mut().enumerate().for_each(|(r, o)| *o = w.dot(r, x));
    out
}

impl DevEngine {
    /// Put the model on the cards and into the tiers. `counts`: how often each expert was picked (empty: layer and expert
    /// order). Returns the engine, what went where, and the counters it will fill.
    pub fn load(m: &Model<'_>, g: &GgufSet, gpus: Vec<Gpu>, k: &Knobs, counts: &Counts) -> R<(Self, Loaded, Arc<Mutex<Stats>>)> {
        if gpus.len() != k.card_mb.len() {
            return Err(format!("{} cards, {} card budgets", gpus.len(), k.card_mb.len()));
        }
        if m.round {
            return Err("the cards do exact f32 products: load the model with llama.cpp's rounding off".into());
        }
        let t0 = Instant::now();
        let c = &m.cfg;
        let mut loaded = Loaded { dense_bytes: vec![0; gpus.len()], expert_bytes: vec![0; gpus.len()], ..Loaded::default() };
        let (n, lat, nl) = (c.n_embd, c.latent, c.n_layer);
        // the buffers of a one-trip layer: sized by the largest of each kind in this model
        let max_y = m.w.layers.iter().map(|l| wo_of(l).cols).max().unwrap_or(n);
        let max_g = m.w.layers.iter().map(|l| group_ws(l).iter().map(|w| w.rows).sum::<usize>()).max().unwrap_or(0);
        let max_ff = m.w.layers.iter().map(|l| match &l.ffn { FfnW::None => 0, FfnW::Dense { up, .. } => up.rows, FfnW::Moe { moe, .. } => moe.up_shexp.rows }).max().unwrap_or(0).max(1);
        let exp_ff = m.w.layers.iter().filter_map(|l| if let FfnW::Moe { moe, .. } = &l.ffn { Some(moe.ff) } else { None }).max().unwrap_or(1);
        let (r_at, nar_at) = (3 * n + max_g, 3 * n + max_g + c.n_expert);
        let shape = DeltaShape { heads: c.groups, d: c.d_state, v: c.d_value, r: c.updates, kd: c.d_conv, decay_min: c.decay_min, eps: c.eps };
        let delta_on_card = k.delta_on_card && k.chain && k.dense;
        let (hin_len, out_len) = (max_y.max(2 * n) + 6 * n + 2 * lat + MAX_K, nar_at + lat);
        let mut cards: Vec<Card> = gpus
            .into_iter()
            .map(|gpu| {
                let (tab, ids, zero) = (iq::tables(&gpu), gpu.upload_u32(vec![0u32; 2 * MAX_K]), gpu.upload_u32(vec![0u32; 2]));
                let z = |len: usize| gpu.upload_f32(&vec![0f32; len]);
                let bufs = Bufs { r_at, nar_at, mx: z(shape.channels()), mx_len: shape.channels(), y: z(shape.heads * shape.v), y_len: shape.heads * shape.v, rt: z(n), hin: z(hin_len), hin_len, out: z(out_len), out_len, cur: z(n), h: z(max_ff), h_len: max_ff, hx: z(MAX_K * exp_ff), hx_len: MAX_K * exp_ff, ys: z(MAX_K * lat), ys_len: MAX_K * lat, lat: z(lat), nxt: z(n), logits: z(c.n_vocab) };
                Card { tune: Tune::of(&gpu), gpu, tab, inputs: HashMap::new(), ids, zero, hbuf: HashMap::new(), dense: HashMap::new(), stacks: HashMap::new(), nets: HashMap::new(), banks: HashMap::new(), bufs }
            })
            .collect();
        let budget: Vec<usize> = k.card_mb.iter().map(|mb| mb << 20).collect();
        // 0. which card runs which layer: runs of layers, by `split` or in proportion to the budgets
        let mut first = vec![0usize];
        if !k.split.is_empty() {
            if k.split.len() + 1 != cards.len() || k.split.windows(2).any(|w| w[0] >= w[1]) || k.split.iter().any(|&f| f == 0 || f >= nl) {
                return Err(format!("split {:?}: one rising first layer (1 to {}) for each card after the first", k.split, nl - 1));
            }
            first.extend(&k.split);
        } else {
            let total: usize = budget.iter().sum();
            let mut acc = 0usize;
            for b in &budget[..budget.len() - 1] {
                acc += b;
                first.push(((nl as f64 * acc as f64 / total.max(1) as f64).round() as usize).clamp(first[first.len() - 1] + 1, nl - 1));
            }
        }
        let layer_card: Vec<usize> = (0..nl).map(|il| first.iter().rposition(|&f| f <= il).unwrap()).collect();
        loaded.first_layer = first;
        // 1. the dense matrices: a layer's on the layer's card, the head on the last layer's
        if k.dense {
            for (il, l) in m.w.layers.iter().enumerate() {
                let ci = layer_card[il];
                // matrices that meet one input become one matrix (one launch), each still reachable as a view of its rows
                for (kind, ws) in [(GROUP, group_ws(l)), (ROUTER, router_ws(l))] {
                    let same = ws.len() > 1 && ws.iter().all(|w| w.ty == ws[0].ty && w.cols == ws[0].cols) && !ws.iter().any(|w| cards[ci].dense.contains_key(&key(w)));
                    if !same {
                        continue;
                    }
                    let bytes: Vec<u8> = ws.iter().flat_map(|w| w.bytes.iter().copied()).collect();
                    let rows: usize = ws.iter().map(|w| w.rows).sum();
                    if loaded.dense_bytes[ci] + bytes.len() > budget[ci] {
                        return Err(format!("card {ci}: its {} MB do not hold the dense matrices of its layers (layer {il})", budget[ci] >> 20));
                    }
                    let card = &mut cards[ci];
                    let all = QuantMat::new(ws[0].ty, rows, ws[0].cols, &bytes);
                    let mat = if card.tune.q8_lanes > 0 && all.ty == lb_gguf::GgmlType::Q8_0 && all.cols % 32 == 0 { Dense::Q8(Q8Mat::upload(&card.gpu, &all, 1)?) } else { Dense::Iq(IqMat::upload(&card.gpu, all.ty, all.rows, all.cols, all.bytes)?) };
                    let mut r0 = 0;
                    for w in &ws {
                        card.dense.insert(key(w), mat.view(r0, w.rows));
                        r0 += w.rows;
                    }
                    card.stacks.insert((il, kind), mat);
                    loaded.dense_bytes[ci] += bytes.len();
                }
                let mut put = |w: &QuantMat<'_>, what: &str| -> R<()> {
                    let card = &mut cards[ci];
                    if card.dense.contains_key(&key(w)) {
                        return Ok(());
                    }
                    if loaded.dense_bytes[ci] + w.bytes.len() > budget[ci] {
                        return Err(format!("card {ci}: its {} MB do not hold the dense matrices of its layers ({what})", budget[ci] >> 20));
                    }
                    let mat = if card.tune.q8_lanes > 0 && w.ty == lb_gguf::GgmlType::Q8_0 && w.cols % 32 == 0 { Dense::Q8(Q8Mat::upload(&card.gpu, w, 1)?) } else { Dense::Iq(IqMat::upload(&card.gpu, w.ty, w.rows, w.cols, w.bytes)?) };
                    card.dense.insert(key(w), mat);
                    loaded.dense_bytes[ci] += w.bytes.len();
                    Ok(())
                };
                for w in dense_of_layer(l) {
                    put(w, &format!("layer {il}"))?;
                }
                if il + 1 == nl {
                    put(&m.w.output, "the head")?;
                }
            }
            for (ci, card) in cards.iter().enumerate() {
                card.gpu.sync().map_err(|e| format!("card {ci} after the dense matrices: {e}"))?;
            }
        }
        // 2. the experts: a layer's on the layer's card with what is left of its budget, then RAM, then the file
        let (layers, expert_bytes) = expert_layers(m);
        let left: Vec<usize> = (0..cards.len()).map(|i| budget[i].saturating_sub(loaded.dense_bytes[i])).collect();
        let home: HashMap<usize, usize> = layers.iter().map(|&il| (il, layer_card[il])).collect();
        let plan = tiers::plan_at(&layers, c.n_expert, expert_bytes, &left, k.ram_mb << 20, counts, &home);
        let mut ram = HashMap::new();
        for &il in &layers {
            let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { unreachable!() };
            let ff = moe.ff;
            for (ci, card) in cards.iter_mut().enumerate() {
                let es = tiers::bank(&plan, il, ci);
                if es.is_empty() {
                    continue;
                }
                let ups: Vec<&[u8]> = es.iter().map(|&e| sub(&moe.up_exps, e * ff, ff).bytes).collect();
                let downs: Vec<&[u8]> = es.iter().map(|&e| sub(&moe.down_exps, e * lat, lat).bytes).collect();
                if moe.up_exps.ty != lb_gguf::GgmlType::MXFP4 || moe.down_exps.ty != lb_gguf::GgmlType::MXFP4 {
                    return Err(format!("layer {il}: no card kernel for expert type {}", moe.up_exps.ty.name()));
                }
                let bank = Bank { up: MxMat::upload_parts(&card.gpu, ff, lat, &ups)?, down: MxMat::upload_parts(&card.gpu, lat, ff, &downs)? };
                card.banks.insert(il, bank);
                loaded.expert_bytes[ci] += es.len() * expert_bytes;
                card.gpu.sync().map_err(|e| format!("card {ci}, experts of layer {il}: {e}"))?;
            }
            for (e, p) in plan.place[&il].iter().enumerate() {
                if *p == Place::Ram {
                    ram.insert((il, e), (sub(&moe.up_exps, e * ff, ff).bytes.to_vec(), sub(&moe.down_exps, e * lat, lat).bytes.to_vec()));
                    loaded.ram_bytes += expert_bytes;
                }
            }
        }
        loaded.experts_on_card = plan.on_card.clone();
        loaded.experts_in_ram = plan.in_ram;
        loaded.experts_on_disk = plan.on_disk;
        // 3. the file tier: the shards of the weight file, opened for reading at an offset
        let mut shards = Vec::new();
        for (sh, path) in g.shards.iter().zip(&g.paths) {
            let path = match &k.disk_dir {
                Some(dir) => dir.join(path.file_name().ok_or("a shard without a file name")?),
                None => path.clone(),
            };
            let mut o = std::fs::OpenOptions::new();
            o.read(true);
            if k.direct {
                o.custom_flags(0o40000); // O_DIRECT on Linux x86-64
            }
            let file = o.open(&path).map_err(|e| format!("file tier, {}: {e}", path.display()))?;
            let len = file.metadata().map_err(|e| e.to_string())?.len() as usize;
            if len != sh.mapping().len() {
                return Err(format!("file tier, {}: {len} bytes, the model's own file has {}", path.display(), sh.mapping().len()));
            }
            shards.push(Shard { base: sh.mapping().as_ptr() as usize, len, file });
        }
        let taps: Vec<Vec<f32>> = m.w.layers.iter().map(|l| if let MixerW::Delta(d) = &l.mixer { host::conv_taps(&d.conv, c.d_conv) } else { Vec::new() }).collect();
        if delta_on_card {
            for (il, l) in m.w.layers.iter().enumerate() {
                let MixerW::Delta(d) = &l.mixer else { continue };
                // the card reads q, k, v, beta, alpha and the gate where the layer's products on its input lie, one after the other
                let ws = group_ws(l);
                if ws.iter().map(|w| w.rows).sum::<usize>() != shape.group_len() || ws[0].rows != shape.heads * shape.d {
                    return Err(format!("layer {il}: its products do not have the delta-net's sizes ({shape:?})"));
                }
                let card = &mut cards[layer_card[il]];
                let net = DeltaNet::new(&card.gpu, shape, &taps[il], &d.dt_b, &d.a, &d.norm)?;
                card.nets.insert(il, net);
            }
        }
        loaded.load_s = t0.elapsed().as_secs_f64();
        loaded.chain = k.chain && k.dense;
        loaded.delta_on_card = delta_on_card;
        let stats = Arc::new(Mutex::new(Stats::default()));
        let host = HostSide { simd: kern::simd(), plan, ram, shards, direct: k.direct, mapped: !k.direct && k.disk_dir.is_none(), layer_card, taps };
        Ok((DevEngine { cards, host, chain: loaded.chain, owner: 0, stamp: 0, owner_saved: false, stash: Vec::new(), delta_on_card, latent: lat, stats: stats.clone() }, loaded, stats))
    }

    /// One expert on the processor from the bytes of its two matrices.
    fn cpu_expert(m: &Moe<'_>, latent: usize, up: &[u8], down: &[u8], narrow: &[f32], clamp: f32) -> Vec<f32> {
        let mut h = cpu_mv(&QuantMat::new(m.up_exps.ty, m.ff, latent, up), narrow);
        math::relu_sqr(&mut h, clamp);
        cpu_mv(&QuantMat::new(m.down_exps.ty, latent, m.ff, down), &h)
    }

    /// The first products of a run of layers on one card: the host makes layer `il`'s input (and its router's) from its streams
    /// and gets the products back.
    fn group_trip(&mut self, m: &Model<'_>, il: usize, streams: &[f32]) -> R<Carry> {
        let (c, s) = (&m.cfg, self.host.simd);
        let l = &m.w.layers[il];
        let card = &self.cards[self.host.layer_card[il]];
        let (b, n) = (&card.bufs, c.n_embd);
        let ta = prof::span(prof::ALGEBRA);
        let mut hin = host::read(s, streams, &l.attn_port.read, &l.attn_norm, c.eps);
        let moe = if let FfnW::Moe { moe, .. } = &l.ffn { Some(moe) } else { None };
        if let Some(moe) = moe {
            hin.extend(host::read(s, streams, &moe.read, &moe.pre_exp_norm, c.eps));
        }
        hin.resize(b.hin_len, 0.0);
        drop(ta);
        let t0 = Instant::now();
        let tq = prof::span(prof::QUEUE);
        card.gpu.write_f32(&b.hin, &hin);
        let ws = group_ws(l);
        let mut read_len = 3 * n + card.mv_many(il, GROUP, &ws, &b.hin, b.hin_len, 0, &b.out, b.out_len, 3 * n);
        let net = card.nets.get(&il);
        if let Some(net) = net {
            net.step(&card.gpu, &b.out, b.out_len, 3 * n, &b.mx, b.mx_len, &b.y, b.y_len);
        }
        if moe.is_some() {
            card.mv_many(il, ROUTER, &router_ws(l), &b.hin, b.hin_len, n, &b.out, b.out_len, b.r_at);
            read_len = b.out_len;
        }
        drop(tq);
        let tw = prof::span(prof::WAIT);
        let out = card.gpu.read_all(vec![(b.out.clone(), read_len)])?.remove(0);
        drop(tw);
        let mut st = self.stats.lock().unwrap();
        st.trips += 1;
        st.trip_s += t0.elapsed().as_secs_f64();
        Ok(Carry { group: if net.is_some() { Vec::new() } else { split_rows(&out[3 * n..], &ws) }, router: moe.map(|_| (out[b.r_at..b.nar_at].to_vec(), out[b.nar_at..].to_vec())), mixed: net.is_some() })
    }

    /// Layer `il` in one trip to its card, after the processor made `y` (the mixer's output before its product; `None`: the card
    /// made it itself and holds it) and `pre` (the routed experts' preparation): moves `streams` on to the layer's end. With `next_here` the card goes on to the next
    /// layer's products on its input and they come back; with `head` it goes on to the logits.
    #[allow(clippy::too_many_arguments)]
    fn layer_trip(&mut self, m: &Model<'_>, il: usize, y: Option<&[f32]>, streams: &mut Vec<f32>, pre: Option<&MoePre>, next_here: bool, head: bool) -> R<(Carry, Option<Vec<f32>>)> {
        let c = &m.cfg;
        let (s, n, ns, lat, eps) = (self.host.simd, c.n_embd, c.n_stream, c.latent, c.eps);
        let l = &m.w.layers[il];
        let card = &self.cards[self.host.layer_card[il]];
        let (g, b) = (&card.gpu, &card.bufs);
        let (u_at, f_at, wide_at, g_at) = (0usize, n, 2 * n, 3 * n);
        let ta = prof::span(prof::ALGEBRA);
        // ---- what the host sends: every read below is `base + coefficients * updates`, the bases from the streams it has
        let pa = &l.attn_port;
        let ms = host::mixed(s, streams, &pa.mix, ns); // the streams after the mixer's write, less the update
        let dot = |a: &[f32], bb: &[f32]| a.iter().zip(bb).map(|(x, y)| x * y).sum::<f32>();
        let mut hin: Vec<f32> = Vec::with_capacity(b.hin_len);
        let mut push = |v: &[f32]| {
            let o = hin.len();
            hin.extend_from_slice(v);
            o
        };
        let y_at = y.map(&mut push);
        let ffn = ffn_port(l);
        // the feed-forward's read
        let (mut fb_at, mut fn_at, mut c_fu) = (0, 0, 0f32);
        if let Some((pf, norm)) = ffn {
            fb_at = push(&host::combo(s, &ms, &pf.read));
            fn_at = push(norm);
            c_fu = dot(&pf.read, &pa.write);
        }
        // the routed experts
        let moe = if let FfnW::Moe { moe, .. } = &l.ffn { Some(moe) } else { None };
        let (mut cs_at, mut rn_at, mut wt_at, mut n_hot) = (0, 0, 0, 0);
        if let Some(moe) = moe {
            let p = pre.ok_or("an expert layer without its preparation")?;
            n_hot = p.slots.len();
            cs_at = push(&p.cold_sum);
            rn_at = push(&moe.routed_norm);
            let mut wt = p.w_hot.clone();
            wt.resize(MAX_K, 0.0);
            wt_at = push(&wt);
        }
        // a read after this layer (weights `rn` a stream): its base, and what the mixer's and the feed-forward's updates weigh
        let after = |rn: &[f32]| -> (Vec<f32>, Terms) {
            let (base, c_u, c_f) = match ffn {
                None => (host::combo(s, &ms, rn), dot(rn, &pa.write), 0f32),
                Some((pf, _)) => {
                    // through the feed-forward's write: stream t of `ms` weighs sum_i rn[i] * mix[i][t]
                    let beta: Vec<f32> = (0..ns).map(|t| (0..ns).map(|i| rn[i] * pf.mix[i * ns + t]).sum()).collect();
                    (host::combo(s, &ms, &beta), dot(&beta, &pa.write), dot(rn, &pf.write))
                }
            };
            (base, Terms { off: [u_at, f_at, wide_at], coef: [c_u, c_f, if moe.is_some() { c_f } else { 0.0 }] })
        };
        // the next layer's mixer input, or the head's; and the next layer's router input
        let next = next_here.then(|| &m.w.layers[il + 1]);
        let follow: Option<(&[f32], &[f32])> = match next {
            Some(nx) => Some((&nx.attn_port.read, &nx.attn_norm)),
            None if head => Some((&m.w.head_read, &m.w.output_norm)),
            None => None,
        };
        let next_moe = next.and_then(|nx| if let FfnW::Moe { moe, .. } = &nx.ffn { Some(moe) } else { None });
        let (mut nb_at, mut nn_at, mut terms) = (0, 0, Terms::default());
        if let Some((rn, norm)) = follow {
            let (base, t) = after(rn);
            nb_at = push(&base);
            nn_at = push(norm);
            terms = t;
        }
        let (mut rb_at, mut rnorm_at, mut rterms) = (0, 0, Terms::default());
        if let Some(nm) = next_moe {
            let (base, t) = after(&nm.read);
            rb_at = push(&base);
            rnorm_at = push(&nm.pre_exp_norm);
            rterms = t;
        }
        if hin.len() > b.hin_len {
            return Err(format!("layer {il}: {} floats to send, the buffer holds {}", hin.len(), b.hin_len));
        }
        hin.resize(b.hin_len, 0.0);
        drop(ta);
        // ---- the trip
        let t0 = Instant::now();
        let tq = prof::span(prof::QUEUE);
        g.write_f32(&b.hin, &hin);
        match y_at {
            Some(at) => card.mv_at(key(wo_of(l)), &b.hin, b.hin_len, at, &b.out, b.out_len, u_at),
            None => card.mv_at(key(wo_of(l)), &b.y, b.y_len, 0, &b.out, b.out_len, u_at),
        };
        if ffn.is_some() {
            ops::affine_norm(g, &b.hin, b.hin_len, (fb_at, fn_at), &b.out, b.out_len, &Terms { off: [u_at, 0, 0], coef: [c_fu, 0.0, 0.0] }, &b.cur, n, 0, n, eps);
            let (up, down) = match &l.ffn {
                FfnW::Dense { up, down, .. } => (up, down),
                FfnW::Moe { moe, .. } => (&moe.up_shexp, &moe.down_shexp),
                FfnW::None => unreachable!(),
            };
            let ff = card.mv_at(key(up), &b.cur, n, 0, &b.h, b.h_len, 0);
            ops::relu_sqr(g, &b.h, b.h_len, 0, ff, c.relu_clamp);
            card.mv_at(key(down), &b.h, b.h_len, 0, &b.out, b.out_len, f_at);
        }
        if let Some(moe) = moe {
            if n_hot > 0 {
                let p = pre.unwrap();
                let mut idw = vec![0u32; 2 * MAX_K];
                p.slots.iter().enumerate().for_each(|(j, &sl)| idw[2 * j] = sl);
                g.write_u32(&card.ids, &idw);
                let bank = card.banks.get(&il).ok_or_else(|| format!("layer {il}: experts planned on a card that has no bank"))?;
                let ff = moe.ff;
                // the narrow input lies in `out` since the trip before
                bank.up.go(g, &b.out, b.out_len, (b.nar_at, 0, 1), &b.hx, b.hx_len, (0, ff), n_hot, &card.ids, 2 * MAX_K, card.tune.mx(&bank.up, n_hot), card.tune.mx_sub && bank.up.sub_ok(g));
                ops::relu_sqr(g, &b.hx, b.hx_len, 0, n_hot * ff, c.relu_clamp);
                bank.down.go(g, &b.hx, b.hx_len, (0, ff, 1), &b.ys, b.ys_len, (0, lat), n_hot, &card.ids, 2 * MAX_K, card.tune.mx(&bank.down, n_hot), card.tune.mx_sub && bank.down.sub_ok(g));
            }
            ops::wsum_norm(g, &b.hin, b.hin_len, (cs_at, rn_at, wt_at), &b.ys, b.ys_len, n_hot, &b.lat, lat, eps);
            card.mv_at(key(&moe.latent_up), &b.lat, lat, 0, &b.out, b.out_len, wide_at);
        }
        let mut read_len = g_at;
        let next_ws = next.map(group_ws).unwrap_or_default();
        let next_net = if next.is_some() { card.nets.get(&(il + 1)) } else { None };
        if follow.is_some() {
            ops::affine_norm(g, &b.hin, b.hin_len, (nb_at, nn_at), &b.out, b.out_len, &terms, &b.nxt, n, 0, n, eps);
            if next.is_some() {
                read_len += card.mv_many(il + 1, GROUP, &next_ws, &b.nxt, n, 0, &b.out, b.out_len, g_at);
            }
            if let Some(net) = &next_net {
                net.step(g, &b.out, b.out_len, g_at, &b.mx, b.mx_len, &b.y, b.y_len);
                // the host has no use for these products
                read_len = g_at;
            }
            if head {
                card.mv_at(key(&m.w.output), &b.nxt, n, 0, &b.logits, c.n_vocab, 0);
            }
        }
        if next_moe.is_some() {
            ops::affine_norm(g, &b.hin, b.hin_len, (rb_at, rnorm_at), &b.out, b.out_len, &rterms, &b.rt, n, 0, n, eps);
            card.mv_many(il + 1, ROUTER, &router_ws(next.unwrap()), &b.rt, n, 0, &b.out, b.out_len, b.r_at);
            read_len = b.out_len;
        }
        let mut want = vec![(b.out.clone(), read_len)];
        if head {
            want.push((b.logits.clone(), c.n_vocab));
        }
        drop(tq);
        let tw = prof::span(prof::WAIT);
        let mut vals = g.read_all(want)?.into_iter();
        drop(tw);
        let out = vals.next().unwrap();
        let logits = vals.next();
        {
            let mut st = self.stats.lock().unwrap();
            st.trips += 1;
            st.trip_s += t0.elapsed().as_secs_f64();
        }
        // ---- the streams at the end of the layer, as the host keeps them
        let _ta = prof::span(prof::ALGEBRA);
        let mut s1 = ms;
        for t in 0..ns {
            kern::axpy(s, pa.write[t], &out[u_at..u_at + n], &mut s1[t * n..(t + 1) * n]);
        }
        if let Some((pf, _)) = ffn {
            let mut f = out[f_at..f_at + n].to_vec();
            if moe.is_some() {
                kern::axpy(s, 1.0, &out[wide_at..wide_at + n], &mut f);
            }
            host::write(s, &mut s1, &pf.mix, &pf.write, &f);
        }
        *streams = s1;
        let group = if next_net.is_some() { Vec::new() } else { split_rows(&out[g_at..], &next_ws) };
        let carry = Carry { group, router: next_moe.map(|_| (out[b.r_at..b.nar_at].to_vec(), out[b.nar_at..].to_vec())), mixed: next_net.is_some() };
        Ok((carry, logits))
    }

    /// The delta-net layers' state as the cards hold it now.
    fn fetch(&self) -> R<Fetched> {
        let mut out = Fetched::new();
        for card in &self.cards {
            let mut ils: Vec<usize> = card.nets.keys().copied().collect();
            ils.sort_unstable();
            let want = ils.iter().flat_map(|il| [(card.nets[il].conv.clone(), card.nets[il].shape.conv_len()), (card.nets[il].state.clone(), card.nets[il].shape.state_len())]).collect();
            let mut vals = card.gpu.read_all(want)?.into_iter();
            for il in ils {
                out.push((il, vals.next().unwrap(), vals.next().unwrap()));
            }
        }
        Ok(out)
    }

    /// Give the cards a sequence's delta-net state: (layer, convolution window, heads' states).
    fn put<'s>(&self, layers: impl Iterator<Item = (usize, &'s [f32], &'s [f32])>) -> R<()> {
        for (il, conv, s) in layers {
            let card = &self.cards[self.host.layer_card[il]];
            let net = card.nets.get(&il).ok_or_else(|| format!("layer {il} has no delta-net on its card"))?;
            if conv.len() != net.shape.conv_len() || s.len() != net.shape.state_len() {
                return Err(format!("layer {il}: a state of {} and {} floats, the layer's is {} and {}", conv.len(), s.len(), net.shape.conv_len(), net.shape.state_len()));
            }
            card.gpu.write_f32(&net.conv, conv);
            card.gpu.write_f32(&net.state, s);
        }
        Ok(())
    }

    /// Before a token of the sequence `st`: make the cards hold its delta-net state. Another sequence's state that nobody has
    /// fetched is kept aside first (the last two of them).
    fn claim(&mut self, st: &State) -> R<()> {
        if st.card != 0 && st.card == self.owner {
            return Ok(());
        }
        if self.owner != 0 && !self.owner_saved {
            let kept = self.fetch()?;
            self.stash.push((self.owner, kept));
            if self.stash.len() > 2 {
                self.stash.remove(0);
            }
        }
        self.owner = 0;
        if st.host_fresh {
            let ils: Vec<usize> = self.cards.iter().flat_map(|c| c.nets.keys().copied()).collect();
            self.put(ils.iter().map(|&il| (il, st.conv[il].as_slice(), st.s[il].as_slice())))
        } else if let Some(i) = self.stash.iter().position(|e| e.0 == st.card) {
            let (_, kept) = self.stash.remove(i);
            self.put(kept.iter().map(|(il, c, s)| (*il, c.as_slice(), s.as_slice())))
        } else {
            Err("the newest state of this sequence was on the cards and is gone: fetch a state (Model::sync_state) before another sequence runs".into())
        }
    }

    /// One token, a layer a trip.
    fn pass(&mut self, m: &Model<'_>, st: &mut State, tok: u32, want_logits: bool) -> R<Option<Vec<f32>>> {
        let nl = m.cfg.n_layer;
        let mut streams = m.embed(tok).map_err(|e| e.to_string())?;
        let mut carry = self.group_trip(m, 0, &streams)?;
        let mut logits = None;
        for il in 0..nl {
            let host = &self.host;
            // the router's choice; then, side by side when there is something for the second: the mixer between its products,
            // and the picked experts no card holds
            let (mut pre, cold) = match &carry.router {
                Some((scores, _)) => {
                    let (p, cold) = host.moe_route(m, il, scores)?;
                    (Some(p), cold)
                }
                None => (None, Vec::new()),
            };
            let y = if cold.is_empty() {
                (!carry.mixed).then(|| host.mixer_mid(m, il, &carry.group, &streams, st))
            } else {
                let narrow = &carry.router.as_ref().unwrap().1;
                let p = pre.as_mut().unwrap();
                if carry.mixed {
                    host.moe_cold(m, il, narrow, &cold, p)?;
                    None
                } else {
                    let (y, r) = rayon::join(|| host.mixer_mid(m, il, &carry.group, &streams, st), || host.moe_cold(m, il, narrow, &cold, p));
                    r?;
                    Some(y)
                }
            };
            let last = il + 1 == nl;
            let next_here = !last && host.layer_card[il + 1] == host.layer_card[il];
            let (next, lg) = self.layer_trip(m, il, y.as_deref(), &mut streams, pre.as_ref(), next_here, last && want_logits)?;
            if let Some(p) = &pre {
                let mut s = self.stats.lock().unwrap();
                s.cpu_expert_s += p.cpu_s;
                s.served.card += p.served.card;
                s.served.ram += p.served.ram;
                s.served.disk += p.served.disk;
                s.served.disk_bytes += p.served.disk_bytes;
                s.served.disk_s += p.served.disk_s;
            }
            logits = lg;
            if !last {
                carry = if next_here { next } else { self.group_trip(m, il + 1, &streams)? };
            }
        }
        Ok(logits)
    }
}

/// `flat` cut into the outputs of `ws`, one after the other.
fn split_rows(flat: &[f32], ws: &[&QuantMat<'_>]) -> Vec<Vec<f32>> {
    let mut at = 0;
    ws.iter()
        .map(|w| {
            at += w.rows;
            flat[at - w.rows..at].to_vec()
        })
        .collect()
}

impl HostSide {
    /// The mixer of layer `il` between its products on the layer's input (`g`, as `group_ws` orders them) and its output
    /// product: the delta-net's convolution and state, or attention over the cache.
    fn mixer_mid(&self, m: &Model<'_>, il: usize, g: &[Vec<f32>], streams: &[f32], st: &mut State) -> Vec<f32> {
        let (c, s) = (&m.cfg, self.simd);
        let l = &m.w.layers[il];
        match &l.mixer {
            MixerW::Delta(d) => {
                let _t = prof::span(prof::DELTA);
                let geo = DeltaGeom { heads: c.groups, d: c.d_state, v: c.d_value, r: c.updates };
                host::delta_mid(s, &geo, c.d_conv, &self.taps[il], [&g[0], &g[1], &g[2], &g[3], &g[4], &g[5]], &d.dt_b, &d.a, c.decay_min, &d.norm, c.eps, &mut st.conv[il], &mut st.s[il])
            }
            MixerW::Attn(a) => {
                let _t = prof::span(prof::ATTEND);
                st.kc[il].extend_from_slice(&g[1]);
                st.vc[il].extend_from_slice(&g[2]);
                // the indexer reads the layer's input itself
                let cur = host::read(s, streams, &l.attn_port.read, &l.attn_norm, c.eps);
                let cells = m.indexer_with(&a.idx, &cur, &mut st.ik[il], false, &|w, x| host::mv(s, w, x));
                math::attend(&g[0], &st.kc[il], &st.vc[il], c.n_head, 1, c.head_dim, cells.as_deref(), false)
            }
        }
    }

    /// The router's choice for layer `il` from its scores (made on the card from the streams before the mixer writes): the
    /// picked experts on the layer's card, and those no card holds (expert, weight, whether it is read from the file).
    #[allow(clippy::type_complexity)]
    fn moe_route(&self, m: &Model<'_>, il: usize, scores: &[f32]) -> R<(MoePre, Vec<(usize, f32, bool)>)> {
        let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { return Err(format!("layer {il} has no experts")) };
        let _t = prof::span(prof::ROUTE);
        let c = &m.cfg;
        let (ids, w) = host::route(self.simd, scores, &moe.probs_b, c.n_expert_used[il], c.bias_on_logits, c.w_norm, c.w_scale);
        if let Some(p) = &m.picks {
            let mut p = p.lock().unwrap();
            ids.iter().for_each(|&e| *p.entry((il, e)).or_insert(0) += 1);
        }
        let (place, home) = (&self.plan.place[&il], self.layer_card[il]);
        let mut pre = MoePre { slots: Vec::new(), w_hot: Vec::new(), cold_sum: vec![0f32; c.latent], served: Served::default(), cpu_s: 0.0 };
        let mut cold: Vec<(usize, f32, bool)> = Vec::new();
        for (&e, &we) in ids.iter().zip(&w) {
            match place[e] {
                Place::Card { card, slot } if card == home => {
                    pre.slots.push(slot as u32);
                    pre.w_hot.push(we);
                    pre.served.card += 1;
                }
                Place::Card { card, .. } => return Err(format!("layer {il} runs on card {home}, its expert {e} sits on card {card}")),
                Place::Ram => cold.push((e, we, false)),
                Place::Disk => cold.push((e, we, true)),
            }
        }
        if pre.slots.len() > MAX_K {
            return Err(format!("layer {il}: {} picked experts on the card, a launch takes {MAX_K}", pre.slots.len()));
        }
        Ok((pre, cold))
    }

    /// The picked experts of layer `il` that no card holds, on the processor (from RAM, or read from the file first), weighed
    /// and summed into `pre`.
    fn moe_cold(&self, m: &Model<'_>, il: usize, narrow: &[f32], cold: &[(usize, f32, bool)], pre: &mut MoePre) -> R<()> {
        let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { return Err(format!("layer {il} has no experts")) };
        let (c, s) = (&m.cfg, self.simd);
        let (ff, lat) = (moe.ff, c.latent);
        let t0 = Instant::now();
        let _t = prof::span(prof::COLD);
        // an expert a thread when there are several; one alone has its rows shared among the threads
        let run = |up: &QuantMat<'_>, down: &QuantMat<'_>| if cold.len() > 1 { host::expert_one(s, up, down, narrow, c.relu_clamp) } else { host::expert(s, up, down, narrow, c.relu_clamp) };
        let done: Vec<R<(Vec<f32>, u64, f64)>> = cold
            .par_iter()
            .map(|&(e, _, disk)| {
                let (vu, vd) = (sub(&moe.up_exps, e * ff, ff), sub(&moe.down_exps, e * lat, lat));
                if !disk {
                    let (up, down) = &self.ram[&(il, e)];
                    Ok((run(&QuantMat::new(vu.ty, ff, lat, up), &QuantMat::new(vd.ty, lat, ff, down)), 0, 0.0))
                } else if self.mapped {
                    Ok((run(&vu, &vd), (vu.bytes.len() + vd.bytes.len()) as u64, 0.0))
                } else {
                    let td = Instant::now();
                    let (up, down) = (self.read_file(vu.bytes)?, self.read_file(vd.bytes)?);
                    let ds = td.elapsed().as_secs_f64();
                    Ok((run(&QuantMat::new(vu.ty, ff, lat, &up), &QuantMat::new(vd.ty, lat, ff, &down)), (up.len() + down.len()) as u64, ds))
                }
            })
            .collect();
        for (r, &(_, we, disk)) in done.into_iter().zip(cold) {
            let (y, bytes, ds) = r?;
            kern::axpy(s, we, &y, &mut pre.cold_sum);
            if disk {
                pre.served.disk += 1;
                pre.served.disk_bytes += bytes;
                pre.served.disk_s += ds;
            } else {
                pre.served.ram += 1;
            }
        }
        pre.cpu_s = t0.elapsed().as_secs_f64();
        Ok(())
    }

    /// The bytes of `view` (a slice of the mapped model) read from the file tier.
    fn read_file(&self, view: &[u8]) -> R<Vec<u8>> {
        let p = view.as_ptr() as usize;
        let sh = self.shards.iter().find(|s| p >= s.base && p + view.len() <= s.base + s.len).ok_or("an expert outside the weight file")?;
        let off = p - sh.base;
        if !self.direct {
            let mut buf = vec![0u8; view.len()];
            sh.file.read_exact_at(&mut buf, off as u64).map_err(|e| format!("file tier read: {e}"))?;
            return Ok(buf);
        }
        // past the page cache: offset, length and memory must be whole 4096-byte blocks
        const B: usize = 4096;
        let (a0, a1) = (off / B * B, (off + view.len()).div_ceil(B) * B);
        let a1 = a1.min(sh.len.div_ceil(B) * B);
        let mut raw = vec![0u8; a1 - a0 + B];
        let shift = (B - raw.as_ptr() as usize % B) % B;
        let want = (a1 - a0).min(sh.len - a0);
        let mut got = 0usize;
        while got < want {
            // a read at the end of a file that is not a whole block returns what is there
            let n = sh.file.read_at(&mut raw[shift + got..shift + (a1 - a0)], (a0 + got) as u64).map_err(|e| format!("file tier read (direct): {e}"))?;
            if n == 0 {
                break;
            }
            got += n;
        }
        if got < off - a0 + view.len() {
            return Err(format!("file tier read (direct): {got} bytes, needed {}", off - a0 + view.len()));
        }
        Ok(raw[shift + off - a0..shift + off - a0 + view.len()].to_vec())
    }
}

/// Open the cards named in `spec`, separated by commas: CUDA device numbers when built with `cuda`, else wgpu specs such as
/// `discrete:1` (see `LB_WGPU_DEVICE`).
pub fn open_cards(spec: &str) -> R<Vec<Gpu>> {
    spec.split(',')
        .map(|s| {
            let s = s.trim();
            #[cfg(feature = "cuda")]
            return Gpu::open_cuda(s.parse().map_err(|_| format!("card {s:?}: a CUDA device number"))?);
            #[cfg(not(feature = "cuda"))]
            return Gpu::open_wgpu(s);
        })
        .collect()
}

/// Put `m` on the cards the environment names, for a program without options of its own for it (the server). Nothing is done
/// without `LB_NC_CARDS`. The knobs:
/// * `LB_NC_CARDS`: the cards, as [`open_cards`] reads them;
/// * `LB_NC_CARD_MB`: what each may hold in all, MB, one number a card (default: one number, 14000);
/// * `LB_NC_RAM_MB`: the RAM tier, MB (default 8000);
/// * `LB_NC_COUNTS`: a file of `layer expert count` lines: the most picked experts go on the cards (default: layer order);
/// * `LB_NC_SPLIT`: the first layer of the second and every further card (default: by the cards' budgets);
/// * `LB_NC_DISK_DIR`: read the file tier from the same file names in this folder; `LB_NC_DIRECT=1`: past the page cache;
/// * `LB_NC_TRIPS=1`: product by product instead of a layer a trip;
/// * `LB_NC_DELTA_HOST=1`: the delta-net layers' step and state on the processor instead of on the cards.
pub fn attach_from_env(m: &mut Model<'_>, g: &GgufSet) -> R<Option<(Loaded, Arc<Mutex<Stats>>)>> {
    let Ok(cards) = std::env::var("LB_NC_CARDS") else { return Ok(None) };
    let var = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let nums = |n: &str, v: &str| -> R<Vec<usize>> { v.split(',').map(|x| x.trim().parse().map_err(|_| format!("{n}={v:?}: numbers separated by commas"))).collect() };
    let gpus = open_cards(&cards)?;
    let mut card_mb = nums("LB_NC_CARD_MB", &var("LB_NC_CARD_MB").unwrap_or_else(|| "14000".into()))?;
    if card_mb.len() == 1 {
        card_mb = vec![card_mb[0]; gpus.len()];
    }
    let k = Knobs {
        card_mb,
        ram_mb: match var("LB_NC_RAM_MB") {
            Some(v) => v.parse().map_err(|_| format!("LB_NC_RAM_MB={v:?}"))?,
            None => 8000,
        },
        dense: true,
        disk_dir: var("LB_NC_DISK_DIR").map(PathBuf::from),
        direct: var("LB_NC_DIRECT").is_some_and(|v| v != "0"),
        chain: !var("LB_NC_TRIPS").is_some_and(|v| v != "0"),
        delta_on_card: !var("LB_NC_DELTA_HOST").is_some_and(|v| v != "0"),
        split: match var("LB_NC_SPLIT") {
            Some(v) => nums("LB_NC_SPLIT", &v)?,
            None => Vec::new(),
        },
    };
    let counts = match var("LB_NC_COUNTS") {
        Some(f) => tiers::parse_counts(&std::fs::read_to_string(&f).map_err(|e| format!("LB_NC_COUNTS, {f}: {e}"))?).map_err(|e| format!("LB_NC_COUNTS, {f}: {e}"))?,
        None => Counts::new(),
    };
    m.round = false;
    let (eng, loaded, stats) = DevEngine::load(m, g, gpus, &k, &counts)?;
    m.engine = Some(Mutex::new(Box::new(eng)));
    Ok(Some((loaded, stats)))
}

impl Engine for DevEngine {
    fn token(&mut self, m: &Model<'_>, st: &mut State, tok: u32, want_logits: bool) -> Option<R<Option<Vec<f32>>>> {
        if !self.chain {
            return None;
        }
        if !self.delta_on_card {
            return Some(self.pass(m, st, tok, want_logits));
        }
        // the delta-net layers' state lives on the cards: make them hold this sequence's, and mark the sequence afterwards
        let r = self.claim(st).and_then(|()| self.pass(m, st, tok, want_logits));
        if r.is_ok() {
            self.stamp += 1;
            self.owner = self.stamp;
            self.owner_saved = false;
            st.card = self.stamp;
            st.host_fresh = false;
        } else {
            self.owner = 0;
        }
        Some(r)
    }

    fn save_state(&mut self, st: &mut State) -> R<()> {
        if st.host_fresh {
            return Ok(());
        }
        let kept = if st.card == self.owner && self.owner != 0 {
            self.owner_saved = true;
            self.fetch()?
        } else if let Some(i) = self.stash.iter().position(|e| e.0 == st.card) {
            self.stash.remove(i).1
        } else {
            return Err("the newest state of this sequence was on the cards and is gone".into());
        };
        for (il, conv, s) in kept {
            st.conv[il] = conv;
            st.s[il] = s;
        }
        st.host_fresh = true;
        Ok(())
    }

    fn group(&mut self, ws: &[&QuantMat<'_>], x: &[f32], cpu: &dyn Fn(&QuantMat<'_>, &[f32]) -> Vec<f32>) -> R<Vec<Vec<f32>>> {
        let n = x.len();
        let mut out: Vec<Option<Vec<f32>>> = vec![None; ws.len()];
        let mut pending: Vec<(usize, Vec<(usize, Handle, usize)>)> = Vec::new();
        for (ci, card) in self.cards.iter_mut().enumerate() {
            let mine: Vec<usize> = (0..ws.len()).filter(|&i| out[i].is_none() && card.dense.contains_key(&key(ws[i]))).collect();
            if mine.is_empty() {
                continue;
            }
            let xb = card.input(n);
            card.gpu.write_f32(&xb, x);
            let mut list = Vec::with_capacity(mine.len());
            for i in mine {
                let (o, rows) = card.mv(key(ws[i]), &xb, n);
                list.push((i, o, rows));
                out[i] = Some(Vec::new()); // taken
            }
            pending.push((ci, list));
        }
        // what no card holds, on the processor, while the cards work
        for i in 0..ws.len() {
            if out[i].is_none() {
                out[i] = Some(cpu(ws[i], x));
            }
        }
        let t0 = Instant::now();
        let trips = pending.len() as u64;
        for (ci, list) in pending {
            let vals = self.cards[ci].gpu.read_all(list.iter().map(|(_, h, r)| (h.clone(), *r)).collect())?;
            for ((i, _, _), v) in list.into_iter().zip(vals) {
                out[i] = Some(v);
            }
        }
        let mut st = self.stats.lock().unwrap();
        st.trips += trips;
        st.trip_s += t0.elapsed().as_secs_f64();
        Ok(out.into_iter().map(Option::unwrap).collect())
    }

    fn moe(&mut self, il: usize, m: &Moe<'_>, x: &[f32], narrow: &[f32], ids: &[usize], clamp: f32) -> R<(Vec<Vec<f32>>, Vec<f32>)> {
        let (ff, lat, e) = (m.ff, self.latent, x.len());
        let place = &self.host.plan.place[&il];
        let mut ys: Vec<Option<Vec<f32>>> = vec![None; ids.len()];
        let mut served = Served::default();
        // --- first trip: `up` of the shared expert and of the picked experts that sit on a card
        let (ks, kd) = (key(&m.up_shexp), key(&m.down_shexp));
        let shexp_card = self.cards.iter().position(|c| c.dense.contains_key(&ks) && c.dense.contains_key(&kd));
        // per card: (positions in `ids`, the handle of their `up` outputs)
        let mut on: Vec<(usize, Vec<usize>, Option<Handle>, Option<Handle>)> = Vec::new();
        for (ci, card) in self.cards.iter_mut().enumerate() {
            let mine: Vec<usize> = (0..ids.len()).filter(|&k| matches!(place[ids[k]], Place::Card { card: c, .. } if c == ci)).collect();
            if mine.len() > MAX_K {
                return Err(format!("layer {il}: {} picked experts on one card, the launch takes {MAX_K}", mine.len()));
            }
            let mut hs = None;
            if shexp_card == Some(ci) {
                let xb = card.input(e);
                card.gpu.write_f32(&xb, x);
                hs = Some(card.mv(ks, &xb, e).0);
            }
            let mut he = None;
            if !mine.is_empty() {
                let mut idw = vec![0u32; 2 * MAX_K];
                for (j, &k) in mine.iter().enumerate() {
                    let Place::Card { slot, .. } = place[ids[k]] else { unreachable!() };
                    idw[2 * j] = slot as u32;
                }
                card.gpu.write_u32(&card.ids, &idw);
                let xb = card.input(lat);
                card.gpu.write_f32(&xb, narrow);
                let bank = &card.banks[&il];
                let o = card.gpu.scratch(mine.len() * ff * 4);
                bank.up.multi(&card.gpu, &xb, lat, 0, 1, &o, mine.len(), &card.ids, card.tune.mx(&bank.up, mine.len()), card.tune.mx_sub && bank.up.sub_ok(&card.gpu));
                he = Some(o);
                served.card += mine.len() as u64;
            }
            if hs.is_some() || he.is_some() {
                on.push((ci, mine, hs, he));
            }
        }
        // --- meanwhile on the processor: the picked experts of the RAM and file tiers, whole
        let tc = Instant::now();
        for (k, &ex) in ids.iter().enumerate() {
            match place[ex] {
                Place::Card { .. } => {}
                Place::Ram => {
                    let (up, down) = &self.host.ram[&(il, ex)];
                    ys[k] = Some(Self::cpu_expert(m, lat, up, down, narrow, clamp));
                    served.ram += 1;
                }
                Place::Disk => {
                    let td = Instant::now();
                    let up = self.host.read_file(sub(&m.up_exps, ex * ff, ff).bytes)?;
                    let down = self.host.read_file(sub(&m.down_exps, ex * lat, lat).bytes)?;
                    served.disk_s += td.elapsed().as_secs_f64();
                    served.disk_bytes += (up.len() + down.len()) as u64;
                    ys[k] = Some(Self::cpu_expert(m, lat, &up, &down, narrow, clamp));
                    served.disk += 1;
                }
            }
        }
        // the shared expert's `up` on the processor when no card holds it
        let mut h_shared = if shexp_card.is_none() { Some(cpu_mv(&m.up_shexp, x)) } else { None };
        let cpu_s = tc.elapsed().as_secs_f64();
        // --- read the first trip, activate on the host
        let t0 = Instant::now();
        let mut trips = 0u64;
        let mut acts: Vec<(usize, Vec<usize>, Vec<f32>)> = Vec::new();
        for (ci, mine, hs, he) in on {
            let mut want = Vec::new();
            if let Some(h) = &hs {
                want.push((h.clone(), ff));
            }
            if let Some(h) = &he {
                want.push((h.clone(), mine.len() * ff));
            }
            let mut vals = self.cards[ci].gpu.read_all(want)?.into_iter();
            trips += 1;
            if hs.is_some() {
                h_shared = vals.next();
            }
            if he.is_some() {
                acts.push((ci, mine, vals.next().unwrap()));
            }
        }
        let mut trip_s = t0.elapsed().as_secs_f64();
        let mut h_shared = h_shared.ok_or("no shared expert product")?;
        math::relu_sqr(&mut h_shared, clamp);
        // --- second trip: `down`
        let mut pending: Vec<(usize, Vec<usize>, Option<Handle>, Option<Handle>)> = Vec::new();
        let mut shared_out = None;
        if let Some(ci) = shexp_card {
            let card = &mut self.cards[ci];
            let hb = card.input(ff);
            card.gpu.write_f32(&hb, &h_shared);
            let o = card.mv(kd, &hb, ff).0;
            pending.push((ci, Vec::new(), Some(o), None));
        } else {
            shared_out = Some(cpu_mv(&m.down_shexp, &h_shared));
        }
        for (ci, mine, mut h) in acts {
            math::relu_sqr(&mut h, clamp);
            h.resize(MAX_K * ff, 0.0);
            let card = &mut self.cards[ci];
            let hb = card.h(ff);
            card.gpu.write_f32(&hb, &h);
            let bank = &card.banks[&il];
            let o = card.gpu.scratch(mine.len() * lat * 4);
            bank.down.multi(&card.gpu, &hb, MAX_K * ff, ff, 1, &o, mine.len(), &card.ids, card.tune.mx(&bank.down, mine.len()), card.tune.mx_sub && bank.down.sub_ok(&card.gpu));
            match pending.iter_mut().find(|p| p.0 == ci) {
                Some(p) => {
                    p.1 = mine;
                    p.3 = Some(o);
                }
                None => pending.push((ci, mine, None, Some(o))),
            }
        }
        let t1 = Instant::now();
        for (ci, mine, so, eo) in pending {
            let mut want = Vec::new();
            if let Some(h) = &so {
                want.push((h.clone(), e));
            }
            if let Some(h) = &eo {
                want.push((h.clone(), mine.len() * lat));
            }
            let mut vals = self.cards[ci].gpu.read_all(want)?.into_iter();
            trips += 1;
            if so.is_some() {
                shared_out = vals.next();
            }
            if eo.is_some() {
                let y = vals.next().unwrap();
                for (j, &k) in mine.iter().enumerate() {
                    ys[k] = Some(y[j * lat..(j + 1) * lat].to_vec());
                }
            }
        }
        trip_s += t1.elapsed().as_secs_f64();
        let mut st = self.stats.lock().unwrap();
        st.trips += trips;
        st.trip_s += trip_s;
        st.cpu_expert_s += cpu_s;
        st.served.card += served.card;
        st.served.ram += served.ram;
        st.served.disk += served.disk;
        st.served.disk_bytes += served.disk_bytes;
        st.served.disk_s += served.disk_s;
        let ys: Vec<Vec<f32>> = ys.into_iter().enumerate().map(|(k, y)| y.ok_or_else(|| format!("layer {il}: picked expert {} got no result", ids[k]))).collect::<R<_>>()?;
        Ok((ys, shared_out.ok_or("no shared expert output")?))
    }
}
