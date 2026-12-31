//! The cards as an [`Engine`]: the big matrix products of the `nemochonk` trunk on one or more cards (CubeCL), the routed
//! experts in tiers. The kernels: for the Q8_0 matrices `lb_q4_gpu::q8mv` (tuned on a P100) or the generic `lb_q4_gpu::iq`,
//! whichever the card's profile names (`LB_Q8MV_LANES`, 0 = generic); for the MXFP4 experts `lb_q4_gpu::mxmv`
//! (`LB_MXMV_LANES_SHORT` / `_LONG` for rows of up to 1024 values / longer). Everything between the products stays on the
//! host, and so does the state of a sequence.
//!
//! Two ways of running, the same numbers:
//! * a layer in ONE trip to its card (`Engine::token` and `Engine::tokens`, the default): the card chains the mixer's output product, the read of the
//!   streams after that write (`nanochonk_ops::affine_norm`: the read is linear in the updates the card has just made), the
//!   feed-forward with its activation, the routed experts with their weighted sum, and the products of the NEXT layer's mixer
//!   on its input; the host gets back the two updates and those products. Between trips the processor does, side by side, the
//!   mixer's own step (delta-net state or attention, `fast::host`) and the router with the experts no card holds. A layer and
//!   its experts live on one card (`tiers::plan_at`); a token is one trip a layer plus one a card. When several tokens are
//!   known (a prompt), they follow each other through the layers one step apart and share the trips (`DevEngine::run`): a
//!   step is one trip a card with a layer's work for every token in flight, so a prompt costs about one trip a token;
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
use crate::far::{Ask, Far, FarKnobs};
use crate::fast::host;
use crate::few;
use crate::fast::kern::{self, Simd};
use crate::math::DeltaGeom;
use crate::model::State;
use crate::tiers::{self, Counts, Place, Plan, Served};
use crate::weights::{sub, FfnW, Layer, MixerW, Moe, Port};
use crate::{math, prof, Model};
use lb_expert_host::bank::{Act, Bank as HostBank, Job, Mat, Shape};
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::bar::{HostBuf, Mail};
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::iqgemm;
use lb_q4_gpu::mxmv::MxMat;
use lb_q4_gpu::mqa_ops::{self, Mqa, MqaRoom, MqaShape};
use lb_q4_gpu::nanochonk_ops::{self as ops, DeltaNet, DeltaShape, Terms};
use lb_q4_gpu::q8mv::Q8Mat;
use lb_q4_gpu::spans;
use lb_q4_gpu::{Gpu, Handle};
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::HashMap;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

type R<T> = Result<T, String>;

/// Most routed experts of one token on one card.
const MAX_K: usize = 16;
/// Words a token has in `Bufs::ids`: its experts for the way up and for the way down, a pair each, and its run among the block's outputs.
const IDS: usize = 4 * MAX_K + 2;
/// Fewest tokens that are read as a block.
const BLOCK_MIN: usize = 2;
/// Tokens between two writes of the pick counts.
const COUNT_EVERY: usize = 512;

/// The knobs of a run.
#[derive(Clone, Debug)]
pub struct Knobs {
    /// Threads that compute the experts no card holds, on all sockets together; 0: half of the cores this process may use.
    pub cold_threads: usize,
    /// What each card may hold of routed experts, MB, one entry a card; the dense matrices come on top. Empty: what
    /// `card_mb` leaves after the dense matrices. (The operator's rule of 2026-12-29: half to three quarters of a card.)
    pub expert_mb: Vec<usize>,
    /// Most tokens on their way through the layers at once when several are given (a prompt); 1: one after the other.
    pub pipe: usize,
    /// Tokens of a prompt that go through a layer together, in the same launches (needs `delta_on_card`); 0 or 1: every token has launches
    /// of its own, and up to `pipe` tokens are at different layers.
    pub block: usize,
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
    /// The trunk's attention layers on the cards too, with their cache (needs `delta_on_card`); the processor keeps a copy of the cells.
    pub attn_on_card: bool,
    /// Cells of context there is room for on the cards from the start; more is made when a text needs it.
    pub cells: usize,
    /// One copy of ALL experts in RAM for every engine on this machine that names this file (`lb_expert_host::shared`): one engine a card, each
    /// with its own hot experts on it. `ram_mb` and the file tier do not count then.
    pub share: Option<PathBuf>,
    /// Another machine that computes experts of the file tier out of its RAM; the file stays the net below it.
    pub far: Option<FarKnobs>,
    /// The engine sizes the experts of each card itself, by what the card has free; `expert_mb` does not count then, and `card_mb` only where
    /// a card does not say what it has free.
    pub auto: Option<Room>,
}

/// What a card keeps free when the engine sizes its experts itself.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    /// The longest text, in tokens: the room for all of it is kept from the start.
    pub ctx: usize,
    /// For the work, MB: on the first card (pictures too), and on every other.
    pub first_mb: usize,
    pub other_mb: usize,
}

/// `LB_NC_EXPERT_MB=auto`.
pub fn auto_experts() -> bool { std::env::var("LB_NC_EXPERT_MB").is_ok_and(|v| v.trim() == "auto") }

/// What the cards and tiers hold after loading.
#[derive(Clone, Debug, Default)]
pub struct Loaded {
    pub dense_bytes: Vec<usize>,
    pub expert_bytes: Vec<usize>,
    pub experts_on_card: Vec<usize>,
    pub experts_in_ram: usize,
    pub experts_on_disk: usize,
    /// the experts of the file tier (layer, expert): what a far machine is to hold (`lb-expert-host --hold @FILE`)
    pub file_tier: Vec<(usize, usize)>,
    /// the far machine: what it holds, or why it is not there (empty: none was asked for)
    pub far: String,
    pub ram_bytes: usize,
    /// the RAM tier is one copy for several engines: how many others had it when this one came
    pub shared_with: Option<usize>,
    pub load_s: f64,
    /// with experts sized by the engine: how much more of a card than planned loading took, at most
    pub over_plan: usize,
    /// the first layer of each card
    pub first_layer: Vec<usize>,
    /// cards the processor writes into directly and whose results it watches in RAM (`Quick`)
    pub quick: Vec<bool>,
    pub chain: bool,
    pub delta_on_card: bool,
    pub attn_on_card: bool,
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
    /// units a row of a head's state in the delta-net's update (`nanochonk_ops::DeltaNet`)
    pub delta_lanes: usize,
    /// a token and its drafts take the kernels of [`few::pick`] (`LB_NC_FEW=0`: tiles, as a longer block)
    pub few: bool,
}

impl Tune {
    pub fn of(g: &Gpu) -> Self {
        let n = |name: &str, d: usize| g.knob(name).and_then(|v| v.parse().ok()).unwrap_or(d);
        // not measured on a card of this kind: q8mv's own default on CUDA (found on a P100), the generic kernel elsewhere
        let q8 = n("LB_Q8MV_LANES", if g.is_cuda() { lb_q4_gpu::q8mv::LANES } else { 0 });
        Tune { q8_lanes: q8, mx_short: n("LB_MXMV_LANES_SHORT", lb_q4_gpu::mxmv::LANES), mx_long: n("LB_MXMV_LANES_LONG", lb_q4_gpu::mxmv::LANES), mx_sub: g.is_cuda() && n("LB_MXMV_SUB", 0) != 0, delta_lanes: n("LB_NC_DELTA_LANES", lb_q4_gpu::nanochonk_ops::DELTA_LANES).clamp(1, 128).next_power_of_two(), few: n("LB_NC_FEW", 1) != 0 }
    }
    fn mx(&self, m: &MxMat, nk: usize) -> usize {
        let want = if m.cols <= 1024 { self.mx_short } else { self.mx_long };
        // the nearest lane count the rows fill
        (0..8).map(|s| want.max(1).next_power_of_two() << s).find(|&l| m.lanes_ok(l, nk)).unwrap_or(128)
    }
}

struct Card {
    /// its number in the engine's list
    no: usize,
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
    /// the attention layers this card runs itself, with the cells of the same sequence (the host keeps a copy of them), and their working room
    mqas: HashMap<usize, Mqa>,
    mqa_room: Option<MqaRoom>,
    /// what undoes the last checking pass in each of them
    kept: HashMap<usize, Kept>,
    /// the first rows of the head: what the draft block's guesses are taken from ([`draft_vocab`])
    guess: Option<Dense>,
    banks: HashMap<usize, Bank>,
    bufs: Bufs,
}

/// A card's buffers for the tokens it has in work. What the host sends (`hin`, `ids`) and reads (`out`) is cut in parts, one a
/// token that is at one of this card's layers in the step; a part of `out` holds the mixer's update at 0, the feed-forward's
/// (shared expert or plain) at `n`, the widened routed experts at `2n`, the next layer's mixer products from `3n`, its router
/// scores at `r_at` and its narrow input at `nar_at`. Every layer has working buffers of its own (`lb`): tokens at different
/// layers are in work in the same trip.
struct Bufs {
    /// most tokens in a step: the card's layers and one that enters
    parts: usize,
    hin: Handle,
    hin_len: usize,
    ids: Handle,
    out: Handle,
    out_len: usize,
    r_at: usize,
    nar_at: usize,
    /// `heads` rows of the vocabulary's length
    logits: Handle,
    heads: usize,
    h_len: usize,
    hx_len: usize,
    ys_len: usize,
    mx_len: usize,
    y_len: usize,
    lb: HashMap<usize, LBufs>,
    /// the working buffers of a block of tokens, a row a token (the experts' values: a row an expert). Two blocks take turns on a card, one trip at a time:
    /// all they have apart is `y`, which a trip leaves for the block's next one
    blk: Vec<LBufs>,
    /// one for each of the two sets of blocks (a token's own trip takes the first), so that a trip can be sent while the card works on the
    /// other set's; empty: every trip goes through the queue
    quick: Vec<Quick>,
}

impl Bufs {
    /// Where a trip of set `turn` finds what the host sends: `hin` and `ids`.
    fn sent(&self, turn: usize) -> (&Handle, &Handle) {
        self.quick.get(turn).map_or((&self.hin, &self.ids), |q| (&q.hin.h, &q.ids.h))
    }
}

/// The quick way to and from a card whose whole memory the processor reaches (Vulkan, a large BAR): the processor writes what a trip needs
/// straight into the card's `hin` and `ids`; the last launches of the trip put what the host needs into RAM, `out` at the same places and the
/// logits behind it, and then the word the host watches. Through the queue a trip cost 0.7 ms more than the card's work: buffers for the
/// writes, a copy, the end of a submission and an interrupt (MI25, 2026-12-29).
struct Quick {
    hin: HostBuf,
    ids: HostBuf,
    mail: Mail,
    trips: std::sync::atomic::AtomicU32,
}

impl Quick {
    fn new(g: &Gpu, hin: usize, ids: usize, out: usize) -> Option<Self> {
        Some(Quick { hin: g.host_buf(hin)?, ids: g.host_buf(ids)?, mail: g.mail(out)?, trips: std::sync::atomic::AtomicU32::new(0) })
    }
}

/// `LB_NC_QUICK=0`: every trip through the queue.
fn quick_wanted() -> bool {
    !std::env::var("LB_NC_QUICK").is_ok_and(|v| v == "0")
}

/// A delta-net layer before a checking pass: its window and state then, and the card's `out` as the layer read it (its products on the
/// tokens' inputs), so that it can go over some of the tokens again.
struct Kept {
    conv: Handle,
    state: Handle,
    out: Handle,
}

/// The last checking pass ([`Engine::check`]): the number the sequence got after it, where its first token stands, and what the head read of
/// each of its tokens (with a draft block).
struct Checked {
    stamp: u64,
    at0: usize,
    heads: Vec<Vec<f32>>,
}

/// A layer's working buffers on its card.
#[derive(Clone)]
struct LBufs {
    /// the feed-forward's input and hidden values
    cur: Handle,
    h: Handle,
    /// the routed experts' hidden values and outputs, `MAX_K` of each
    hx: Handle,
    ys: Handle,
    /// the routed experts' normed sum in the latent
    lat: Handle,
    /// the next layer's input (or the head's), and its router's
    nxt: Handle,
    rt: Handle,
    /// when this layer's delta-net runs on the card: its convolved q, k and v, and its output before the output product (made
    /// by the layer before, a step earlier)
    mx: Handle,
    y: Handle,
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
    /// The attention of layer `il` for `m` tokens from place `at` on, when this card does it: from the layer's products (at `grp`) and its input `x`
    /// to the input of its output product, `y`.
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, m: &Model<'_>, il: usize, t: usize, at: usize, grp: (&Handle, usize, usize, usize), x: (&Handle, usize, usize, usize), y: &Handle, y_len: usize) -> R<()> {
        let (Some(net), MixerW::Attn(a)) = (self.mqas.get(&il), &m.w.layers[il].mixer) else { return Ok(()) };
        let room = self.mqa_room.as_ref().ok_or("no working room for attention")?;
        let (w, n, q) = (&self.dense[&key(&a.idx.attn_q)], m.cfg.n_embd, a.idx.attn_q.rows);
        let ask = |ln: &Handle, iq: &Handle| {
            if t == 1 {
                self.mv_of(w, ln, room.block() * n, 0, iq, room.block() * q, 0);
            } else {
                self.mm(w, t, (ln, room.block() * n, 0, n), (iq, room.block() * q, 0, q));
            }
        };
        net.steps(&self.gpu, room, t, at, grp, x, ask, y, y_len)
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
        self.mv_of(&self.dense[&k], x, x_len, x_off, out, out_len, o_off)
    }
    #[allow(clippy::too_many_arguments)]
    fn mv_of(&self, w: &Dense, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) -> usize {
        match w {
            Dense::Iq(m) => self.iq_mv(m, x, x_len, x_off, out, out_len, o_off),
            Dense::Q8(m) => m.go(&self.gpu, x, x_len, (x_off, 0, 1), out, out_len, (o_off, 0), 1, &self.zero, 2, self.tune.q8_lanes),
        }
        w.rows()
    }
    /// [`Self::mv_at`] for `m` tokens, a row every `x_stride` and `o_stride` floats: the weights are read and unpacked once for all of them.
    #[allow(clippy::too_many_arguments)]
    fn mm(&self, w: &Dense, m: usize, (x, x_len, x_off, x_stride): (&Handle, usize, usize, usize), (out, out_len, o_off, o_stride): (&Handle, usize, usize, usize)) -> usize {
        match w {
            Dense::Iq(w) => {
                let way = if (2..=few::MOST).contains(&m) && self.tune.few { few::pick(&self.gpu, w, m) } else { few::Way::Tiles };
                few::go(&self.gpu, &self.tab, w, m, (x, x_len, x_off, x_stride), (out, out_len, o_off, o_stride), way)
            }
            Dense::Q8(w) => {
                let (mat, scales) = w.shared();
                iqgemm::iq_gemm_full(&self.gpu, scales, &mat, m, x, x_len, x_off, x_stride, out, out_len, o_off, o_stride)
            }
        }
        w.rows()
    }
    /// [`Self::mv_many`] for `m` tokens.
    fn mm_many(&self, il: usize, kind: u8, ws: &[&QuantMat<'_>], m: usize, x: (&Handle, usize, usize, usize), (out, out_len, o_off, o_stride): (&Handle, usize, usize, usize)) -> usize {
        match self.stacks.get(&(il, kind)) {
            Some(w) => self.mm(w, m, x, (out, out_len, o_off, o_stride)),
            None => ws.iter().fold(0, |at, w| at + self.mm(&self.dense[&key(w)], m, x, (out, out_len, o_off + at, o_stride))),
        }
    }
    /// `LB_NC_TIMES=2`: wait for the launch just queued and count it under this name.
    fn tick(&self, what: &'static str) {
        if prof::deep() {
            if let Err(e) = self.gpu.sync() {
                eprintln!("nanochonk: {what}: {e}");
            }
            prof::tick(self.no, Some(what));
        }
    }
    /// One product of a matrix kept as the file has it: `spans` (64 weights at a time on whole words, docs/QWEN4.md round 23) where the
    /// card has a measured shape for it, else the generic `iq::qmv`. `LB_Q4_SPANS=0`: always the generic one.
    #[allow(clippy::too_many_arguments)]
    fn iq_mv(&self, m: &IqMat, x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) {
        let j = spans::Job { x, x_len, x_off, x_stride: 0, x_div: 1, out, out_len, o_off, o_stride: m.rows, nk: 1, act: 0, xscale: 1.0, experts: None };
        match spans::pick(&self.gpu, m, &j) {
            Some(shape) => spans::launch(&self.gpu, m, &j, shape),
            None => iq::qmv(&self.gpu, &self.tab, m, x, x_len, x_off, out, out_len, o_off),
        }
    }
    /// The matrices `ws` of layer `il` on one input, outputs one after the other from `o_off`: one launch when they are stored as
    /// one, else one each. Returns the rows written.
    #[allow(clippy::too_many_arguments)]
    fn mv_many(&self, il: usize, kind: u8, ws: &[&QuantMat<'_>], x: &Handle, x_len: usize, x_off: usize, out: &Handle, out_len: usize, o_off: usize) -> usize {
        match self.stacks.get(&(il, kind)) {
            Some(Dense::Iq(m)) => {
                self.iq_mv(m, x, x_len, x_off, out, out_len, o_off);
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
    /// The RAM tier: every expert's rows shared out over the sockets, each socket's beside it; its threads also compute the experts
    /// of the file tier, from wherever their bytes are.
    bank: HostBank,
    shards: Vec<Shard>,
    /// asked for the experts of the file tier first
    far: Option<Far>,
    direct: bool,
    /// The file tier computes straight from the mapped file (what is in the page cache costs no copy; the rest the kernel reads
    /// from the disk when touched). Off with `direct` or another folder: then an expert is read into memory first.
    mapped: bool,
    /// the card of each layer
    layer_card: Vec<usize>,
    /// per delta layer: the convolution's weights a tap (`host::conv_taps`)
    taps: Vec<Vec<f32>>,
    /// What a token goes through, in order: before the first layer of a card its entry there, then each layer.
    stages: Vec<Stage>,
    /// How many of them are the trunk's; the rest are the draft block's.
    trunk: usize,
    /// per layer: its mixer runs on its card (the host does not go on with the layer's products on its input)
    net_on_card: Vec<bool>,
    /// per layer: its attention runs on its card (`net_on_card` is set too)
    cells_on_card: Vec<bool>,
}

/// A step of a token's way: the first products of a run of layers on a card (the host makes the layer's input from its
/// streams), or a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    Entry(usize),
    Layer(usize),
}

/// What a sequence has built up in ONE layer (`State`'s parts of that layer): tokens at different layers are worked on side by
/// side, each with its layer's.
struct LayerState<'s> {
    conv: &'s mut Vec<f32>,
    s: &'s mut Vec<f32>,
    kc: &'s mut crate::cells::Cells,
    vc: &'s mut crate::cells::Cells,
    ik: &'s mut crate::cells::Cells,
}

/// A token on its way through the layers.
struct Flight {
    /// the host's copy of the residual streams at the token's place
    streams: Vec<f32>,
    carry: Carry,
    /// its next stage, an index into `HostSide::stages`
    pos: usize,
    /// the stage it ends before
    end: usize,
    /// its place in the sequence (for the routing scrape)
    at: usize,
    want_logits: bool,
}

/// What the host worked out of a token's stage before the trip: what to send, where it lies in the token's part, and what the
/// card is to launch.
enum Work {
    Entry { il: usize, hin: Vec<f32>, moe: bool },
    Layer(Box<LayerWork>),
}

struct LayerWork {
    il: usize,
    hin: Vec<f32>,
    ids: Vec<u32>,
    /// the mixer's output in `hin`; `None`: the card made it itself
    y_at: Option<usize>,
    /// the feed-forward's read: base, norm weight, and what the mixer's update weighs
    ffn: Option<(usize, usize, f32)>,
    /// the routed experts: the narrow input, the processor's sum, the norm weight and the weights in `hin`; how many the card does
    moe: Option<(usize, usize, usize, usize, usize)>,
    /// the read after the layer (the next layer's mixer input, or the head's): base, norm weight, the updates' weights
    follow: Option<(usize, usize, Terms)>,
    /// the next layer's router input, the same way
    router: Option<(usize, usize, Terms)>,
    next_here: bool,
    head: bool,
    /// the streams after the mixer's write, less the update
    ms: Vec<f32>,
    pre: Option<MoePre>,
}

/// `Bufs::ids` for a block of tokens: (slot in the bank, token) of every picked expert on the card, one token's behind the other's; from
/// `2 * MAX_K` a token on the same with 0 for the token (on the way down every expert has an input of its own); from `4 * MAX_K` a token on
/// every token's first expert in that list and how many it has.
fn block_ids(works: &[&Work]) -> Vec<u32> {
    let t = works.len();
    let mut ids = vec![0u32; t * IDS];
    let mut at = 0;
    for (k, w) in works.iter().enumerate() {
        let Work::Layer(l) = w else { continue };
        let hot = w.n_hot();
        for j in 0..hot {
            ids[2 * (at + j)] = l.ids[2 * j];
            ids[2 * (at + j) + 1] = k as u32;
            ids[2 * MAX_K * t + 2 * (at + j)] = l.ids[2 * j];
        }
        ids[4 * MAX_K * t + 2 * k] = at as u32;
        ids[4 * MAX_K * t + 2 * k + 1] = hot as u32;
        at += hot;
    }
    ids
}

impl Flight {
    /// The narrow input of its layer's routed experts.
    fn narrow(&self) -> &[f32] {
        self.carry.router.as_ref().map_or(&[], |r| r.1.as_slice())
    }
}

impl Work {
    /// Its picked experts on the card.
    fn n_hot(&self) -> usize {
        match self {
            Work::Layer(w) => w.moe.map_or(0, |m| m.4),
            _ => 0,
        }
    }
    fn layer(&self) -> usize {
        match self {
            Work::Entry { il, .. } => *il,
            Work::Layer(w) => w.il,
        }
    }
    fn hin(&self) -> &[f32] {
        match self {
            Work::Entry { hin, .. } => hin,
            Work::Layer(w) => &w.hin,
        }
    }
}

/// What a trip brings back for the next layer: its mixer's products on its input and, for an expert layer, the router's scores
/// and the narrow input.
struct Carry {
    group: Vec<Vec<f32>>,
    router: Option<(Vec<f32>, Vec<f32>)>,
    /// the card went on through the layer's mixer itself: the mixer's output lies in its `y`
    mixed: bool,
    /// what the token left in the cache of an attention layer the card did itself: key, value, indexer key
    cell: Vec<f32>,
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
    pipe: usize,
    block: usize,
    /// the longest text, where the room for it was kept from the start: the cells never grow past it. And the cells there were at the start.
    ctx: Option<usize>,
    cells0: usize,
    /// two sets of blocks take turns (`LB_NC_OVERLAP=0`: one)
    overlap: bool,
    /// a card starts on a trip before the processor has its experts (`LB_NC_SPLIT_TRIP=0`: after)
    split: bool,
    /// Where the picks of real use are written (`layer expert count`, the form `tiers::parse_counts` reads), and how many tokens
    /// have run since the last write.
    count_out: Option<PathBuf>,
    since_write: usize,
    latent: usize,
    stats: Arc<Mutex<Stats>>,
    /// a checking pass is under way: the delta-net layers keep what undoes it
    checking: bool,
    checked: Option<Checked>,
}

fn key(w: &QuantMat<'_>) -> usize {
    w.bytes.as_ptr() as usize
}

/// The products of a layer's mixer on the layer's input, in the order the host gets them back.
fn group_ws<'m, 'a>(l: &'m Layer<'a>) -> Vec<&'m QuantMat<'a>> {
    match &l.mixer {
        MixerW::Delta(d) => vec![&d.wq, &d.wk, &d.wv, &d.beta, &d.alpha, &d.wg],
        // the indexer's raw key as the fourth: it meets the same input
        MixerW::Attn(a) => vec![&a.wq, &a.wk, &a.wv, &a.idx.attn_k],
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

/// The dense products of a token, each kind once: a name, how many the model has, and the matrix as a card holds it (matrices that meet one input
/// lie one behind the other in `room`).
pub fn dense_kinds<'r>(m: &'r Model<'_>, room: &'r mut Vec<Vec<u8>>) -> Vec<(String, usize, QuantMat<'r>)> {
    // (name, matrices of one launch)
    let mut all: Vec<(String, Vec<&QuantMat<'_>>)> = Vec::new();
    for (il, l) in m.w.layers.iter().enumerate() {
        for (what, ws) in [("on the mixer's input", group_ws(l)), ("on the router's input", router_ws(l))] {
            if ws.len() > 1 && ws.iter().all(|w| w.ty == ws[0].ty && w.cols == ws[0].cols) {
                all.push((format!("layer {il} {what}"), ws));
            } else {
                all.extend(ws.into_iter().map(|w| (format!("layer {il} {what}"), vec![w])));
            }
        }
        let mut rest = vec![wo_of(l)];
        match &l.ffn {
            FfnW::None => {}
            FfnW::Dense { up, down, .. } => rest.extend([up, down]),
            FfnW::Moe { moe, .. } => rest.extend([&moe.up_shexp, &moe.down_shexp, &moe.latent_up]),
        }
        all.extend(rest.into_iter().map(|w| (format!("layer {il}"), vec![w])));
    }
    all.push(("the head".into(), vec![&m.w.output]));
    let mut kinds: Vec<(String, usize, lb_gguf::GgmlType, usize, usize)> = Vec::new();
    for (name, ws) in all {
        let (ty, rows, cols) = (ws[0].ty, ws.iter().map(|w| w.rows).sum::<usize>(), ws[0].cols);
        match kinds.iter_mut().find(|k| (k.2, k.3, k.4) == (ty, rows, cols)) {
            Some(k) => k.1 += 1,
            None => {
                room.push(ws.iter().flat_map(|w| w.bytes.iter().copied()).collect());
                kinds.push((name, 1, ty, rows, cols));
            }
        }
    }
    kinds.into_iter().zip(room.iter()).map(|((name, n, ty, rows, cols), b)| (name, n, QuantMat::new(ty, rows, cols, b))).collect()
}

/// Words of the vocabulary the draft block guesses from, the first ones: a tokenizer gives the common pieces the low numbers, and a guess need
/// not be exact (the trunk's own head, over all words, decides). `LB_NC_DRAFT_VOCAB`; default a quarter.
pub fn draft_vocab(n_vocab: usize) -> usize {
    std::env::var("LB_NC_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(n_vocab / 4).clamp(1, n_vocab)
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
        // `nl`: the trunk's layers; a draft block is one more, on the last card
        let (n, lat, nl, all) = (c.n_embd, c.latent, c.n_layer, m.w.layers.len());
        // the buffers of a one-trip layer: sized by the largest of each kind in this model
        let max_y = m.w.layers.iter().map(|l| wo_of(l).cols).max().unwrap_or(n);
        let max_g = m.w.layers.iter().map(|l| group_ws(l).iter().map(|w| w.rows).sum::<usize>()).max().unwrap_or(0);
        let max_ff = m.w.layers.iter().map(|l| match &l.ffn { FfnW::None => 0, FfnW::Dense { up, .. } => up.rows, FfnW::Moe { moe, .. } => moe.up_shexp.rows }).max().unwrap_or(0).max(1);
        let exp_ff = m.w.layers.iter().filter_map(|l| if let FfnW::Moe { moe, .. } = &l.ffn { Some(moe.ff) } else { None }).max().unwrap_or(1);
        let (r_at, nar_at) = (3 * n + max_g, 3 * n + max_g + c.n_expert);
        let shape = DeltaShape { heads: c.groups, d: c.d_state, v: c.d_value, r: c.updates, kd: c.d_conv, decay_min: c.decay_min, eps: c.eps };
        let delta_on_card = k.delta_on_card && k.chain && k.dense;
        let (hin_len, out_len) = (max_y.max(2 * n) + 6 * n + 3 * lat + MAX_K, nar_at + lat);
        let budget: Vec<usize> = k.card_mb.iter().map(|mb| mb << 20).collect();
        // 0. which card runs which layer: runs of layers, by `split` or in proportion to the budgets
        let mut first = vec![0usize];
        if !k.split.is_empty() {
            if k.split.len() + 1 != gpus.len() || k.split.windows(2).any(|w| w[0] >= w[1]) || k.split.iter().any(|&f| f == 0 || f >= nl) {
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
        let layer_card: Vec<usize> = (0..all).map(|il| first.iter().rposition(|&f| f <= il).unwrap()).collect();
        loaded.first_layer = first;
        let mut cards: Vec<Card> = gpus
            .into_iter()
            .enumerate()
            .map(|(ci, gpu)| {
                let (tab, ids, zero) = (iq::tables(&gpu), gpu.upload_u32(vec![0u32; 2 * MAX_K]), gpu.upload_u32(vec![0u32; 2]));
                let z = |len: usize| gpu.upload_f32(&vec![0f32; len]);
                let mine: Vec<usize> = (0..all).filter(|&il| layer_card[il] == ci).collect();
                let block = if delta_on_card && k.block >= BLOCK_MIN { k.block } else { 0 };
                let parts = (mine.len() + 1).max(block);
                // tokens of a pass whose logits are asked for: the last, or in a checking pass all
                let heads = if block > 0 { few::MOST.min(block) } else { 1 };
                let (h_len, hx_len, ys_len, mx_len, y_len) = (max_ff, MAX_K * exp_ff, MAX_K * lat, shape.channels(), max_y.max(shape.heads * shape.v));
                let lb = mine.iter().map(|&il| (il, LBufs { cur: z(n), h: z(h_len), hx: z(hx_len), ys: z(ys_len), lat: z(lat), nxt: z(n), rt: z(n), mx: z(mx_len), y: z(y_len) })).collect();
                let zb = |len: usize| z(block * len);
                let mut blk = Vec::new();
                if block > 0 {
                    let one = LBufs { cur: zb(n), h: zb(h_len), hx: zb(hx_len), ys: zb(ys_len), lat: zb(lat), nxt: zb(n), rt: zb(n), mx: zb(mx_len), y: zb(y_len) };
                    blk.push(LBufs { y: zb(y_len), ..one.clone() });
                    blk.push(one);
                }
                let sets = if !(k.chain && k.dense && quick_wanted()) { 0 } else if block > 0 { 2 } else { 1 };
                let quick: Vec<Quick> = (0..sets).map_while(|_| Quick::new(&gpu, parts * hin_len, parts * IDS, parts * out_len + heads * c.n_vocab)).collect();
                let quick = if quick.len() == sets { quick } else { Vec::new() };
                loaded.quick.push(!quick.is_empty());
                let (hin, sent) = quick.first().map_or_else(|| (z(parts * hin_len), gpu.upload_u32(vec![0u32; parts * IDS])), |q| (q.hin.h.clone(), q.ids.h.clone()));
                let bufs = Bufs { parts, quick, hin, hin_len, ids: sent, out: z(parts * out_len), out_len, r_at, nar_at, logits: z(heads * c.n_vocab), heads, h_len, hx_len, ys_len, mx_len, y_len, lb, blk };
                Card { no: ci, tune: Tune::of(&gpu), gpu, tab, inputs: HashMap::new(), ids, zero, hbuf: HashMap::new(), dense: HashMap::new(), stacks: HashMap::new(), nets: HashMap::new(), mqas: HashMap::new(), mqa_room: None, kept: HashMap::new(), guess: None, banks: HashMap::new(), bufs }
            })
            .collect();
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
            if all > nl {
                let card = &mut cards[layer_card[nl]];
                card.guess = card.dense.get(&key(&m.w.output)).map(|d| d.view(0, draft_vocab(c.n_vocab)));
            }
            for (ci, card) in cards.iter().enumerate() {
                card.gpu.sync().map_err(|e| format!("card {ci} after the dense matrices: {e}"))?;
            }
        }
        // 2. the experts: a layer's on the layer's card with what is left of its budget, then RAM, then the file
        let (layers, expert_bytes) = expert_layers(m);
        if !k.expert_mb.is_empty() && k.expert_mb.len() != cards.len() {
            return Err(format!("{} cards, {} expert budgets", cards.len(), k.expert_mb.len()));
        }
        let mqa = MqaShape { heads: c.n_head, head_dim: c.head_dim, idx_heads: c.idx_heads, idx_dim: c.idx_dim, top_k: c.idx_top_k, n, eps: c.eps_ln };
        let attn_on_card = delta_on_card && k.attn_on_card && mqa.ok();
        // what a card still has to take beside experts: the delta-nets' state (and its copy), the attention layers with `cap` cells
        let beside = |ci: usize, cap: usize| -> usize {
            let here = |il: &usize| layer_card[*il] == ci;
            let nets = m.w.layers.iter().enumerate().filter(|(il, l)| delta_on_card && here(il) && matches!(l.mixer, MixerW::Delta(_))).count();
            let attn: Vec<usize> = m.w.layers.iter().enumerate().take(nl).filter(|(il, l)| attn_on_card && here(il) && matches!(l.mixer, MixerW::Attn(_))).map(|(il, _)| il).collect();
            let block = cards[ci].bufs.blk.first().map_or(1, |_| k.block);
            nets * 4 * (2 * (shape.conv_len() + shape.state_len()) + cards[ci].bufs.heads * cards[ci].bufs.out_len)
                + attn.iter().map(|&il| if let MixerW::Attn(a) = &m.w.layers[il].mixer { a.idx.attn_q.bytes.len() } else { 0 }).sum::<usize>()
                + if attn.is_empty() { 0 } else { attn.len() * Mqa::bytes(cap) + MqaRoom::bytes(&mqa, block, cap) }
        };
        // sized by the engine: what each card has free now, less all that and the room for the work
        let mut planned: Vec<Option<(usize, usize)>> = vec![None; cards.len()];
        let mut sized: Vec<usize> = Vec::new();
        if let Some(room) = &k.auto {
            for ci in 0..cards.len() {
                cards[ci].gpu.sync()?;
                sized.push(match cards[ci].gpu.free_memory() {
                    Some((free, all)) => {
                        let (keep, all_ctx) = (if ci == 0 { room.first_mb } else { room.other_mb } * 1_000_000, beside(ci, mqa_ops::cells_for(room.ctx, 0)));
                        let e = free.saturating_sub(keep + all_ctx);
                        eprintln!("nanochonk: card {ci}: {} of {} MB free before the experts; {} MB for {} tokens of context, {} MB for the work: {} MB for experts", free / 1_000_000, all / 1_000_000, all_ctx / 1_000_000, room.ctx, keep / 1_000_000, e / 1_000_000);
                        planned[ci] = Some((free, beside(ci, mqa_ops::cells_for(k.cells, 0))));
                        e
                    }
                    None => {
                        eprintln!("nanochonk: card {ci} does not say what it has free: experts by LB_NC_CARD_MB");
                        budget[ci].saturating_sub(loaded.dense_bytes[ci])
                    }
                });
            }
        }
        let left: Vec<usize> = (0..cards.len()).map(|i| if !sized.is_empty() { sized[i] } else if k.expert_mb.is_empty() { budget[i].saturating_sub(loaded.dense_bytes[i]) } else { k.expert_mb[i] << 20 }).collect();
        let home: HashMap<usize, usize> = layers.iter().map(|&il| (il, layer_card[il])).collect();
        let plan = tiers::plan_at(&layers, c.n_expert, expert_bytes, &left, if k.share.is_some() { usize::MAX } else { k.ram_mb << 20 }, counts, &home);
        // the RAM tier's experts, by the plan
        let mut in_ram: Vec<(usize, usize)> = Vec::new();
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
                    in_ram.push((il, e));
                    loaded.ram_bytes += expert_bytes;
                }
                if *p == Place::Disk {
                    loaded.file_tier.push((il, e));
                }
            }
        }
        loaded.experts_on_card = plan.on_card.clone();
        loaded.experts_in_ram = plan.in_ram;
        loaded.experts_on_disk = plan.on_disk;
        // the RAM tier, and the threads that compute what no card holds
        let expert = |il: usize, e: usize| -> Option<[&[u8]; 3]> {
            let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { return None };
            Some([&[], sub(&moe.up_exps, e * moe.ff, moe.ff).bytes, sub(&moe.down_exps, e * lat, lat).bytes])
        };
        let expert_shape = layers
            .first()
            .and_then(|&il| if let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn { Some(Shape { gate: None, up: Mat { ty: moe.up_exps.ty, rows: moe.ff, cols: lat }, down: Mat { ty: moe.down_exps.ty, rows: lat, cols: moe.ff }, act: Act::ReluSqr(c.relu_clamp) }) } else { None })
            .ok_or("no expert layers")?;
        let cold_threads = if k.cold_threads > 0 { k.cold_threads } else { (std::thread::available_parallelism().map_or(4, |n| n.get()) / 4).max(1) };
        let spin = std::time::Duration::from_millis(5);
        let bank = if let Some(file) = &k.share {
            // all experts in the model's order, also those on this card: another engine has others on its card
            let keys: Vec<(u16, u16)> = layers.iter().flat_map(|&il| (0..c.n_expert).map(move |e| (il as u16, e as u16))).collect();
            let mut model = lb_expert_host::model::fingerprint_of(g).to_vec();
            m.draft.iter().for_each(|d| model.extend(lb_expert_host::model::fingerprint_of(d.file)));
            let (bank, others) = HostBank::shared(expert_shape, &keys, cold_threads, spin, file, &model, |(il, e)| expert(il as usize, e as usize))?;
            loaded.shared_with = Some(others);
            loaded.ram_bytes = bank.bytes();
            bank
        } else {
            let mut bank = HostBank::new(expert_shape, in_ram.len(), cold_threads, spin)?;
            bank.fill(in_ram.iter().filter_map(|&(il, e)| expert(il, e).map(|p| ((il as u16, e as u16), p))))?;
            bank
        };
        // 3. the file tier: the shards of the weight file, opened for reading at an offset
        let mut shards = Vec::new();
        let draft = m.draft.as_ref().map(|d| d.file);
        for (sh, path, own) in g.shards.iter().zip(&g.paths).map(|(s, p)| (s, p, true)).chain(draft.iter().flat_map(|d| d.shards.iter().zip(&d.paths)).map(|(s, p)| (s, p, false))) {
            let path = match &k.disk_dir {
                Some(dir) if own => dir.join(path.file_name().ok_or("a shard without a file name")?),
                _ => path.clone(),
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
                let mut net = DeltaNet::new(&card.gpu, shape, &taps[il], &d.dt_b, &d.a, &d.norm)?;
                net.lanes = card.tune.delta_lanes.min(128);
                if card.bufs.heads > 1 {
                    let z = |len: usize| card.gpu.upload_f32(&vec![0f32; len]);
                    card.kept.insert(il, Kept { conv: z(shape.conv_len()), state: z(shape.state_len()), out: z(card.bufs.heads * card.bufs.out_len) });
                }
                card.nets.insert(il, net);
            }
        }
        // the trunk's attention (the draft block's cells are made by the processor, from what the head read)
        if attn_on_card {
            for (il, l) in m.w.layers.iter().enumerate().take(nl) {
                let MixerW::Attn(a) = &l.mixer else { continue };
                let card = &mut cards[layer_card[il]];
                // the kernels find the four products one behind the other, in this order
                if group_ws(l).iter().map(|w| w.rows).collect::<Vec<_>>() != [mqa_ops::Q, mqa_ops::HD, mqa_ops::HD, mqa_ops::ID] {
                    return Err(format!("layer {il}: its products do not have the attention's sizes ({mqa:?})"));
                }
                let w = &a.idx.attn_q;
                if !card.dense.contains_key(&key(w)) {
                    let mat = if card.tune.q8_lanes > 0 && w.ty == lb_gguf::GgmlType::Q8_0 && w.cols % 32 == 0 { Dense::Q8(Q8Mat::upload(&card.gpu, w, 1)?) } else { Dense::Iq(IqMat::upload(&card.gpu, w.ty, w.rows, w.cols, w.bytes)?) };
                    card.dense.insert(key(w), mat);
                    loaded.dense_bytes[layer_card[il]] += w.bytes.len();
                }
                let mut proj = vec![0f32; a.idx.proj.rows * n];
                proj.chunks_exact_mut(n).enumerate().for_each(|(r, o)| a.idx.proj.dequant_row(r, o));
                let cap = mqa_ops::cells_for(k.cells, 0);
                card.mqas.insert(il, Mqa::new(&card.gpu, mqa, [&a.idx.q_norm, &a.idx.q_norm_b, &proj, &a.idx.k_norm, &a.idx.k_norm_b], cap)?);
                if card.mqa_room.is_none() {
                    card.mqa_room = Some(MqaRoom::new(&card.gpu, &mqa, card.bufs.blk.first().map_or(1, |_| k.block), cap));
                }
            }
        }
        for (ci, p) in planned.iter().enumerate() {
            let Some((free, others)) = p else { continue };
            cards[ci].gpu.sync()?;
            if let Some((now, _)) = cards[ci].gpu.free_memory() {
                loaded.over_plan = loaded.over_plan.max(free.saturating_sub(now).saturating_sub(loaded.expert_bytes[ci] + others));
            }
        }
        loaded.load_s = t0.elapsed().as_secs_f64();
        loaded.chain = k.chain && k.dense;
        loaded.delta_on_card = delta_on_card;
        let stats = Arc::new(Mutex::new(Stats::default()));
        let mut stages = Vec::new();
        for il in 0..nl {
            if il == 0 || layer_card[il] != layer_card[il - 1] {
                stages.push(Stage::Entry(il));
            }
            stages.push(Stage::Layer(il));
        }
        let trunk = stages.len();
        (nl..all).for_each(|il| stages.extend([Stage::Entry(il), Stage::Layer(il)]));
        let cells_on_card: Vec<bool> = (0..all).map(|il| cards[layer_card[il]].mqas.contains_key(&il)).collect();
        let net_on_card: Vec<bool> = (0..all).map(|il| cells_on_card[il] || cards[layer_card[il]].nets.contains_key(&il)).collect();
        loaded.attn_on_card = cells_on_card.contains(&true);
        let far = k.far.clone().map(|f| Far::new(f, lb_expert_host::model::fingerprint_of(g), lat));
        loaded.far = far.as_ref().map_or(String::new(), |f| f.line());
        let host = HostSide { simd: kern::simd(), plan, bank, shards, far, direct: k.direct, mapped: !k.direct && k.disk_dir.is_none(), layer_card, taps, stages, trunk, net_on_card, cells_on_card };
        Ok((DevEngine { cards, host, chain: loaded.chain, owner: 0, stamp: 0, owner_saved: false, stash: Vec::new(), delta_on_card, pipe: k.pipe.max(1), ctx: k.auto.map(|r| r.ctx), cells0: mqa_ops::cells_for(k.cells, 0), block: if delta_on_card && k.block >= BLOCK_MIN { k.block } else { 0 }, overlap: !std::env::var("LB_NC_OVERLAP").is_ok_and(|v| v == "0"), split: !std::env::var("LB_NC_SPLIT_TRIP").is_ok_and(|v| v == "0"), count_out: None, since_write: 0, latent: lat, stats: stats.clone(), checking: false, checked: None }, loaded, stats))
    }

    /// One expert on the processor from the bytes of its two matrices.
    fn cpu_expert(m: &Moe<'_>, latent: usize, up: &[u8], down: &[u8], narrow: &[f32], clamp: f32) -> Vec<f32> {
        let mut h = cpu_mv(&QuantMat::new(m.up_exps.ty, m.ff, latent, up), narrow);
        math::relu_sqr(&mut h, clamp);
        cpu_mv(&QuantMat::new(m.down_exps.ty, latent, m.ff, down), &h)
    }

    /// Queue on `card` what `work` asks for; the token's part is number `k` of this step's parts on the card. Parts are queued
    /// oldest token first: a layer's work reads what the layer before made for THIS token a step ago (the delta-net's output)
    /// before the layer before overwrites it for the next token.
    /// `at`: the token's place in the sequence.
    fn queue_work(&self, card: &Card, m: &Model<'_>, work: &Work, k: usize, at: usize, part: Part) -> R<()> {
        let c = &m.cfg;
        let (n, lat, eps) = (c.n_embd, c.latent, c.eps);
        let (g, b) = (&card.gpu, &card.bufs);
        let (hin_all, out_all) = (b.parts * b.hin_len, b.parts * b.out_len);
        let (hb, ob, ib) = (k * b.hin_len, k * b.out_len, k * 2 * MAX_K);
        let (u_at, f_at, wide_at, g_at) = (ob, ob + n, ob + 2 * n, ob + 3 * n);
        let il = work.layer();
        let l = &m.w.layers[il];
        let lb = b.lb.get(&il).ok_or_else(|| format!("layer {il} is not on this card"))?;
        let done = |what: &'static str| card.tick(what);
        if prof::deep() {
            card.gpu.sync()?;
            prof::tick(card.no, None);
            card.gpu.sync()?;
            prof::tick(card.no, Some("nothing"));
        }
        let w = match work {
            Work::Entry { .. } if part == Part::First => return Ok(()),
            Work::Entry { moe, .. } => {
                // the host sent the layer's input at 0 and its router's at n
                card.mv_many(il, GROUP, &group_ws(l), &b.hin, hin_all, hb, &b.out, out_all, g_at);
                if let Some(net) = card.nets.get(&il) {
                    net.step(g, &b.out, out_all, g_at, &lb.mx, b.mx_len, &lb.y, b.y_len);
                }
                card.attend(m, il, 1, at, (&b.out, out_all, g_at, b.out_len), (&b.hin, hin_all, hb, b.hin_len), &lb.y, b.y_len)?;
                if *moe {
                    card.mv_many(il, ROUTER, &router_ws(l), &b.hin, hin_all, hb + n, &b.out, out_all, ob + b.r_at);
                }
                return Ok(());
            }
            Work::Layer(w) => w,
        };
        if part != Part::Second {
            match w.y_at {
                Some(at) => card.mv_at(key(wo_of(l)), &b.hin, hin_all, hb + at, &b.out, out_all, u_at),
                None => card.mv_at(key(wo_of(l)), &lb.y, b.y_len, 0, &b.out, out_all, u_at),
            };
            done("mixer's output product");
            if let Some((fb_at, fn_at, c_fu)) = w.ffn {
                ops::affine_norm(g, &b.hin, hin_all, (hb + fb_at, hb + fn_at), &b.out, out_all, &Terms { off: [u_at, 0, 0], coef: [c_fu, 0.0, 0.0] }, &lb.cur, n, 0, n, eps);
                done("norm");
                let (up, down) = match &l.ffn {
                    FfnW::Dense { up, down, .. } => (up, down),
                    FfnW::Moe { moe, .. } => (&moe.up_shexp, &moe.down_shexp),
                    FfnW::None => return Err(format!("layer {il}: a feed-forward read without a feed-forward")),
                };
                let ff = card.mv_at(key(up), &lb.cur, n, 0, &lb.h, b.h_len, 0);
                done("feed-forward up");
                ops::relu_sqr(g, &lb.h, b.h_len, 0, ff, c.relu_clamp);
                done("relu");
                card.mv_at(key(down), &lb.h, b.h_len, 0, &b.out, out_all, f_at);
                done("feed-forward down");
            }
            if let (Some((nar_at, _, _, _, n_hot)), FfnW::Moe { moe, .. }) = (w.moe, &l.ffn) {
                if n_hot > 0 {
                    let bank = card.banks.get(&il).ok_or_else(|| format!("layer {il}: experts planned on a card that has no bank"))?;
                    let (ff, ids) = (moe.ff, (&b.ids, b.parts * IDS, ib));
                    bank.up.go(g, &b.hin, hin_all, (hb + nar_at, 0, 1), &lb.hx, b.hx_len, (0, ff), n_hot, ids, card.tune.mx(&bank.up, n_hot), card.tune.mx_sub && bank.up.sub_ok(g));
                    done("experts up");
                    ops::relu_sqr(g, &lb.hx, b.hx_len, 0, n_hot * ff, c.relu_clamp);
                    done("relu, experts");
                    bank.down.go(g, &lb.hx, b.hx_len, (0, ff, 1), &lb.ys, b.ys_len, (0, lat), n_hot, ids, card.tune.mx(&bank.down, n_hot), card.tune.mx_sub && bank.down.sub_ok(g));
                    done("experts down");
                }
            }
        }
        if part == Part::First {
            return Ok(());
        }
        if let (Some((_, cs_at, rn_at, wt_at, n_hot)), FfnW::Moe { moe, .. }) = (w.moe, &l.ffn) {
            ops::wsum_norm(g, &b.hin, hin_all, (hb + cs_at, hb + rn_at, hb + wt_at), &lb.ys, b.ys_len, n_hot, &lb.lat, lat, eps);
            done("experts' sum");
            card.mv_at(key(&moe.latent_up), &lb.lat, lat, 0, &b.out, out_all, wide_at);
            done("widening");
        }
        // the updates lie in this token's part of `out`
        let here = |t: &Terms| Terms { off: [t.off[0] + ob, t.off[1] + ob, t.off[2] + ob], coef: t.coef };
        if let Some((nb_at, nn_at, terms)) = &w.follow {
            ops::affine_norm(g, &b.hin, hin_all, (hb + nb_at, hb + nn_at), &b.out, out_all, &here(terms), &lb.nxt, n, 0, n, eps);
            done("norm");
            if w.next_here {
                let nx = &m.w.layers[il + 1];
                card.mv_many(il + 1, GROUP, &group_ws(nx), &lb.nxt, n, 0, &b.out, out_all, g_at);
                done(if card.nets.contains_key(&(il + 1)) { "mixer's products (delta-net)" } else { "mixer's products (attention)" });
                if let Some(net) = card.nets.get(&(il + 1)) {
                    let lbn = b.lb.get(&(il + 1)).ok_or_else(|| format!("layer {} is not on this card", il + 1))?;
                    net.step(g, &b.out, out_all, g_at, &lbn.mx, b.mx_len, &lbn.y, b.y_len);
                    done("delta-net step");
                } else if card.mqas.contains_key(&(il + 1)) {
                    let lbn = b.lb.get(&(il + 1)).ok_or_else(|| format!("layer {} is not on this card", il + 1))?;
                    card.attend(m, il + 1, 1, at, (&b.out, out_all, g_at, b.out_len), (&lb.nxt, n, 0, n), &lbn.y, b.y_len)?;
                    done("attention");
                }
            }
            if let (true, Some(guess)) = (w.head && il >= c.n_layer, &card.guess) {
                card.mv_of(guess, &lb.nxt, n, 0, &b.logits, b.heads * c.n_vocab, 0);
                done("the draft block's head");
            } else if w.head {
                card.mv_at(key(&m.w.output), &lb.nxt, n, 0, &b.logits, b.heads * c.n_vocab, 0);
                done("head");
            }
        }
        if let Some((rb_at, rnorm_at, rterms)) = &w.router {
            ops::affine_norm(g, &b.hin, hin_all, (hb + rb_at, hb + rnorm_at), &b.out, out_all, &here(rterms), &lb.rt, n, 0, n, eps);
            done("norm");
            card.mv_many(il + 1, ROUTER, &router_ws(&m.w.layers[il + 1]), &lb.rt, n, 0, &b.out, out_all, ob + b.r_at);
            done("router");
        }
        Ok(())
    }

    /// The launches of a trip for a block of tokens at the same layer: those of `queue_work`, each for all tokens at once. Token `k`'s part of
    /// `hin` and `out` is the `k`-th, as there; what differs a token (bases, weights, picked experts) lies there and in `ids`
    /// ([`block_ids`]), what the layer sets (coefficients, norm weights) is the same for all. `turn`: which of the two sets of blocks.
    /// `at0`: the place of the block's first token in the sequence.
    fn queue_block(&self, card: &Card, m: &Model<'_>, works: &[&Work], turn: usize, at0: usize, part: Part) -> R<()> {
        let c = &m.cfg;
        let (n, lat, eps, t) = (c.n_embd, c.latent, c.eps, works.len());
        let (g, b) = (&card.gpu, &card.bufs);
        let (hin_h, ids_h) = b.sent(turn);
        let (hin_all, out_all) = (b.parts * b.hin_len, b.parts * b.out_len);
        let (f_at, wide_at, g_at) = (n, 2 * n, 3 * n);
        let il = works[0].layer();
        let l = &m.w.layers[il];
        let k = b.blk.get(turn).ok_or("a block of tokens on a card without room for one")?;
        if t > self.block || works.iter().any(|w| w.layer() != il) {
            return Err(format!("layer {il}: a block of {t} tokens at one layer, room for {}", self.block));
        }
        let hin = |at: usize| (hin_h, hin_all, at, b.hin_len);
        let out = |at: usize| (&b.out, out_all, at, b.out_len);
        let (hs, os) = ((hin_h, hin_all, b.hin_len), (&b.out, out_all, b.out_len));
        let done = |what: &'static str| card.tick(what);
        if prof::deep() {
            card.gpu.sync()?;
            prof::tick(card.no, None);
        }
        let products = |il: usize, x: (&Handle, usize, usize, usize)| -> R<()> {
            card.mm_many(il, GROUP, &group_ws(&m.w.layers[il]), t, x, out(g_at));
            done(if card.nets.contains_key(&il) { "mixer's products (delta-net)" } else { "mixer's products (attention)" });
            if let Some(net) = card.nets.get(&il) {
                if let (true, Some(kept)) = (self.checking, card.kept.get(&il)) {
                    let (conv, state) = (net.shape.conv_len(), net.shape.state_len());
                    g.ik_copy(&net.conv, (conv, 0), &kept.conv, (conv, 0), conv);
                    g.ik_copy(&net.state, (state, 0), &kept.state, (state, 0), state);
                    g.ik_copy(&b.out, (out_all, 0), &kept.out, (b.heads * b.out_len, 0), t * b.out_len);
                    done("kept for a way back");
                }
                net.steps(g, t, &b.out, out_all, (g_at, b.out_len), &k.mx, self.block * b.mx_len, &k.y, self.block * b.y_len);
                done("delta-net step");
            }
            if card.mqas.contains_key(&il) {
                card.attend(m, il, t, at0, out(g_at), x, &k.y, self.block * b.y_len)?;
                done("attention");
            }
            Ok(())
        };
        let w = match works[0] {
            Work::Entry { .. } if part == Part::First => return Ok(()),
            Work::Entry { moe, .. } => {
                products(il, hin(0))?;
                if *moe {
                    card.mm_many(il, ROUTER, &router_ws(l), t, hin(n), out(b.r_at));
                }
                return Ok(());
            }
            Work::Layer(w) => w,
        };
        let ids_all = b.parts * IDS;
        if part != Part::Second {
            let wo = &card.dense[&key(wo_of(l))];
            match w.y_at {
                Some(at) => card.mm(wo, t, hin(at), out(0)),
                // the card's own mixer leaves its rows one behind the other
                None => card.mm(wo, t, (&k.y, self.block * b.y_len, 0, wo_of(l).cols), out(0)),
            };
            done("mixer's output product");
            if let Some((fb_at, fn_at, c_fu)) = w.ffn {
                ops::affine_norm_rows(g, t, hs, (fb_at, fn_at), os, &Terms { off: [0; 3], coef: [c_fu, 0.0, 0.0] }, &k.cur, self.block * n, 0, n, eps);
                done("norm");
                let (up, down) = match &l.ffn {
                    FfnW::Dense { up, down, .. } => (up, down),
                    FfnW::Moe { moe, .. } => (&moe.up_shexp, &moe.down_shexp),
                    FfnW::None => return Err(format!("layer {il}: a feed-forward read without a feed-forward")),
                };
                let ff = up.rows;
                card.mm(&card.dense[&key(up)], t, (&k.cur, self.block * n, 0, n), (&k.h, self.block * b.h_len, 0, ff));
                done("feed-forward up");
                ops::relu_sqr(g, &k.h, self.block * b.h_len, 0, t * ff, c.relu_clamp);
                done("relu");
                card.mm(&card.dense[&key(down)], t, (&k.h, self.block * b.h_len, 0, ff), out(f_at));
                done("feed-forward down");
            }
            if let (Some((nar_at, ..)), FfnW::Moe { moe, .. }) = (w.moe, &l.ffn) {
                let n_hot: usize = works.iter().map(|w| w.n_hot()).sum();
                if n_hot > 0 {
                    let bank = card.banks.get(&il).ok_or_else(|| format!("layer {il}: experts planned on a card that has no bank"))?;
                    let ff = moe.ff;
                    let (hx, ys) = (self.block * b.hx_len, self.block * b.ys_len);
                    bank.up.go(g, hin_h, hin_all, (nar_at, b.hin_len, n_hot), &k.hx, hx, (0, ff), n_hot, (ids_h, ids_all, 0), card.tune.mx(&bank.up, n_hot), card.tune.mx_sub && bank.up.sub_ok(g));
                    done("experts up");
                    ops::relu_sqr(g, &k.hx, hx, 0, n_hot * ff, c.relu_clamp);
                    done("relu, experts");
                    bank.down.go(g, &k.hx, hx, (0, ff, 1), &k.ys, ys, (0, lat), n_hot, (ids_h, ids_all, 2 * MAX_K * t), card.tune.mx(&bank.down, n_hot), card.tune.mx_sub && bank.down.sub_ok(g));
                    done("experts down");
                }
            }
        }
        if part == Part::First {
            return Ok(());
        }
        if let (Some((_, cs_at, rn_at, wt_at, _)), FfnW::Moe { moe, .. }) = (w.moe, &l.ffn) {
            ops::wsum_norm_rows(g, t, hs, (cs_at, rn_at, wt_at), &k.ys, self.block * b.ys_len, (ids_h, ids_all, 4 * MAX_K * t), &k.lat, lat, eps);
            done("experts' sum");
            card.mm(&card.dense[&key(&moe.latent_up)], t, (&k.lat, self.block * lat, 0, lat), out(wide_at));
            done("widening");
        }
        if w.next_here {
            let (nb_at, nn_at, terms) = w.follow.as_ref().ok_or("a layer that goes on without the next one's read")?;
            ops::affine_norm_rows(g, t, hs, (*nb_at, *nn_at), os, terms, &k.nxt, self.block * n, 0, n, eps);
            done("norm");
            products(il + 1, (&k.nxt, self.block * n, 0, n))?;
        }
        // the head: for the tokens whose logits somebody asked for (the prompt's last, or all of a token and its drafts)
        let asked = works.iter().filter(|w| matches!(w, Work::Layer(w) if w.head)).count();
        if let (true, Some((nb_at, nn_at, terms))) = (asked > 1, &w.follow) {
            if asked != t || t > b.heads {
                return Err(format!("the logits of {asked} of {t} tokens: all of up to {}, or one", b.heads));
            }
            ops::affine_norm_rows(g, t, hs, (*nb_at, *nn_at), os, terms, &k.nxt, self.block * n, 0, n, eps);
            card.mm(&card.dense[&key(&m.w.output)], t, (&k.nxt, self.block * n, 0, n), (&b.logits, b.heads * c.n_vocab, 0, c.n_vocab));
            done("heads");
        }
        for (i, w) in works.iter().enumerate().filter(|_| asked == 1) {
            if let Work::Layer(w) = w {
                if let (true, Some((nb_at, nn_at, terms))) = (w.head, &w.follow) {
                    let at = Terms { off: terms.off.map(|o| o + i * b.out_len), coef: terms.coef };
                    ops::affine_norm(g, hin_h, hin_all, (i * b.hin_len + nb_at, i * b.hin_len + nn_at), &b.out, out_all, &at, &k.nxt, self.block * n, 0, n, eps);
                    card.mv_at(key(&m.w.output), &k.nxt, self.block * n, 0, &b.logits, b.heads * c.n_vocab, 0);
                    done("head");
                }
            }
        }
        if let Some((rb_at, rnorm_at, rterms)) = &w.router {
            ops::affine_norm_rows(g, t, hs, (*rb_at, *rnorm_at), os, rterms, &k.rt, self.block * n, 0, n, eps);
            done("norm");
            card.mm_many(il + 1, ROUTER, &router_ws(&m.w.layers[il + 1]), t, (&k.rt, self.block * n, 0, n), out(b.r_at));
            done("router");
        }
        Ok(())
    }

    /// Write the model's pick counts to `count_out` every [`COUNT_EVERY`] tokens (a new file moved over the old one).
    fn note_counts(&mut self, m: &Model<'_>, tokens: usize) {
        let (Some(path), Some(picks)) = (&self.count_out, &m.picks) else { return };
        self.since_write += tokens;
        if self.since_write < COUNT_EVERY {
            return;
        }
        self.since_write = 0;
        let text = tiers::format_counts(&picks.lock().unwrap());
        let tmp = path.with_extension("tmp");
        if let Err(e) = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path)) {
            eprintln!("nanochonk: the pick counts could not be written to {}: {e}", path.display());
        }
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

    /// Room on the cards for the cells of `st` and `more` tokens, and with `all` (or where a layer's cells moved to a larger place) the cells themselves.
    fn cells(&mut self, st: &State, more: usize, all: bool) -> R<()> {
        let need = st.pos + more;
        let mut grown: Option<usize> = None;
        for (ci, card) in self.cards.iter_mut().enumerate() {
            let Some(shape) = card.mqas.values().next().map(|n| n.shape) else { continue };
            let had = card.mqas.values().map(|n| n.cap).min().unwrap_or(0);
            let grow = need > had;
            if grow {
                // half as many again, but not past the longest text
                let cap = mqa_ops::cells_for(need, had).min(self.ctx.map_or(usize::MAX, |c| mqa_ops::cells_for(c.max(need), 0)));
                card.gpu.sync()?;
                let g = &card.gpu;
                let (layers, block) = (card.mqas.len(), self.block.max(1));
                let bytes = |cap: usize| layers * Mqa::bytes(cap) + MqaRoom::bytes(&shape, block, cap);
                // no room for the old cells and the new ones together: the old ones go first (`put` below brings the cells back from RAM)
                let beside = std::env::var("LB_NC_GROW_FREE_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(300) * 1_000_000;
                if g.free_memory().is_some_and(|(free, _)| free < bytes(cap) + beside) {
                    eprintln!("nanochonk: card {ci}: the old cells go before the new ones come");
                    card.mqa_room = None;
                    card.mqas.values_mut().for_each(|n| n.resize(g, 4));
                    g.free_spare();
                }
                let more = bytes(cap).saturating_sub(bytes(self.cells0));
                grown = Some(grown.map_or(more, |g| g.min(more)));
                card.mqas.values_mut().for_each(|n| n.resize(g, cap));
                card.mqa_room = Some(MqaRoom::new(g, &shape, self.block.max(1), cap));
                eprintln!("nanochonk: card {ci}: room for {cap} cells of context, {} MB", (card.mqas.len() * Mqa::bytes(cap) + MqaRoom::bytes(&shape, self.block.max(1), cap)) >> 20);
            }
            if grow || all {
                for (&il, net) in &card.mqas {
                    net.put(&card.gpu, &st.kc[il], &st.vc[il], &st.ik[il]).map_err(|e| format!("layer {il}: {e}"))?;
                }
            }
        }
        if let Some(b) = grown {
            lb_card_profile::CONTEXT_GROWN.store(b as u64, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    /// Before a token of the sequence `st`: make the cards hold its delta-net state. Another sequence's state that nobody has
    /// fetched is kept aside first (the last two of them).
    /// The attention layers' cells go with it, from the sequence's own copy; there is room for `more` tokens afterwards.
    fn claim(&mut self, st: &State, more: usize) -> R<()> {
        let mine = st.card != 0 && st.card == self.owner;
        self.cells(st, more, !mine)?;
        if mine {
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

    /// The tokens `toks` of the sequence `st`, in order; the logits after the last one when asked for. Every token goes through
    /// the stages (`HostSide::stages`) one a step.
    ///
    /// A prompt goes in blocks: a block's tokens are at the same stage, a card has one block of a set, and two sets take turns: while the
    /// cards make the trip of one, the processor prepares the other's (its experts that no card holds, its attention). A block enters
    /// behind the one before it, which is in the other set, so at every layer the blocks keep their order, on the processor and on the card.
    ///
    /// Without blocks up to `pipe` tokens are on their way at once, each a stage behind the one before it, and a step is one trip to each
    /// card that has a token: the cards work at the same time.
    ///
    /// `every`: the logits after each token, one row behind the other (up to `Bufs::heads` tokens). With a draft block its attention follows
    /// ([`Model::follow`]), and a checking pass leaves in `heads` what the head read of each token.
    fn run(&mut self, m: &Model<'_>, st: &mut State, toks: &[u32], want_logits: bool, every: bool, heads: &mut Vec<Vec<f32>>) -> R<Option<Vec<f32>>> {
        let block = if self.block > 0 && toks.len() >= BLOCK_MIN { self.block } else { 0 };
        let mut sets: Vec<Vec<Flight>> = vec![Vec::new()];
        if block > 0 && toks.len() > block && self.overlap {
            sets.push(Vec::new());
        }
        let (mut next, mut logits, mut turn, mut newest) = (0usize, None, 0usize, usize::MAX);
        let mut under_way: Option<(usize, Trip)> = None;
        let at0 = st.pos;
        let inp = &m.input(st, toks).map_err(|e| e.to_string())?;
        let flight = |i: usize| -> R<Flight> { Ok(Flight { streams: m.embed_in(inp, i).map_err(|e| e.to_string())?, carry: Carry { group: Vec::new(), router: None, mixed: false, cell: Vec::new() }, pos: 0, end: self.host.trunk, at: at0 + i, want_logits: every || want_logits && i + 1 == toks.len() }) };
        let mut through = 0usize;
        let ahead = sets.len() > 1 && self.cards.iter().all(|c| c.bufs.quick.len() > 1);
        // with one set the card would wait for the experts the processor computes: it starts on what does not need them
        let split = self.split && sets.len() == 1 && self.cards.iter().all(|c| !c.bufs.quick.is_empty()) && !prof::deep();
        // a trip is over: its tokens go on
        let mut arrive = |me: &Self, trip: Trip, flights: &mut Vec<Flight>, st: &mut State| -> R<()> {
            let (l, ended) = me.land(m, trip, flights)?;
            logits = l.or(logits.take());
            me.ended(m, st, (inp, through), &ended, every, heads);
            through += ended.len();
            Ok(())
        };
        while next < toks.len() || under_way.is_some() || sets.iter().any(|f| !f.is_empty()) {
            let two = sets.len() > 1;
            let flights = &mut sets[turn];
            if block > 0 {
                // the next block enters as soon as the first card has no other of this set
                if next < toks.len() && !(two && newest == turn) && flights.iter().all(|f| self.host.card_of(f) != self.host.layer_card[0]) {
                    let upto = (next + block).min(toks.len());
                    flights.extend((next..upto).into_par_iter().map(flight).collect::<R<Vec<_>>>()?);
                    (next, newest) = (upto, turn);
                }
            } else if next < toks.len() && flights.len() < self.pipe {
                flights.push(flight(next)?);
                next += 1;
            }
            // ---- the processor's part of every token's stage
            // who takes a step: every token, or on every card the oldest block that is there (blocks lie one after the other, oldest first)
            let mut going: Vec<usize> = if block > 0 {
                let mut on: Vec<Option<usize>> = vec![None; self.cards.len()];
                (0..flights.len()).filter(|&i| *on[self.host.card_of(&flights[i])].get_or_insert(flights[i].pos) == flights[i].pos).collect()
            } else {
                (0..flights.len()).collect()
            };
            let places: Vec<usize> = going.iter().map(|&i| flights[i].at).collect();
            let (mut works, later) = self.host.prepare(m, st, &going.iter().map(|&i| &flights[i]).collect::<Vec<_>>(), split)?;
            // the other set's trip, begun before this preparation: where the two sets share what is sent and read it has to be over before this one
            // sets off; else this one is queued behind it, and the card has no pause between them
            let mut trip = None;
            if ahead && !works.is_empty() {
                trip = Some((turn, self.set_off(m, std::mem::take(&mut works), std::mem::take(&mut going), &places, true, turn, &[], &[])?));
            }
            let mut over = under_way.take();
            if !works.is_empty() {
                if let Some((of, before)) = over.take() {
                    arrive(self, before, &mut sets[of], st)?;
                }
                let flights = &sets[turn];
                let narrows: Vec<&[f32]> = if later.is_empty() { Vec::new() } else { going.iter().map(|&i| flights[i].narrow()).collect() };
                trip = Some((turn, self.set_off(m, works, going, &places, block > 0, turn, &later, &narrows)?));
            }
            if !two {
                over = trip.take();
            }
            if let Some((of, before)) = over {
                arrive(self, before, &mut sets[of], st)?;
            }
            under_way = trip;
            turn = (turn + 1) % sets.len();
        }
        Ok(logits)
    }

    /// Tokens of the input, from this one on, are through the trunk with these streams: the draft block's attention takes them in.
    fn ended(&self, m: &Model<'_>, st: &mut State, (inp, from): (&crate::model::Input<'_>, usize), ended: &[Vec<f32>], keep: bool, heads: &mut Vec<Vec<f32>>) {
        if m.draft.is_none() || ended.is_empty() {
            return;
        }
        let _t = prof::span(prof::ATTEND);
        let hs: Vec<Vec<f32>> = if ended.len() > 1 { ended.par_iter().map(|s| m.head_norm(s)).collect() } else { vec![m.head_norm(&ended[0])] };
        if keep {
            heads.extend(hs.iter().cloned());
        }
        m.follow(st, inp, from, hs);
    }

    /// The launches of card `ci`'s part of a trip (`mine`: which of `works`). With the last of them the results are on their way to the host, and
    /// except for `Part::First` and what is kept back they are handed over to the card.
    #[allow(clippy::too_many_arguments)]
    fn queue_trip(&self, ci: usize, m: &Model<'_>, works: &[Work], mine: &[usize], at: &[usize], block: bool, turn: usize, part: Part) -> R<()> {
        let (card, n) = (&self.cards[ci], m.cfg.n_embd);
        let b = &card.bufs;
        if block {
            self.queue_block(card, m, &of(works, mine), turn, at[mine[0]], part)?;
        } else {
            for (k, &i) in mine.iter().enumerate() {
                self.queue_work(card, m, &works[i], k, at[i], part)?;
            }
        }
        if part == Part::First {
            return Ok(());
        }
        if let Some(q) = b.quick.get(turn) {
            // the updates, the router's result, and the next mixer's products where the host goes on with them
            // (tokens at different layers want different runs: all from the first to the last)
            let runs = mine.iter().map(|&i| self.host.products_wanted(m, &works[i])).filter(|r| r.1 > 0);
            let (g_0, g_1) = runs.fold((usize::MAX, 0), |(a, b), (at, n)| (a.min(at), b.max(at + n)));
            let (g_0, g_n) = if g_1 > 0 { (g_0, g_1 - g_0) } else { (0, 0) };
            ops::tell(&card.gpu, &b.out, b.parts * b.out_len, b.out_len, mine.len(), [(0, 3 * n), (b.r_at, b.out_len - b.r_at), (3 * n + g_0, g_n)], &q.mail, 0);
            let heads = mine.iter().filter(|&&i| matches!(&works[i], Work::Layer(w) if w.head)).count();
            if heads > 0 {
                ops::tell(&card.gpu, &b.logits, b.heads * m.cfg.n_vocab, m.cfg.n_vocab, heads, [(0, self.words(m, card, &works[mine[0]])), (0, 0), (0, 0)], &q.mail, b.parts * b.out_len);
            }
            ops::seal(&card.gpu, &q.mail);
            if part == Part::All {
                card.gpu.submit_now();
            }
        } else if self.cards.len() > 1 || block {
            card.gpu.flush_queue();
        }
        Ok(())
    }

    /// Send what the tokens of a step need and let the cards start; [`Self::land`] waits for them.
    /// `at`: the place of each work's token in the sequence. `later`: experts to compute here while the cards make the first part of the trip, from
    /// `narrows` (one a work).
    #[allow(clippy::too_many_arguments)]
    fn set_off(&self, m: &Model<'_>, mut works: Vec<Work>, going: Vec<usize>, at: &[usize], block: bool, turn: usize, later: &[(usize, usize, usize, f32, bool)], narrows: &[&[f32]]) -> R<Trip> {
        let n = m.cfg.n_embd;
        // ---- a trip a card: send and queue (oldest token first) and let the card start, one card after the other (queueing
        //      from two threads at once took 2.3 times the processor time on c4: 37.9 against 16.1 ms a step); then read
        let t0 = Instant::now();
        let mut on_card: Vec<Vec<usize>> = vec![Vec::new(); self.cards.len()];
        for (i, w) in works.iter().enumerate() {
            on_card[self.host.layer_card[w.layer()]].push(i);
        }
        let tq = prof::span(prof::QUEUE);
        for (ci, mine) in on_card.iter().enumerate() {
            if mine.is_empty() {
                continue;
            }
            let card = &self.cards[ci];
            let b = &card.bufs;
            if mine.len() > b.parts {
                return Err(format!("card {ci}: {} tokens in a step, room for {}", mine.len(), b.parts));
            }
            if let Some(w) = mine.iter().map(|&i| &works[i]).find(|w| w.hin().len() > b.hin_len) {
                return Err(format!("layer {}: {} floats to send, a part holds {}", w.layer(), w.hin().len(), b.hin_len));
            }
            // (tokens that go one by one take the first set)
            let ts = Instant::now();
            match b.quick.get(turn) {
                Some(q) => {
                    // SAFETY: the card's trip before is over (its seal was seen), this one's launches are handed over below; every token has
                    // a place of its own
                    let put = |(k, &i): (usize, &usize)| unsafe { q.hin.write(k * b.hin_len, works[i].hin()) };
                    if block {
                        // 100 KB a token, and the card has nothing to do meanwhile: one thread fills an eighth of the link
                        mine.par_iter().with_min_len(4).enumerate().for_each(put);
                        // SAFETY: as above
                        unsafe { q.ids.write(0, &block_ids(&of(&works, mine))) };
                    } else {
                        mine.iter().enumerate().for_each(put);
                        for (k, &i) in mine.iter().enumerate() {
                            if let Work::Layer(w) = &works[i] {
                                // SAFETY: as above
                                unsafe { q.ids.write(k * 2 * MAX_K, &w.ids) };
                            }
                        }
                    }
                }
                None => {
                    let mut hin = vec![0f32; mine.len() * b.hin_len];
                    let mut ids = if block { block_ids(&of(&works, mine)) } else { vec![0u32; mine.len() * 2 * MAX_K] };
                    for (k, &i) in mine.iter().enumerate() {
                        let part = works[i].hin();
                        hin[k * b.hin_len..k * b.hin_len + part.len()].copy_from_slice(part);
                        if let (false, Work::Layer(w)) = (block, &works[i]) {
                            ids[k * 2 * MAX_K..k * 2 * MAX_K + w.ids.len()].copy_from_slice(&w.ids);
                        }
                    }
                    // only the parts in use: handles cut to what is sent
                    card.gpu.write_f32(&lb_q4_gpu::store::first_bytes(b.hin.clone(), hin.len() * 4), &hin);
                    card.gpu.write_u32(&lb_q4_gpu::store::first_bytes(b.ids.clone(), ids.len() * 4), &ids);
                }
            }
            if prof::on() {
                prof::add(ci, "of a trip's start: what the card needs is written", ts.elapsed().as_nanos() as u64);
            }
            if later.is_empty() {
                self.queue_trip(ci, m, &works, mine, at, block, turn, Part::All)?;
            } else {
                // the first part goes; the second is written down meanwhile and kept back
                self.queue_trip(ci, m, &works, mine, at, block, turn, Part::First)?;
                card.gpu.hold();
                self.queue_trip(ci, m, &works, mine, at, block, turn, Part::Second)?;
                card.gpu.ready();
            }
        }
        drop(tq);
        if !later.is_empty() {
            let mut pres: Vec<Option<MoePre>> = works.iter_mut().map(|w| if let Work::Layer(w) = w { w.pre.take() } else { None }).collect();
            let done = self.host.cold_experts(m, later, narrows, &mut pres);
            for (ci, mine) in on_card.iter().enumerate() {
                let b = &self.cards[ci].bufs;
                for (k, &i) in mine.iter().enumerate() {
                    if let (Work::Layer(w), Some(q), Some(p)) = (&works[i], b.quick.get(turn), &pres[i]) {
                        if let Some((_, cs_at, ..)) = w.moe {
                            // SAFETY: only the second part reads the sum, and it is still kept back
                            unsafe { q.hin.write(k * b.hin_len + cs_at, &p.cold_sum) };
                        }
                    }
                }
                if !mine.is_empty() {
                    self.cards[ci].gpu.go();
                }
            }
            works.iter_mut().zip(pres).for_each(|(w, p)| if let Work::Layer(w) = w { w.pre = p });
            done?;
        }
        Ok(Trip { works, going, on_card, block, turn, t0, sent: Instant::now() })
    }

    /// Wait for a trip's results and move its tokens on by their stage; those that are through leave `flights`. The logits, when tokens of
    /// the trip were to give them, and the streams of the tokens that are through.
    #[allow(clippy::type_complexity)]
    fn land(&self, m: &Model<'_>, trip: Trip, flights: &mut Vec<Flight>) -> R<(Option<Vec<f32>>, Vec<Vec<f32>>)> {
        let Trip { works, going, on_card, block, turn, t0, sent } = trip;
        let mut logits = None;
        let tw = prof::span(prof::WAIT);
        let mut outs: Vec<Cow<'_, [f32]>> = vec![Cow::Owned(Vec::new()); self.cards.len()];
        let mut trips = 0u64;
        for (ci, mine) in on_card.iter().enumerate() {
            if mine.is_empty() {
                continue;
            }
            let card = &self.cards[ci];
            let b = &card.bufs;
            let heads = mine.iter().filter(|&&i| matches!(&works[i], Work::Layer(w) if w.head)).count();
            let t1 = Instant::now();
            if let Some(q) = b.quick.get(turn) {
                q.mail.wait()?;
                // SAFETY: the seal was just seen; the next launches that write here are queued after this step's results are used
                unsafe {
                    outs[ci] = Cow::Borrowed(q.mail.f32s(0, mine.len() * b.out_len));
                    if heads > 0 {
                        logits = Some(q.mail.f32s(b.parts * b.out_len, heads * self.words(m, card, &works[mine[0]])).to_vec());
                    }
                }
                // the library frees what a launch used when somebody waits for the queue
                if q.trips.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 64 == 63 {
                    card.gpu.sync()?;
                }
            } else {
                let mut want = vec![(b.out.clone(), mine.len() * b.out_len)];
                if heads > 0 {
                    want.push((b.logits.clone(), heads * self.words(m, card, &works[mine[0]])));
                }
                let mut vals = card.gpu.read_all(want)?.into_iter();
                outs[ci] = Cow::Owned(vals.next().unwrap());
                if heads > 0 {
                    logits = vals.next();
                }
            }
            if prof::on() {
                prof::add(ci, "the wait for a trip's results and their reading", t1.elapsed().as_nanos() as u64);
            }
            trips += 1;
            if block && prof::trace() {
                static T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
                let z = *T0.get_or_init(|| t0);
                let ms = |t: Instant| t.duration_since(z).as_secs_f64() * 1e3;
                eprintln!("trip: set {turn} layer {} tokens {}: from {:.2} sent {:.2} waited for from {:.2} back {:.2}", works[mine[0]].layer(), mine.len(), ms(t0), ms(sent), ms(t1), ms(Instant::now()));
            }
        }
        drop(tw);
        {
            let mut s = self.stats.lock().unwrap();
            s.trips += trips;
            s.trip_s += t0.elapsed().as_secs_f64();
        }
        // ---- every token moves on by its stage
        let _ta = prof::span(prof::ALGEBRA);
        let mut k_of = vec![0usize; works.len()];
        for mine in &on_card {
            mine.iter().enumerate().for_each(|(k, &i)| k_of[i] = k);
        }
        let mut landed: Vec<Option<(Work, &[f32])>> = flights.iter().map(|_| None).collect();
        for (i, (work, &fi)) in works.into_iter().zip(&going).enumerate() {
            let ci = self.host.layer_card[work.layer()];
            let b = &self.cards[ci].bufs;
            let part = &outs[ci][k_of[i] * b.out_len..(k_of[i] + 1) * b.out_len];
            if let Work::Layer(w) = &work {
                if let Some(p) = &w.pre {
                    let mut s = self.stats.lock().unwrap();
                    s.cpu_expert_s += p.cpu_s;
                    s.served.add(&p.served);
                }
            }
            landed[fi] = Some((work, part));
        }
        let b = &self.cards[0].bufs;
        let (host, at) = (&self.host, (m.cfg.n_embd, b.r_at, b.nar_at));
        let land = |(f, w): (&mut Flight, Option<(Work, &[f32])>)| {
            if let Some((work, part)) = w {
                host.finish(m, work, part, at, f);
            }
        };
        if block {
            flights.par_iter_mut().zip(landed).for_each(land);
        } else {
            flights.iter_mut().zip(landed).for_each(land);
        }
        let mut ended = Vec::new();
        flights.retain_mut(|f| {
            let on = f.pos < f.end;
            if !on {
                ended.push(std::mem::take(&mut f.streams));
            }
            on
        });
        Ok((logits, ended))
    }

    /// Words of the vocabulary a head behind this layer looks at.
    fn words(&self, m: &Model<'_>, card: &Card, work: &Work) -> usize {
        card.guess.as_ref().filter(|_| work.layer() >= m.cfg.n_layer).map_or(m.cfg.n_vocab, |g| g.rows())
    }

    /// The tokens of `st` changed what the cards hold: a new number for it, which the sequence carries.
    fn owned_by(&mut self, st: &mut State) {
        self.stamp += 1;
        self.owner = self.stamp;
        self.owner_saved = false;
        st.card = self.stamp;
        st.host_fresh = false;
    }
}

/// Which launches of a trip: all, or those before and from the routed experts' sum on. The first need nothing of the experts no card holds, so the
/// card can be at them while the processor computes those.
#[derive(Clone, Copy, PartialEq)]
enum Part {
    All,
    First,
    Second,
}

/// The experts no card holds that [`HostSide::prepare`] left for the time of the trip's first part (as `HostSide::cold_experts` takes them).
type Later = Vec<(usize, usize, usize, f32, bool)>;

/// A step on its way: what was sent, whose it is (`going[i]`: the token of `works[i]` among its set's), and the parts of each card's buffers
/// (`on_card[ci][k]`: whose the `k`-th is).
struct Trip {
    works: Vec<Work>,
    going: Vec<usize>,
    on_card: Vec<Vec<usize>>,
    block: bool,
    /// the set of blocks it belongs to
    turn: usize,
    t0: Instant,
    /// when it was handed over to the cards
    sent: Instant,
}

fn of<'w>(works: &'w [Work], mine: &[usize]) -> Vec<&'w Work> {
    mine.iter().map(|&i| &works[i]).collect()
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
    /// The next mixer's products the host needs from this trip (first, how many): none where the card goes on with a delta-net itself, the
    /// cache's cell where it goes on with attention.
    fn products_wanted(&self, m: &Model<'_>, work: &Work) -> (usize, usize) {
        let next = match work {
            Work::Entry { il, .. } => Some(*il),
            Work::Layer(w) => w.next_here.then_some(w.il + 1),
        };
        match next {
            Some(nx) if self.cells_on_card[nx] => (mqa_ops::Q, mqa_ops::CELL),
            Some(nx) if !self.net_on_card[nx] => (0, group_ws(&m.w.layers[nx]).iter().map(|w| w.rows).sum()),
            _ => (0, 0),
        }
    }

    /// The mixer of layer `il` between its products on the layer's input (as `group_ws` orders them) and its output product: the
    /// delta-net's convolution and state, or attention over the cache. `of`: (products, streams) of every token that is at the layer, in their
    /// order; each sees what the ones before it left.
    fn mixer_mid(&self, m: &Model<'_>, il: usize, of: &[(&[Vec<f32>], &[f32])], st: LayerState<'_>) -> Vec<Vec<f32>> {
        let (c, s) = (&m.cfg, self.simd);
        let l = &m.w.layers[il];
        match &l.mixer {
            MixerW::Delta(d) => {
                let _t = prof::span(prof::DELTA);
                let geo = DeltaGeom { heads: c.groups, d: c.d_state, v: c.d_value, r: c.updates };
                of.iter().map(|(g, _)| host::delta_mid(s, &geo, c.d_conv, &self.taps[il], [&g[0], &g[1], &g[2], &g[3], &g[4], &g[5]], &d.dt_b, &d.a, c.decay_min, &d.norm, c.eps, st.conv, st.s)).collect()
            }
            MixerW::Attn(a) => {
                let _t = prof::span(prof::ATTEND);
                let mm = |w: &QuantMat<'_>, x: &[f32]| host::mv(s, w, x);
                // the indexer reads the layer's input itself (for its key the card has done the product)
                let first = |x: &(&[Vec<f32>], &[f32])| (host::read(s, x.1, &l.attn_port.read, &l.attn_norm, c.eps), crate::math::layer_norm(&x.0[3], &a.idx.k_norm, &a.idx.k_norm_b, c.eps_ln));
                let curs: Vec<(Vec<f32>, Vec<f32>)> = if of.len() > 1 { of.par_iter().map(first).collect() } else { of.iter().map(first).collect() };
                let before = st.kc.len() / c.head_dim;
                for ((g, _), (_, key)) in of.iter().zip(&curs) {
                    st.kc.extend_from_slice(&g[1]);
                    st.vc.extend_from_slice(&g[2]);
                    st.ik.extend_from_slice(key);
                }
                // a token attends to the cells up to its own
                let (kc, vc, ik) = (&*st.kc, &*st.vc, &*st.ik);
                let one = |(t, ((g, _), (cur, _))): (usize, (&(&[Vec<f32>], &[f32]), &(Vec<f32>, Vec<f32>)))| {
                    let n = before + t + 1;
                    let cells = m.indexer_cells(&a.idx, cur, &ik[..n * c.idx_dim], &mm);
                    host::attend(s, &g[0], &kc[..n * c.head_dim], &vc[..n * c.head_dim], c.n_head, c.head_dim, cells.as_deref())
                };
                if of.len() > 1 {
                    of.par_iter().zip(&curs).enumerate().map(one).collect()
                } else {
                    of.iter().zip(&curs).enumerate().map(one).collect()
                }
            }
        }
    }

    /// The router's choice for layer `il` from its scores (made on the card from the streams before the mixer writes): the
    /// picked experts on the layer's card, and those no card holds (expert, weight, whether it is read from the file).
    #[allow(clippy::type_complexity)]
    fn moe_route(&self, m: &Model<'_>, il: usize, scores: &[f32], at: usize) -> R<(MoePre, Vec<(usize, f32, bool)>)> {
        let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { return Err(format!("layer {il} has no experts")) };
        let _t = prof::span(prof::ROUTE);
        let c = &m.cfg;
        // with a routing scrape on, the runners-up are recorded too (as many again as are picked)
        let k = c.n_expert_used[il];
        let (ids, w, near) = host::route_near(self.simd, scores, &moe.probs_b, k, if m.scraper.is_some() { k } else { 0 }, c.bias_on_logits, c.w_norm, c.w_scale);
        if il < c.n_layer {
            m.scrape(il, at, &ids, &w, scores, &near);
        }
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

    /// The picked experts that no card holds, for every token of a step at once: each on a thread of its own (from RAM, from
    /// the mapped file, or read from the file first), weighed and summed into its token's `pre`. A job: (token's index in
    /// `pres`, layer, expert, weight, whether it comes from the file).
    fn cold_experts(&self, m: &Model<'_>, jobs: &[(usize, usize, usize, f32, bool)], narrows: &[&[f32]], pres: &mut [Option<MoePre>]) -> R<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let s = self.simd;
        let lat = m.cfg.latent;
        let t0 = Instant::now();
        let _t = prof::span(prof::COLD);
        let mut done: Vec<Option<Vec<f32>>> = vec![None; jobs.len()];
        let mut from_far = vec![false; jobs.len()];
        // 1. what the far machine holds of the file tier: one request a token, on its way while the rest is computed here
        let mut asks: Vec<Ask<'_>> = Vec::new();
        let mut asked: Vec<Vec<usize>> = Vec::new();
        let turn = if jobs.iter().any(|j| j.4) { self.far.as_ref().and_then(|f| f.turn()) } else { None };
        if let Some(t) = &turn {
            let mut last = usize::MAX;
            for (k, &(i, il, e, _, disk)) in jobs.iter().enumerate() {
                if !disk || !t.holds(il, e) {
                    continue;
                }
                if i != last {
                    asks.push(Ask { layer: il as u16, ids: Vec::new(), x: narrows[i] });
                    asked.push(Vec::new());
                    last = i;
                }
                asks.last_mut().unwrap().ids.push(e as u16);
                asked.last_mut().unwrap().push(k);
                from_far[k] = true;
            }
        }
        let here: Vec<usize> = (0..jobs.len()).filter(|&k| !from_far[k]).collect();
        let mut read_s = vec![0f64; jobs.len()];
        let mut late: Vec<usize> = Vec::new();
        let ours = match turn {
            Some(t) if !asks.is_empty() => {
                let (ours, got) = t.ask(&asks, || self.compute_here(m, jobs, &here, narrows));
                for (ks, y) in asked.iter().zip(got) {
                    match y {
                        Some(y) => ks.iter().zip(y.chunks_exact(lat)).for_each(|(&k, y)| done[k] = Some(y.to_vec())),
                        None => late.extend(ks),
                    }
                }
                ours
            }
            _ => self.compute_here(m, jobs, &here, narrows),
        }?;
        // 2. what it did not answer in time: from the file after all
        let after = if late.is_empty() { Vec::new() } else { self.compute_here(m, jobs, &late, narrows)? };
        for (&k, (y, t)) in here.iter().zip(ours).chain(late.iter().zip(after)) {
            done[k] = Some(y);
            read_s[k] = t;
        }
        late.iter().for_each(|&k| from_far[k] = false);
        let cpu_s = t0.elapsed().as_secs_f64();
        // 3. the sums, in the order the routers picked
        for (k, (y, &(i, _, _, we, disk))) in done.into_iter().zip(jobs).enumerate() {
            let pre = pres[i].as_mut().ok_or("an expert for a token without experts")?;
            kern::axpy(s, we, &y.ok_or("an expert without an output")?, &mut pre.cold_sum);
            if from_far[k] {
                pre.served.far += 1;
            } else if disk {
                pre.served.disk += 1;
                pre.served.disk_bytes += self.bank.shape().bytes() as u64;
                pre.served.disk_s += read_s[k];
            } else {
                pre.served.ram += 1;
            }
            // the step's time on these experts, shared out by expert
            pre.cpu_s += cpu_s / jobs.len() as f64;
        }
        for &k in &late {
            pres[jobs[k].0].as_mut().ok_or("an expert for a token without experts")?.served.far_missed += 1;
        }
        Ok(())
    }

    /// The jobs `which` on this machine's processors, from RAM or the file: their outputs, and the seconds the file took.
    fn compute_here(&self, m: &Model<'_>, jobs: &[(usize, usize, usize, f32, bool)], which: &[usize], narrows: &[&[f32]]) -> R<Vec<(Vec<f32>, f64)>> {
        if which.is_empty() {
            return Ok(Vec::new());
        }
        let lat = m.cfg.latent;
        // where an expert of the file tier lies: in the mapping, or read into memory first (past the page cache, or from another folder)
        let views = |il: usize, e: usize| -> R<(QuantMat<'_>, QuantMat<'_>)> {
            let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { return Err(format!("layer {il} has no experts")) };
            Ok((sub(&moe.up_exps, e * moe.ff, moe.ff), sub(&moe.down_exps, e * lat, lat)))
        };
        let read: Vec<Option<(Vec<u8>, Vec<u8>, f64)>> = if self.mapped || !which.iter().any(|&k| jobs[k].4) {
            which.iter().map(|_| None).collect()
        } else {
            which
                .par_iter()
                .map(|&k| {
                    let (_, il, e, _, disk) = jobs[k];
                    if !disk {
                        return Ok(None);
                    }
                    let (vu, vd) = views(il, e)?;
                    let td = Instant::now();
                    let (up, down) = rayon::join(|| self.read_file(vu.bytes), || self.read_file(vd.bytes));
                    Ok(Some((up?, down?, td.elapsed().as_secs_f64())))
                })
                .collect::<R<Vec<_>>>()?
        };
        let work: Vec<Job<'_>> = which
            .iter()
            .zip(&read)
            .map(|(&k, r)| {
                let (i, il, e, _, disk) = jobs[k];
                let bytes = match (disk, r) {
                    (false, _) => None,
                    (true, Some((up, down, _))) => Some([&[][..], &up[..], &down[..]]),
                    (true, None) => {
                        let (vu, vd) = views(il, e)?;
                        Some([&[][..], vu.bytes, vd.bytes])
                    }
                };
                Ok(Job { key: (il as u16, e as u16), x: narrows[i], bytes })
            })
            .collect::<R<Vec<_>>>()?;
        Ok(self.bank.run(&work)?.into_iter().zip(&read).map(|(y, r)| (y, r.as_ref().map_or(0.0, |r| r.2))).collect())
    }

    /// The card of a token's next stage.
    fn card_of(&self, f: &Flight) -> usize {
        match self.stages[f.pos] {
            Stage::Entry(il) | Stage::Layer(il) => self.layer_card[il],
        }
    }

    /// The processor's part of every token's next stage, before the trip: the routers' choices, then side by side the experts
    /// no card holds (all tokens' at once) and the mixers that run on the processor (attention; the delta-net when it is not on
    /// the cards), then what each trip is to send.
    ///
    /// With `split`, when no mixer runs here, the experts are left for the trip's first part (`Later`).
    fn prepare(&self, m: &Model<'_>, st: &mut State, flights: &[&Flight], split: bool) -> R<(Vec<Work>, Later)> {
        let nl = m.cfg.n_layer;
        let stage = |f: &Flight| self.stages[f.pos];
        // 1. routers
        let mut pres: Vec<Option<MoePre>> = Vec::with_capacity(flights.len());
        let mut jobs: Vec<(usize, usize, usize, f32, bool)> = Vec::new();
        for (i, f) in flights.iter().enumerate() {
            match (stage(f), &f.carry.router) {
                (Stage::Layer(il), Some((scores, _))) => {
                    let (p, cold) = self.moe_route(m, il, scores, f.at)?;
                    jobs.extend(cold.into_iter().map(|(e, we, disk)| (i, il, e, we, disk)));
                    pres.push(Some(p));
                }
                _ => pres.push(None),
            }
        }
        // the host's copy of the cells the card made for the layers these tokens are at
        for f in flights.iter().filter(|f| !f.carry.cell.is_empty()) {
            if let Stage::Layer(il) = stage(f) {
                let (k, rest) = f.carry.cell.split_at(m.cfg.head_dim);
                let (v, ik) = rest.split_at(m.cfg.head_dim);
                st.kc[il].extend_from_slice(k);
                st.vc[il].extend_from_slice(v);
                st.ik[il].extend_from_slice(ik);
            }
        }
        // 2. side by side: the cold experts of all tokens, and the mixers that run on the processor (each token is at another
        //    layer, so each has that layer's state to itself)
        let narrows: Vec<&[f32]> = flights.iter().map(|f| f.narrow()).collect();
        let mut per_layer: Vec<Option<LayerState<'_>>> =
            st.conv.iter_mut().zip(st.s.iter_mut()).zip(st.kc.iter_mut()).zip(st.vc.iter_mut()).zip(st.ik.iter_mut()).map(|((((conv, s), kc), vc), ik)| Some(LayerState { conv, s, kc, vc, ik })).collect();
        // a layer's tokens in their order (one, or a block), and the layer's state
        let mut mixers: Vec<(usize, Vec<usize>, LayerState<'_>)> = Vec::new();
        for (i, f) in flights.iter().enumerate() {
            if let Stage::Layer(il) = stage(f) {
                if !f.carry.mixed {
                    match mixers.iter_mut().find(|x| x.0 == il) {
                        Some(x) => x.1.push(i),
                        None => mixers.push((il, vec![i], per_layer[il].take().ok_or_else(|| format!("layer {il}: its state is in use"))?)),
                    }
                }
            }
        }
        let mix = |(il, who, ls): (usize, Vec<usize>, LayerState<'_>)| -> Vec<(usize, Vec<f32>)> {
            let of: Vec<(&[Vec<f32>], &[f32])> = who.iter().map(|&i| (flights[i].carry.group.as_slice(), flights[i].streams.as_slice())).collect();
            who.into_iter().zip(self.mixer_mid(m, il, &of, ls)).collect()
        };
        // a hand-over to another thread costs more than a small step: only when there is something for both sides
        let split = split && mixers.is_empty() && !jobs.is_empty();
        let (cold, mixed): (R<()>, Vec<Vec<(usize, Vec<f32>)>>) = if split {
            (Ok(()), Vec::new())
        } else if jobs.is_empty() || mixers.is_empty() {
            (self.cold_experts(m, &jobs, &narrows, &mut pres), if mixers.len() > 1 { mixers.into_par_iter().map(mix).collect() } else { mixers.into_iter().map(mix).collect() })
        } else {
            rayon::join(|| self.cold_experts(m, &jobs, &narrows, &mut pres), || mixers.into_par_iter().map(mix).collect())
        };
        cold?;
        let mut ys: Vec<Option<Vec<f32>>> = vec![None; flights.len()];
        for (i, y) in mixed.into_iter().flatten() {
            ys[i] = Some(y);
        }
        // 3. what to send, every token's side by side
        let _ta = prof::span(prof::ALGEBRA);
        let make = |((&f, pre), y): ((&&Flight, Option<MoePre>), Option<Vec<f32>>)| -> R<Work> {
            Ok(match stage(f) {
                Stage::Entry(il) => self.entry_work(m, il, &f.streams),
                Stage::Layer(il) => {
                    // the trunk's last layer, or the draft block
                    let last = il + 1 >= nl;
                    let next_here = !last && self.layer_card[il + 1] == self.layer_card[il];
                    let narrow = f.carry.router.as_ref().map(|r| r.1.as_slice());
                    Work::Layer(Box::new(self.layer_work(m, il, y.as_deref(), &f.streams, pre, narrow, next_here, last && f.want_logits)?))
                }
            })
        };
        let works: Vec<R<Work>> = if flights.len() > 2 { flights.par_iter().zip(pres.into_par_iter()).zip(ys.into_par_iter()).map(make).collect() } else { flights.iter().zip(pres).zip(ys).map(make).collect() };
        let works: Vec<Work> = works.into_iter().collect::<R<_>>()?;
        Ok((works, if split { jobs } else { Later::new() }))
    }

    /// The first products of a run of layers on one card: the host makes layer `il`'s input (and its router's) from its
    /// streams.
    fn entry_work(&self, m: &Model<'_>, il: usize, streams: &[f32]) -> Work {
        let (c, s) = (&m.cfg, self.simd);
        let l = &m.w.layers[il];
        let mut hin = host::read(s, streams, &l.attn_port.read, &l.attn_norm, c.eps);
        let moe = if let FfnW::Moe { moe, .. } = &l.ffn { Some(moe) } else { None };
        if let Some(moe) = moe {
            hin.extend(host::read(s, streams, &moe.read, &moe.pre_exp_norm, c.eps));
        }
        Work::Entry { il, hin, moe: moe.is_some() }
    }

    /// Layer `il` of a token, after the processor made `y` (the mixer's output before its product; `None`: the card made it
    /// itself and holds it) and `pre` (the routed experts' preparation). Every read the card is to make is
    /// `base + coefficients * updates`: the bases come from the streams the host has, the updates are made in the trip.
    #[allow(clippy::too_many_arguments)]
    fn layer_work(&self, m: &Model<'_>, il: usize, y: Option<&[f32]>, streams: &[f32], pre: Option<MoePre>, narrow: Option<&[f32]>, next_here: bool, head: bool) -> R<LayerWork> {
        let c = &m.cfg;
        let (s, n, ns) = (self.simd, c.n_embd, c.n_stream);
        let l = &m.w.layers[il];
        // the offsets of the updates inside a token's part of `out`
        let (u_at, f_at, wide_at) = (0usize, n, 2 * n);
        let pa = &l.attn_port;
        let ms = host::mixed(s, streams, &pa.mix, ns); // the streams after the mixer's write, less the update
        let dot = |a: &[f32], bb: &[f32]| a.iter().zip(bb).map(|(x, y)| x * y).sum::<f32>();
        let mut hin: Vec<f32> = Vec::new();
        let mut push = |v: &[f32]| {
            let o = hin.len();
            hin.extend_from_slice(v);
            o
        };
        let y_at = y.map(&mut push);
        let ffn_p = ffn_port(l);
        // the feed-forward's read
        let ffn = ffn_p.map(|(pf, norm)| (push(&host::combo(s, &ms, &pf.read)), push(norm), dot(&pf.read, &pa.write)));
        // the routed experts
        let moe_w = if let FfnW::Moe { moe, .. } = &l.ffn { Some(moe) } else { None };
        let (mut moe, mut ids) = (None, Vec::new());
        if let Some(mw) = moe_w {
            let p = pre.as_ref().ok_or("an expert layer without its preparation")?;
            let narrow = narrow.ok_or("an expert layer without its narrow input")?;
            let mut wt = p.w_hot.clone();
            wt.resize(MAX_K, 0.0);
            moe = Some((push(narrow), push(&p.cold_sum), push(&mw.routed_norm), push(&wt), p.slots.len()));
            ids = vec![0u32; 2 * MAX_K];
            p.slots.iter().enumerate().for_each(|(j, &sl)| ids[2 * j] = sl);
        }
        // a read after this layer (weights `rn` a stream): its base, and what the mixer's and the feed-forward's updates weigh
        let after = |rn: &[f32]| -> (Vec<f32>, Terms) {
            let (base, c_u, c_f) = match ffn_p {
                None => (host::combo(s, &ms, rn), dot(rn, &pa.write), 0f32),
                Some((pf, _)) => {
                    // through the feed-forward's write: stream t of `ms` weighs sum_i rn[i] * mix[i][t]
                    let beta: Vec<f32> = (0..ns).map(|t| (0..ns).map(|i| rn[i] * pf.mix[i * ns + t]).sum()).collect();
                    (host::combo(s, &ms, &beta), dot(&beta, &pa.write), dot(rn, &pf.write))
                }
            };
            (base, Terms { off: [u_at, f_at, wide_at], coef: [c_u, c_f, if moe_w.is_some() { c_f } else { 0.0 }] })
        };
        // the next layer's mixer input, or the head's; and the next layer's router input
        let next = next_here.then(|| &m.w.layers[il + 1]);
        let follow_of: Option<(&[f32], &[f32])> = match next {
            Some(nx) => Some((&nx.attn_port.read, &nx.attn_norm)),
            None if head => Some(m.head_of(il)),
            None => None,
        };
        let follow = follow_of.map(|(rn, norm)| {
            let (base, t) = after(rn);
            (push(&base), push(norm), t)
        });
        let router = next.and_then(|nx| if let FfnW::Moe { moe, .. } = &nx.ffn { Some(moe) } else { None }).map(|nm| {
            let (base, t) = after(&nm.read);
            (push(&base), push(&nm.pre_exp_norm), t)
        });
        Ok(LayerWork { il, hin, ids, y_at, ffn, moe, follow, router, next_here, head, ms, pre })
    }

    /// After the trip: the token's streams at the end of its stage, and what the trip brought for its next one. `part` is the
    /// token's part of what the card wrote; `(n, r_at, nar_at)` say where things lie in it.
    fn finish(&self, m: &Model<'_>, work: Work, part: &[f32], (n, r_at, nar_at): (usize, usize, usize), f: &mut Flight) {
        let s = self.simd;
        let g_at = 3 * n;
        // the next stage's layer: the one the card went on to
        let (il, next) = match &work {
            Work::Entry { il, .. } => (*il, Some(*il)),
            Work::Layer(w) => (w.il, w.next_here.then_some(w.il + 1)),
        };
        if let Work::Layer(w) = work {
            let l = &m.w.layers[il];
            let ns = m.cfg.n_stream;
            let mut s1 = w.ms;
            for t in 0..ns {
                kern::axpy(s, l.attn_port.write[t], &part[..n], &mut s1[t * n..(t + 1) * n]);
            }
            if let Some((pf, _)) = ffn_port(l) {
                let mut fu = part[n..2 * n].to_vec();
                if matches!(l.ffn, FfnW::Moe { .. }) {
                    kern::axpy(s, 1.0, &part[2 * n..3 * n], &mut fu);
                }
                host::write(s, &mut s1, &pf.mix, &pf.write, &fu);
            }
            f.streams = s1;
        }
        f.carry = match next {
            Some(nx) => {
                let l = &m.w.layers[nx];
                let mixed = self.net_on_card[nx];
                Carry {
                    group: if mixed { Vec::new() } else { split_rows(&part[g_at..], &group_ws(l)) },
                    router: matches!(l.ffn, FfnW::Moe { .. }).then(|| (part[r_at..nar_at].to_vec(), part[nar_at..].to_vec())),
                    mixed,
                    cell: if self.cells_on_card[nx] { part[g_at + mqa_ops::Q..][..mqa_ops::CELL].to_vec() } else { Vec::new() },
                }
            }
            None => Carry { group: Vec::new(), router: None, mixed: false, cell: Vec::new() },
        };
        f.pos += 1;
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
/// `discrete:1` (see `LB_WGPU_DEVICE`) or PCI addresses (`0000:3d:00.0`); with the `hip` feature also `hip:N` or
/// `hip:N@<pci address>` for a card on the HIP runtime.
pub fn open_cards(spec: &str) -> R<Vec<Gpu>> {
    // many short trips a token: see `Quick`
    if quick_wanted() {
        lb_q4_gpu::bar::prefer_direct();
    }
    spec.split(',')
        .map(|s| {
            let s = s.trim();
            #[cfg(feature = "cuda")]
            return Gpu::open_cuda(s.parse().map_err(|_| format!("card {s:?}: a CUDA device number"))?);
            // `hip:N` is HIP device N (ROCm's order inside ROCR_VISIBLE_DEVICES); `hip:N@0000:3d:00.0` also says which card
            // that is, so that its profile is found
            #[cfg(feature = "hip")]
            if let Some(rest) = s.strip_prefix("hip:") {
                let (n, pci) = match rest.split_once('@') {
                    Some((n, p)) => (n, Some(p)),
                    None => (rest, None),
                };
                return Gpu::open_hip(n.parse().map_err(|_| format!("card {s:?}: hip:N"))?, pci);
            }
            // a bare PCI address (0000:3d:00.0, as the fleet's recipe book names a card) is that card
            #[cfg(not(feature = "cuda"))]
            return if s.split(':').count() == 3 && s.contains('.') && s.chars().all(|c| c.is_ascii_hexdigit() || c == ':' || c == '.') { Gpu::open_wgpu(&format!("bus:{s}")) } else { Gpu::open_wgpu(s) };
        })
        .collect()
}

/// Put `m` on the cards the environment names, for a program without options of its own for it (the server). Nothing is done
/// without `LB_NC_CARDS`. The knobs:
/// * `LB_NC_CARDS`: the cards, as [`open_cards`] reads them;
/// * `LB_NC_RUNTIME=hip` (build with the `hip` feature): the cards run on ROCm's HIP instead of Vulkan; `LB_NC_CARDS` then
///   lists their addresses in the order of `ROCR_VISIBLE_DEVICES`;
/// * `LB_NC_CARD_MB`: what each may hold in all, MB, one number a card (default: one number, 14000);
/// * `LB_NC_EXPERT_MB`: what each card may hold of routed experts, MB (one number for all, or one a card); the dense
///   matrices come on top and `LB_NC_CARD_MB` then only has to be large enough for them. `auto`: as much as the card has free beside
///   the whole context, pictures and the work (which the server measures for the next start);
/// * `LB_NC_RAM_MB`: the RAM tier, MB (default 8000);
/// * `LB_NC_SHARE`: a file name; all engines on this machine that give the same one use one copy of all experts in RAM (the first fills it);
/// * `LB_NC_COLD_THREADS`: threads that compute the experts no card holds, on all sockets together (default: half the cores);
/// * `LB_NC_COUNTS`: a file of `layer expert count` lines: the most picked experts go on the cards (default: layer order);
/// * `LB_NC_COUNT_OUT`: write the counts with the picks of this run added to this file, every 512 tokens; given as
///   `LB_NC_COUNTS` at the next start, the experts are placed by real use;
/// * `LB_NC_SPLIT`: the first layer of the second and every further card (default: by the cards' budgets);
/// * `LB_NC_DISK_DIR`: read the file tier from the same file names in this folder; `LB_NC_DIRECT=1`: past the page cache;
/// * `LB_NC_FAR`: another machine's expert host (`rdma://10.0.0.1:7412`, `tcp://...`) that computes experts of the file tier
///   out of its RAM; `LB_NC_FAR_MS`: how long a step waits for it before the file is used (default 50); `LB_NC_FAR_WAIT`:
///   `spin:<us>` (default `spin:500`), `busy` or `block`;
/// * `LB_NC_TRIPS=1`: product by product instead of a layer a trip;
/// * `LB_NC_DELTA_HOST=1`: the delta-net layers' step and state on the processor instead of on the cards (attention too);
/// * `LB_NC_ATTN_HOST=1`: only the attention layers and their cache on the processor;
/// * `LB_NC_CELLS`: tokens of context the cards have room for from the start (default 8192; more is made when a text needs it);
/// * `LB_NC_GROW_FREE_MB`: when more context is needed and less than this would stay free beside old and new cells, the old ones go first (default 300);
/// * `LB_NC_BLOCK`: tokens of a prompt that go through a layer together (default 64; 0: each with launches of its own);
/// * `LB_NC_OVERLAP=0`: the processor does not prepare the next block while the cards work on this one;
/// * `LB_NC_SPLIT_TRIP=0`: a card waits for the experts the processor computes before it starts on a written token's layer;
/// * `LB_NC_PIPE`: without blocks, most tokens of a prompt on their way through the layers at once (default 64; 1: one after the other).
/// `room`: what `LB_NC_EXPERT_MB=auto` keeps free.
pub fn attach_from_env(m: &mut Model<'_>, g: &GgufSet, room: Room) -> R<Option<(Loaded, Arc<Mutex<Stats>>)>> {
    let Ok(cards) = std::env::var("LB_NC_CARDS") else { return Ok(None) };
    let var = |n: &str| std::env::var(n).ok().filter(|v| !v.is_empty());
    let nums = |n: &str, v: &str| -> R<Vec<usize>> { v.split(',').map(|x| x.trim().parse().map_err(|_| format!("{n}={v:?}: numbers separated by commas"))).collect() };
    // LB_NC_RUNTIME=hip: the cards are given by address in the order ROCm sees them (ROCR_VISIBLE_DEVICES), so the i-th is
    // HIP device i
    let cards = match var("LB_NC_RUNTIME").as_deref() {
        Some("hip") => cards.split(',').enumerate().map(|(i, c)| if c.trim().starts_with("hip:") { c.trim().to_string() } else { format!("hip:{i}@{}", c.trim()) }).collect::<Vec<_>>().join(","),
        Some(other) if other != "vulkan" && other != "cuda" => return Err(format!("LB_NC_RUNTIME={other:?}: hip, vulkan or cuda")),
        _ => cards,
    };
    let gpus = open_cards(&cards)?;
    let mut card_mb = nums("LB_NC_CARD_MB", &var("LB_NC_CARD_MB").unwrap_or_else(|| "14000".into()))?;
    if card_mb.len() == 1 {
        card_mb = vec![card_mb[0]; gpus.len()];
    }
    let k = Knobs {
        card_mb,
        expert_mb: match var("LB_NC_EXPERT_MB") {
            Some(_) if auto_experts() => Vec::new(),
            Some(v) => {
                let e = nums("LB_NC_EXPERT_MB", &v)?;
                if e.len() == 1 { vec![e[0]; gpus.len()] } else { e }
            }
            None => Vec::new(),
        },
        ram_mb: match var("LB_NC_RAM_MB") {
            Some(v) => v.parse().map_err(|_| format!("LB_NC_RAM_MB={v:?}"))?,
            None => 8000,
        },
        dense: true,
        auto: auto_experts().then_some(room),
        share: var("LB_NC_SHARE").map(PathBuf::from),
        disk_dir: var("LB_NC_DISK_DIR").map(PathBuf::from),
        direct: var("LB_NC_DIRECT").is_some_and(|v| v != "0"),
        chain: !var("LB_NC_TRIPS").is_some_and(|v| v != "0"),
        delta_on_card: !var("LB_NC_DELTA_HOST").is_some_and(|v| v != "0"),
        attn_on_card: !var("LB_NC_ATTN_HOST").is_some_and(|v| v != "0"),
        cells: match var("LB_NC_CELLS") {
            Some(v) => v.parse().map_err(|_| format!("LB_NC_CELLS={v:?}"))?,
            None => 8192,
        },
        cold_threads: match var("LB_NC_COLD_THREADS") {
            Some(v) => v.parse().map_err(|_| format!("LB_NC_COLD_THREADS={v:?}"))?,
            None => 0,
        },
        pipe: match var("LB_NC_PIPE") {
            Some(v) => v.parse().map_err(|_| format!("LB_NC_PIPE={v:?}"))?,
            None => 64,
        },
        split: match var("LB_NC_SPLIT") {
            Some(v) => nums("LB_NC_SPLIT", &v)?,
            None => Vec::new(),
        },
        block: match var("LB_NC_BLOCK") {
            Some(v) => v.parse().map_err(|_| format!("LB_NC_BLOCK={v:?}"))?,
            None => 64,
        },
        far: match var("LB_NC_FAR") {
            Some(addr) => {
                let mut f = FarKnobs::new(&addr);
                if let Some(v) = var("LB_NC_FAR_MS") {
                    f.deadline = std::time::Duration::from_millis(v.parse().map_err(|_| format!("LB_NC_FAR_MS={v:?}"))?);
                }
                if let Some(v) = var("LB_NC_FAR_WAIT") {
                    f.wait = lb_expert_host::placement::Wait::parse(&v).map_err(|e| format!("LB_NC_FAR_WAIT: {e}"))?;
                }
                Some(f)
            }
            None => None,
        },
    };
    let counts = match var("LB_NC_COUNTS") {
        Some(f) => tiers::parse_counts(&std::fs::read_to_string(&f).map_err(|e| format!("LB_NC_COUNTS, {f}: {e}"))?).map_err(|e| format!("LB_NC_COUNTS, {f}: {e}"))?,
        None => Counts::new(),
    };
    m.round = false;
    // (a draft file is taken in before: `Model::add_draft`)
    let (mut eng, loaded, stats) = DevEngine::load(m, g, gpus, &k, &counts)?;
    // the picks of real use, on top of the counts the placement came from: the next start places by them
    if let Some(f) = var("LB_NC_COUNT_OUT") {
        m.picks = Some(Mutex::new(counts.clone()));
        eng.count_out = Some(PathBuf::from(f));
    }
    m.engine = Some(Mutex::new(Box::new(eng)));
    Ok(Some((loaded, stats)))
}

impl Engine for DevEngine {
    fn token(&mut self, m: &Model<'_>, st: &mut State, tok: u32, want_logits: bool) -> Option<R<Option<Vec<f32>>>> {
        if !self.chain {
            return None;
        }
        self.tokens(m, st, &[tok], want_logits)
    }

    fn tokens(&mut self, m: &Model<'_>, st: &mut State, toks: &[u32], want_logits: bool) -> Option<R<Option<Vec<f32>>>> {
        if !self.chain {
            return None;
        }
        if toks.is_empty() {
            return Some(Ok(None));
        }
        if !self.delta_on_card {
            let r = self.run(m, st, toks, want_logits, false, &mut Vec::new());
            if r.is_ok() {
                self.note_counts(m, toks.len());
            }
            return Some(r);
        }
        // the delta-net layers' state lives on the cards: make them hold this sequence's, and mark the sequence afterwards
        let r = self.claim(st, toks.len()).and_then(|()| self.run(m, st, toks, want_logits, false, &mut Vec::new()));
        if r.is_ok() {
            self.owned_by(st);
            self.note_counts(m, toks.len());
        } else {
            self.owner = 0;
        }
        Some(r)
    }

    fn check_most(&self) -> usize {
        if self.chain && self.delta_on_card && self.block > 0 { self.cards.iter().map(|c| c.bufs.heads).min().unwrap_or(0) } else { 0 }
    }

    fn check(&mut self, m: &Model<'_>, st: &mut State, toks: &[u32]) -> Option<R<Vec<f32>>> {
        if toks.is_empty() || toks.len() > self.check_most() {
            return None;
        }
        let (at0, mut heads) = (st.pos, Vec::new());
        self.checked = None;
        self.checking = true;
        let r = self.claim(st, toks.len()).and_then(|()| self.run(m, st, toks, true, true, &mut heads));
        self.checking = false;
        if r.is_ok() {
            self.owned_by(st);
            self.checked = Some(Checked { stamp: self.stamp, at0, heads });
            self.note_counts(m, toks.len());
        } else {
            self.owner = 0;
        }
        Some(r.and_then(|l| l.ok_or_else(|| "no logits".into())))
    }

    /// The delta-net layers go back to before the checking pass and over the tokens that stay once more; nobody waits for it.
    fn take_back(&mut self, m: &Model<'_>, st: &mut State, keep: usize) -> R<()> {
        let c = self.checked.take().filter(|c| c.stamp == st.card && c.stamp == self.owner && keep > c.at0 && keep < st.pos).ok_or("the tokens to take back are not those of the last checking pass")?;
        let t = keep - c.at0;
        for card in &self.cards {
            let (g, b) = (&card.gpu, &card.bufs);
            let k = b.blk.first().ok_or("no room for a block")?;
            for (il, net) in &card.nets {
                let kept = card.kept.get(il).ok_or_else(|| format!("layer {il} kept nothing"))?;
                let (conv, state) = (net.shape.conv_len(), net.shape.state_len());
                g.ik_copy(&kept.conv, (conv, 0), &net.conv, (conv, 0), conv);
                g.ik_copy(&kept.state, (state, 0), &net.state, (state, 0), state);
                net.steps(g, t, &kept.out, b.heads * b.out_len, (3 * m.cfg.n_embd, b.out_len), &k.mx, self.block * b.mx_len, &k.y, self.block * b.y_len);
            }
            g.flush_queue();
        }
        if m.draft.is_some() {
            st.seen = c.heads.get(t - 1).cloned().ok_or("the checking pass kept no reads of the head")?;
        }
        self.owned_by(st);
        Ok(())
    }

    fn draft(&mut self, m: &Model<'_>, st: &mut State, streams: &[f32]) -> Option<R<(Vec<f32>, Vec<f32>)>> {
        if !self.chain || self.host.stages.len() == self.host.trunk {
            return None;
        }
        let mut go = || {
            let mut flights = vec![Flight { streams: streams.to_vec(), carry: Carry { group: Vec::new(), router: None, mixed: false, cell: Vec::new() }, pos: self.host.trunk, end: self.host.stages.len(), at: st.pos, want_logits: true }];
            loop {
                let (works, _) = self.host.prepare(m, st, &[&flights[0]], false)?;
                let trip = self.set_off(m, works, vec![0], &[flights[0].at], false, 0, &[], &[])?;
                let (logits, ended) = self.land(m, trip, &mut flights)?;
                if let Some(after) = ended.into_iter().next() {
                    return Ok((logits.ok_or("no logits from the draft block")?, after));
                }
            }
        };
        Some(go())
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
                    ys[k] = self.host.bank.run(&[Job { key: (il as u16, ex as u16), x: narrow, bytes: None }])?.pop();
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
        st.served.add(&served);
        let ys: Vec<Vec<f32>> = ys.into_iter().enumerate().map(|(k, y)| y.ok_or_else(|| format!("layer {il}: picked expert {} got no result", ids[k]))).collect::<R<_>>()?;
        Ok((ys, shared_out.ok_or("no shared expert output")?))
    }
}
