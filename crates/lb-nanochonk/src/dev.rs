//! The cards as an [`Engine`]: the big matrix products of the `nemochonk` trunk on one or more cards (CubeCL), the routed
//! experts in tiers. The kernels: for the Q8_0 matrices `lb_q4_gpu::q8mv` (tuned on a P100) or the generic `lb_q4_gpu::iq`,
//! whichever the card's profile names (`LB_Q8MV_LANES`, 0 = generic); for the MXFP4 experts `lb_q4_gpu::mxmv`
//! (`LB_MXMV_LANES_SHORT` / `_LONG` for rows of up to 1024 values / longer). Everything between the products stays on the
//! host in `model.rs`, and so does the state of a sequence. A group of products on one input is one trip to a card.
//!
//! The tiers of the routed experts (`tiers.rs` decides, most picked first):
//! 1. on a card, in a bank a layer and card: the picked ones of a token run as one routed launch (`MxMat::multi`);
//! 2. in RAM, a copy of their own: the processor does them while the cards work;
//! 3. in the weight file: read when the router asks (`pread`, optionally past the page cache), then as tier 2. The file is
//!    the model's own (on c4: the Optane copy) or the same file names in another folder (`disk_dir`: the SSD copy).
//!
//! Numbers: the same as the processor path with llama.cpp's rounding off, up to the order of f32 sums in the kernels.

use crate::engine::Engine;
use crate::tiers::{self, Counts, Place, Plan, Served};
use crate::weights::{sub, FfnW, MixerW, Moe};
use crate::{math, Model};
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{self, IqMat};
use lb_q4_gpu::mxmv::MxMat;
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
}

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
    banks: HashMap<usize, Bank>,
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
        let m = &self.dense[&k];
        let o = self.gpu.scratch(m.rows() * 4);
        match m {
            Dense::Iq(m) => iq::qmv(&self.gpu, &self.tab, m, x, n, 0, &o, m.rows, 0),
            Dense::Q8(m) => m.go(&self.gpu, x, n, (0, 0, 1), &o, m.rows, (0, 0), 1, &self.zero, 2, self.tune.q8_lanes),
        }
        (o, m.rows())
    }
}

/// One shard of the weight file for the file tier.
struct Shard {
    base: usize,
    len: usize,
    file: std::fs::File,
}

pub struct DevEngine {
    cards: Vec<Card>,
    plan: Plan,
    /// (layer, expert) -> (up bytes, down bytes)
    ram: HashMap<(usize, usize), (Vec<u8>, Vec<u8>)>,
    shards: Vec<Shard>,
    direct: bool,
    latent: usize,
    stats: Arc<Mutex<Stats>>,
}

fn key(w: &QuantMat<'_>) -> usize {
    w.bytes.as_ptr() as usize
}

/// The dense matrices of the model in running order (what `Model::group` asks for), each once.
pub fn dense_list<'m, 'a>(m: &'m Model<'a>) -> Vec<&'m QuantMat<'a>> {
    let mut v: Vec<&QuantMat<'a>> = Vec::new();
    for l in &m.w.layers {
        match &l.mixer {
            MixerW::Delta(d) => v.extend([&d.wq, &d.wk, &d.wv, &d.beta, &d.alpha, &d.wg, &d.wo]),
            MixerW::Attn(a) => v.extend([&a.wq, &a.wk, &a.wv, &a.wo]),
        }
        match &l.ffn {
            FfnW::None => {}
            FfnW::Dense { up, down, .. } => v.extend([up, down]),
            FfnW::Moe { moe, .. } => v.extend([&moe.up_shexp, &moe.down_shexp]),
        }
    }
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
        let mut cards: Vec<Card> = gpus
            .into_iter()
            .map(|gpu| {
                let (tab, ids, zero) = (iq::tables(&gpu), gpu.upload_u32(vec![0u32; 2 * MAX_K]), gpu.upload_u32(vec![0u32; 2]));
                Card { tune: Tune::of(&gpu), gpu, tab, inputs: HashMap::new(), ids, zero, hbuf: HashMap::new(), dense: HashMap::new(), banks: HashMap::new() }
            })
            .collect();
        let budget: Vec<usize> = k.card_mb.iter().map(|mb| mb << 20).collect();
        // 1. the dense matrices: the first card with room, in running order
        if k.dense {
            for w in dense_list(m) {
                let Some(ci) = (0..cards.len()).find(|&i| loaded.dense_bytes[i] + w.bytes.len() <= budget[i]) else { continue };
                let card = &mut cards[ci];
                let mat = if card.tune.q8_lanes > 0 && w.ty == lb_gguf::GgmlType::Q8_0 && w.cols % 32 == 0 { Dense::Q8(Q8Mat::upload(&card.gpu, w, 1)?) } else { Dense::Iq(IqMat::upload(&card.gpu, w.ty, w.rows, w.cols, w.bytes)?) };
                card.dense.insert(key(w), mat);
                loaded.dense_bytes[ci] += w.bytes.len();
            }
            for (ci, card) in cards.iter().enumerate() {
                card.gpu.sync().map_err(|e| format!("card {ci} after the dense matrices: {e}"))?;
            }
        }
        // 2. the experts: cards with what is left of their budgets, then RAM, then the file
        let (layers, expert_bytes) = expert_layers(m);
        let left: Vec<usize> = (0..cards.len()).map(|i| budget[i].saturating_sub(loaded.dense_bytes[i])).collect();
        let plan = tiers::plan(&layers, c.n_expert, expert_bytes, &left, k.ram_mb << 20, counts);
        let mut ram = HashMap::new();
        for &il in &layers {
            let FfnW::Moe { moe, .. } = &m.w.layers[il].ffn else { unreachable!() };
            let (ff, lat) = (moe.ff, c.latent);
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
        loaded.load_s = t0.elapsed().as_secs_f64();
        let stats = Arc::new(Mutex::new(Stats::default()));
        Ok((DevEngine { cards, plan, ram, shards, direct: k.direct, latent: c.latent, stats: stats.clone() }, loaded, stats))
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

    /// One expert on the processor from the bytes of its two matrices.
    fn cpu_expert(m: &Moe<'_>, latent: usize, up: &[u8], down: &[u8], narrow: &[f32], clamp: f32) -> Vec<f32> {
        let mut h = cpu_mv(&QuantMat::new(m.up_exps.ty, m.ff, latent, up), narrow);
        math::relu_sqr(&mut h, clamp);
        cpu_mv(&QuantMat::new(m.down_exps.ty, latent, m.ff, down), &h)
    }
}

impl Engine for DevEngine {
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
        let place = &self.plan.place[&il];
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
                    let (up, down) = &self.ram[&(il, ex)];
                    ys[k] = Some(Self::cpu_expert(m, lat, up, down, narrow, clamp));
                    served.ram += 1;
                }
                Place::Disk => {
                    let td = Instant::now();
                    let up = self.read_file(sub(&m.up_exps, ex * ff, ff).bytes)?;
                    let down = self.read_file(sub(&m.down_exps, ex * lat, lat).bytes)?;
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
