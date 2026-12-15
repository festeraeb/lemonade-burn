//! Device forward of kimi-linear (CubeCL kernels: wgpu/Vulkan, or CUDA with the `cuda` feature), one token at a time, op for op the CPU pass
//! in `lib.rs`. Dense weights live on the card at file density. The experts of the first `res` MoE layers live on the card as one buffer a
//! layer (whole layers resident, no read-back); the other layers use a ring of fixed-size LRU slots filled from the host mmap after the
//! router's ids are read back (misses are copied to the card, never computed on the CPU). `Q5_0` tensors (this file's `ssm_f_b` / `ssm_g_b`)
//! are re-encoded as `Q8_0` at upload, which is exact (5-bit values times the same scale fit in int8).
//! The MLA cache is f32 on the device (the CPU path rounds it to f16 by default: compare with `LB_KIMI_KV16=0`).

use crate::{Config, Ffn, Layer, Mixer, Model};
use anyhow::{bail, Result};
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::cubecl_server::Handle;
use lb_q4_gpu::iq::{qmv, qmv_multi, tables, IqMat};
use lb_q4_gpu::Gpu;
use std::collections::HashMap;

enum DMixer {
    Kda { q: IqMat, k: IqMat, v: IqMat, conv: Handle, cstate: Handle, s: Handle, f_a: IqMat, f_b: IqMat, g_a: IqMat, g_b: IqMat, beta: IqMat, a: Handle, dt: Handle, o_norm: Handle, o: IqMat },
    Mla { q: IqMat, kv_a: IqMat, kv_a_norm: Handle, wk_b: IqMat, wv_b: IqMat, o: IqMat, cache: Handle, kq: Option<(Handle, Handle)> },
}

enum DFfn {
    /// gate, up, down as two column halves (the matvec kernel holds at most 8192 columns of x)
    Dense { gate: IqMat, up: IqMat, down: [IqMat; 2] },
    Moe { router: IqMat, bias: Handle, sh_gate: IqMat, sh_up: IqMat, sh_down: IqMat },
}

struct DLayer {
    attn_norm: Handle,
    ffn_norm: Handle,
    mixer: DMixer,
    ffn: DFfn,
}

/// All experts of a layer on the card: `[expert][gate | up | down]`, each part padded to 4 bytes.
struct ResLayer {
    h: Handle,
    words: usize,
    stride: usize,
    off: [usize; 3],
}

type ExpertSrc<'q> = [&'q [u8]; 3];

fn pack_slot(bytes: ExpertSrc<'_>, slot_bytes: usize) -> Vec<u32> {
    let mut words = vec![0u32; slot_bytes / 4];
    // SAFETY: a u32 slice viewed as bytes (every bit pattern valid, alignment only relaxes); little endian like the file and the shaders
    let buf: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, slot_bytes) };
    let mut o = 0usize;
    for b in bytes {
        buf[o..o + b.len()].copy_from_slice(b);
        o = (o + b.len()).div_ceil(4) * 4;
    }
    words
}

/// LRU ring of fixed-size expert slots (gate, up, down back to back) for the layers that are not resident.
struct Slots {
    handles: Vec<Handle>,
    slot_bytes: usize,
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    used: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
    bytes_in: u64,
    fill_s: f64,
}

impl Slots {
    fn new(gpu: &Gpu, n: usize, slot_bytes: usize) -> Self {
        let handles = (0..n).map(|_| gpu.client.empty(slot_bytes)).collect();
        Slots { handles, slot_bytes, map: HashMap::new(), owner: vec![None; n], used: vec![0; n], tick: 0, hits: 0, misses: 0, bytes_in: 0, fill_s: 0.0 }
    }

    /// The slots holding the experts `ids` of layer `il` (in order), filling the missing ones from the host bytes. The slots of the set are
    /// not evicted by each other. Misses are packed on all cores, then queued together.
    fn ensure_set<'q>(&mut self, gpu: &Gpu, il: usize, ids: &[usize], src: &(dyn Fn(usize) -> ExpertSrc<'q> + Sync)) -> Vec<usize> {
        use rayon::prelude::*;
        let t0 = std::time::Instant::now();
        let mut out = vec![usize::MAX; ids.len()];
        let mut protect: Vec<usize> = Vec::new();
        let mut miss: Vec<usize> = Vec::new();
        for (i, &e) in ids.iter().enumerate() {
            self.tick += 1;
            if let Some(&s) = self.map.get(&(il, e)) {
                self.used[s] = self.tick;
                self.hits += 1;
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
        let mut victim_of: Vec<(usize, usize)> = Vec::new();
        for &e in &miss {
            let s = (0..self.handles.len())
                .filter(|i| !protect.contains(i))
                .min_by_key(|&i| (self.owner[i].is_some(), self.used[i]))
                .expect("a free ring slot: raise the ring budget");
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
        let packed: Vec<Vec<u32>> = victim_of.par_iter().map(|&(e, _)| pack_slot(src(e), sb)).collect();
        for ((_, s), w) in victim_of.iter().zip(packed) {
            gpu.write_u32_owned(&self.handles[*s], w);
            self.bytes_in += sb as u64;
        }
        for (i, &e) in ids.iter().enumerate() {
            if out[i] == usize::MAX {
                out[i] = self.map[&(il, e)];
            }
        }
        self.fill_s += t0.elapsed().as_secs_f64();
        out
    }
}

struct Ws {
    h: Handle,
    xn: Handle,
    qkv: Handle,
    conv_out: Handle,
    fa: Handle,
    fb: Handle,
    braw: Handle,
    g: Handle,
    beta: Handle,
    o: Handle,
    za: Handle,
    z: Handle,
    gated: Handle,
    aout: Handle,
    q: Handle,
    kvp: Handle,
    qabs: Handle,
    scores: Handle,
    ctx: Handle,
    vout: Handle,
    ids32: Handle,
    pos: Handle,
    gate: Handle,
    up: Handle,
    hid: Handle,
    d1: Handle,
    d2: Handle,
    logits_r: Handle,
    routes: Handle,
    weights: Handle,
    sh_g: Handle,
    sh_u: Handle,
    sh_h: Handle,
    sh_o: Handle,
    eg: Handle,
    eu: Handle,
    eh: Handle,
    ey: Handle,
    sg30: Handle,
    logits: Handle,
}

/// `LB_KIMI_KV=q8`: the MLA cache as q8_0 (the CPU path takes the same variable and rounds the same way)
pub fn kv_q8_on() -> bool {
    crate::kv_q8()
}

fn zeros(gpu: &Gpu, n: usize) -> Handle {
    gpu.upload_f32(&vec![0f32; n])
}

/// Q5_0 blocks re-encoded as Q8_0 blocks (same f16 scale, values `q - 16` as int8): exact.
fn q5_0_to_q8_0(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / 22 * 34);
    for b in bytes.chunks_exact(22) {
        out.extend_from_slice(&b[0..2]);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let mut q = [0i8; 32];
        for j in 0..16 {
            let byte = b[6 + j];
            q[j] = (((byte & 0x0f) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16) as i8;
            q[j + 16] = (((byte >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16) as i8;
        }
        out.extend(q.iter().map(|&v| v as u8));
    }
    out
}

fn up(gpu: &Gpu, w: &QuantMat<'_>, bytes: &mut usize) -> Result<IqMat> {
    let (ty, data): (GgmlType, std::borrow::Cow<'_, [u8]>) = if w.ty == GgmlType::Q5_0 { (GgmlType::Q8_0, q5_0_to_q8_0(w.bytes).into()) } else { (w.ty, w.bytes.into()) };
    let m = IqMat::upload(gpu, ty, w.rows, w.cols, &data).map_err(|e| anyhow::anyhow!(e))?;
    *bytes += m.bytes_on_device();
    Ok(m)
}

/// Columns `[c0, c0 + n)` of every row (whole blocks) as their own matrix.
fn up_cols(gpu: &Gpu, w: &QuantMat<'_>, c0: usize, n: usize, bytes: &mut usize) -> Result<IqMat> {
    let (bv, bb) = w.ty.block().unwrap();
    assert!(c0 % bv == 0 && n % bv == 0);
    let rb = w.row_bytes();
    let (o, l) = (c0 / bv * bb, n / bv * bb);
    let mut data = Vec::with_capacity(w.rows * l);
    for r in 0..w.rows {
        data.extend_from_slice(&w.bytes[r * rb + o..r * rb + o + l]);
    }
    let m = IqMat::upload(gpu, w.ty, w.rows, n, &data).map_err(|e| anyhow::anyhow!(e))?;
    *bytes += m.bytes_on_device();
    Ok(m)
}

fn f32mat(gpu: &Gpu, v: &[f32], rows: usize, cols: usize) -> Result<IqMat> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    IqMat::upload(gpu, GgmlType::F32, rows, cols, &bytes).map_err(|e| anyhow::anyhow!(e))
}

fn per_part(q: &QuantMat<'_>, n_expert: usize) -> usize {
    (q.row_bytes() * q.rows / n_expert).div_ceil(4) * 4
}

fn expert_parts<'q>(l: &'q Layer<'_>, e: usize, n_expert: usize) -> Option<ExpertSrc<'q>> {
    let Ffn::Moe { gate_exps, up_exps, down_exps, .. } = &l.ffn else { return None };
    let eb = |q: &'q QuantMat<'_>| {
        let per = q.row_bytes() * q.rows / n_expert;
        &q.bytes[e * per..(e + 1) * per]
    };
    Some([eb(gate_exps), eb(up_exps), eb(down_exps)])
}

fn build_res(gpu: &Gpu, c: &Config, l: &Layer<'_>) -> ResLayer {
    let Ffn::Moe { gate_exps, up_exps, down_exps, .. } = &l.ffn else { unreachable!() };
    let (pg, pu, pd) = (per_part(gate_exps, c.n_expert), per_part(up_exps, c.n_expert), per_part(down_exps, c.n_expert));
    let stride = pg + pu + pd;
    let mut buf = vec![0u8; stride * c.n_expert];
    for e in 0..c.n_expert {
        let o = e * stride;
        for (q, off) in [(gate_exps, 0), (up_exps, pg), (down_exps, pg + pu)] {
            let per = q.row_bytes() * q.rows / c.n_expert;
            buf[o + off..o + off + per].copy_from_slice(&q.bytes[e * per..(e + 1) * per]);
        }
    }
    let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let n = words.len();
    ResLayer { h: gpu.upload_u32(words), words: n, stride, off: [0, pg, pg + pu] }
}

/// One device and the consecutive layers it holds: its own dense weights, whole resident expert layers and LRU ring.
struct Shard {
    gpu: Gpu,
    tab: Handle,
    ws: Ws,
    res: Vec<Option<ResLayer>>,
    slots: Slots,
    range: std::ops::Range<usize>,
    out_norm: Option<Handle>,
    output: Option<IqMat>,
    dense_bytes: usize,
    res_layers: usize,
}

/// What one device gets: its layers and its expert budget (`expert_mb` for whole layers + ring, of which `ring_mb` is the ring).
#[derive(Clone, Debug)]
pub struct ShardCfg {
    pub layers: std::ops::Range<usize>,
    pub expert_mb: usize,
    pub ring_mb: usize,
    pub res_override: Option<usize>,
}

pub struct DevModel<'m, 'a> {
    m: &'m Model<'a>,
    layers: Vec<DLayer>,
    shards: Vec<Shard>,
    cap: usize,
    pub dense_bytes: usize,
    pub res_layers: usize,
    pipe_depth: usize,
    pub wait_s: std::cell::Cell<f64>,
    pub readback_s: std::cell::Cell<f64>,
    /// seconds moving the hidden state between devices
    pub xfer_s: std::cell::Cell<f64>,
    /// timing aid: stop after this many layers (no logits)
    pub stop_after: Option<usize>,
    /// `LB_KIMI_TRACE=file`: (layer, picked experts) of every ring-path layer, written at drop (text, one line a token-layer)
    trace: std::cell::RefCell<Vec<(usize, Vec<usize>)>>,
    trace_path: Option<String>,
}

impl Drop for DevModel<'_, '_> {
    fn drop(&mut self) {
        if let Some(p) = &self.trace_path {
            let t = self.trace.borrow();
            let mut out = String::new();
            for (il, ids) in t.iter() {
                out.push_str(&format!("{il}"));
                for e in ids {
                    out.push_str(&format!(" {e}"));
                }
                out.push('\n');
            }
            let _ = std::fs::write(p, out);
        }
    }
}

fn build_ws(gpu: &Gpu, c: &Config, cap: usize) -> Ws {
    let (ne, di, hd, nh, kk) = (c.n_embd, c.d_inner(), c.kda_dim, c.n_head, c.n_used);
    Ws {
        h: zeros(gpu, ne),
        xn: zeros(gpu, ne),
        qkv: zeros(gpu, 3 * di),
        conv_out: zeros(gpu, 3 * di),
        fa: zeros(gpu, hd),
        fb: zeros(gpu, di),
        braw: zeros(gpu, nh),
        g: zeros(gpu, di),
        beta: zeros(gpu, nh),
        o: zeros(gpu, di),
        za: zeros(gpu, hd),
        z: zeros(gpu, di),
        gated: zeros(gpu, di),
        aout: zeros(gpu, ne),
        q: zeros(gpu, nh * c.k_mla),
        kvp: zeros(gpu, c.kv_lora + c.n_rot),
        qabs: zeros(gpu, nh * c.kv_lora),
        scores: zeros(gpu, nh * cap),
        ctx: zeros(gpu, nh * c.kv_lora),
        vout: zeros(gpu, nh * c.v_mla),
        ids32: gpu.upload_u32((0..nh as u32).flat_map(|k| [k, 0]).collect()),
        pos: gpu.upload_u32(vec![0]),
        gate: zeros(gpu, c.ff_dense),
        up: zeros(gpu, c.ff_dense),
        hid: zeros(gpu, c.ff_dense),
        d1: zeros(gpu, ne),
        d2: zeros(gpu, ne),
        logits_r: zeros(gpu, c.n_expert),
        routes: gpu.upload_u32(vec![0; 2 * kk]),
        weights: zeros(gpu, kk),
        sh_g: zeros(gpu, c.ff_exp),
        sh_u: zeros(gpu, c.ff_exp),
        sh_h: zeros(gpu, c.ff_exp),
        sh_o: zeros(gpu, ne),
        eg: zeros(gpu, 2 * kk * c.ff_exp),
        eu: zeros(gpu, kk * c.ff_exp),
        eh: zeros(gpu, kk * c.ff_exp),
        ey: zeros(gpu, kk * ne),
        sg30: gpu.upload_f32(&[30.0]),
        logits: zeros(gpu, c.vocab),
    }
}

fn layer_expert_bytes(c: &Config, l: &Layer<'_>) -> usize {
    let Ffn::Moe { gate_exps, up_exps, down_exps, .. } = &l.ffn else { return 0 };
    (per_part(gate_exps, c.n_expert) + per_part(up_exps, c.n_expert) + per_part(down_exps, c.n_expert)) * c.n_expert
}

impl<'m, 'a> DevModel<'m, 'a> {
    /// One device holding every layer (`expert_mb` for whole layers + ring, of which `ring_mb` is the ring).
    pub fn new(m: &'m Model<'a>, gpu: Gpu, cap: usize, expert_mb: usize, ring_mb: usize, res_override: Option<usize>) -> Result<Self> {
        let n = m.cfg.n_layer;
        Self::new_sharded(m, vec![gpu], cap, &[ShardCfg { layers: 0..n, expert_mb, ring_mb, res_override }])
    }

    /// Several devices, consecutive layer ranges (`cfg[i].layers` must tile `0..n_layer`); the hidden state (`n_embd` floats) crosses
    /// devices once at every boundary, through the host.
    pub fn new_sharded(m: &'m Model<'a>, gpus: Vec<Gpu>, cap: usize, cfg: &[ShardCfg]) -> Result<Self> {
        let c = &m.cfg;
        let (ne, di, hd, nh) = (c.n_embd, c.d_inner(), c.kda_dim, c.n_head);
        if hd != 128 || c.n_expert != 256 {
            bail!("the device kernels are written for head dim 128 and 256 experts");
        }
        if gpus.len() != cfg.len() || cfg.is_empty() || cfg[0].layers.start != 0 || cfg.last().unwrap().layers.end != c.n_layer || cfg.windows(2).any(|w| w[0].layers.end != w[1].layers.start) {
            bail!("shard layer ranges must tile 0..{} one per device", c.n_layer);
        }
        let kv_q8 = kv_q8_on();
        let mut layers: Vec<DLayer> = Vec::new();
        let mut shards: Vec<Shard> = Vec::new();
        let n_shards = cfg.len();
        for (si, (gpu, sc)) in gpus.into_iter().zip(cfg).enumerate() {
            let tab = tables(&gpu);
            let mut bytes = 0usize;
            for il in sc.layers.clone() {
                let l = &m.layers[il];
                let mixer = match &l.mixer {
                    Mixer::Kda(w) => {
                        let conv: Vec<f32> = [&w.q_conv, &w.k_conv, &w.v_conv].iter().flat_map(|v| v.iter().copied()).collect();
                        DMixer::Kda {
                            q: up(&gpu, &w.q, &mut bytes)?,
                            k: up(&gpu, &w.k, &mut bytes)?,
                            v: up(&gpu, &w.v, &mut bytes)?,
                            conv: gpu.upload_f32(&conv),
                            cstate: zeros(&gpu, (c.d_conv - 1) * 3 * di),
                            s: zeros(&gpu, nh * hd * hd),
                            f_a: up(&gpu, &w.f_a, &mut bytes)?,
                            f_b: up(&gpu, &w.f_b, &mut bytes)?,
                            g_a: up(&gpu, &w.g_a, &mut bytes)?,
                            g_b: up(&gpu, &w.g_b, &mut bytes)?,
                            beta: up(&gpu, &w.beta, &mut bytes)?,
                            a: gpu.upload_f32(&w.a),
                            dt: gpu.upload_f32(&w.dt_bias),
                            o_norm: gpu.upload_f32(&w.o_norm),
                            o: up(&gpu, &w.o, &mut bytes)?,
                        }
                    }
                    Mixer::Mla(w) => DMixer::Mla {
                        q: up(&gpu, &w.q, &mut bytes)?,
                        kv_a: up(&gpu, &w.kv_a, &mut bytes)?,
                        kv_a_norm: gpu.upload_f32(&w.kv_a_norm),
                        wk_b: up(&gpu, &w.wk_b, &mut bytes)?,
                        wv_b: up(&gpu, &w.wv_b, &mut bytes)?,
                        o: up(&gpu, &w.o, &mut bytes)?,
                        cache: if kv_q8 { zeros(&gpu, 1) } else { zeros(&gpu, cap * (c.kv_lora + c.n_rot)) },
                        kq: if kv_q8 { Some((gpu.upload_u32(vec![0u32; cap * (c.kv_lora + c.n_rot) / 4]), zeros(&gpu, cap * (c.kv_lora + c.n_rot) / 32))) } else { None },
                    },
                };
                let ffn = match &l.ffn {
                    Ffn::Dense { gate, up: u, down } => {
                        let half = down.cols / 2;
                        DFfn::Dense { gate: up(&gpu, gate, &mut bytes)?, up: up(&gpu, u, &mut bytes)?, down: [up_cols(&gpu, down, 0, half, &mut bytes)?, up_cols(&gpu, down, half, half, &mut bytes)?] }
                    }
                    Ffn::Moe { router, probs_b, sh_gate, sh_up, sh_down, .. } => DFfn::Moe {
                        router: f32mat(&gpu, router, c.n_expert, ne)?,
                        bias: gpu.upload_f32(probs_b),
                        sh_gate: up(&gpu, sh_gate, &mut bytes)?,
                        sh_up: up(&gpu, sh_up, &mut bytes)?,
                        sh_down: up(&gpu, sh_down, &mut bytes)?,
                    },
                };
                layers.push(DLayer { attn_norm: gpu.upload_f32(&l.attn_norm), ffn_norm: gpu.upload_f32(&l.ffn_norm), mixer, ffn });
            }
            let (out_norm, output) = if si + 1 == n_shards { (Some(gpu.upload_f32(&m.output_norm)), Some(up(&gpu, &m.output, &mut bytes)?)) } else { (None, None) };
            let _ = gpu.sync();
            // expert residency on this device: whole layers first, the ring from the rest of the budget
            let moe: Vec<usize> = sc.layers.clone().filter(|&i| matches!(m.layers[i].ffn, Ffn::Moe { .. })).collect();
            let layer_bytes = |il: usize| layer_expert_bytes(c, &m.layers[il]);
            let slot_bytes = moe.iter().map(|&il| layer_bytes(il) / c.n_expert).max().unwrap_or(4);
            let ring_slots = ((sc.ring_mb * 1_000_000) / slot_bytes.max(1)).max(c.n_used * 2);
            let mut left = (sc.expert_mb * 1_000_000).saturating_sub(ring_slots * slot_bytes);
            let mut res: Vec<Option<ResLayer>> = (0..c.n_layer).map(|_| None).collect();
            let mut n_res = 0usize;
            for &il in &moe {
                let want = match sc.res_override {
                    Some(n) => n_res < n,
                    None => layer_bytes(il) <= left,
                };
                if !want {
                    break;
                }
                res[il] = Some(build_res(&gpu, c, &m.layers[il]));
                let _ = gpu.sync();
                left = left.saturating_sub(layer_bytes(il));
                n_res += 1;
            }
            let slots = Slots::new(&gpu, ring_slots, slot_bytes);
            let ws = build_ws(&gpu, c, cap);
            let _ = gpu.sync();
            eprintln!(
                "kimi device {si} (layers {}..{}): dense {:.0} MB, {} whole expert layers resident ({:.0} MB), ring {} slots x {:.2} MB = {:.0} MB, MLA cache cap {}",
                sc.layers.start,
                sc.layers.end,
                bytes as f64 / 1e6,
                n_res,
                moe.iter().take(n_res).map(|&i| layer_bytes(i)).sum::<usize>() as f64 / 1e6,
                ring_slots,
                slot_bytes as f64 / 1e6,
                (ring_slots * slot_bytes) as f64 / 1e6,
                cap
            );
            shards.push(Shard { gpu, tab, ws, res, slots, range: sc.layers.clone(), out_norm, output, dense_bytes: bytes, res_layers: n_res });
        }
        let pipe_depth = std::env::var("LB_KIMI_PIPE").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let dense_bytes = shards.iter().map(|s| s.dense_bytes).sum();
        let res_layers = shards.iter().map(|s| s.res_layers).sum();
        Ok(Self { m, layers, shards, cap, dense_bytes, res_layers, pipe_depth, wait_s: Default::default(), readback_s: Default::default(), xfer_s: Default::default(), stop_after: None, trace: Default::default(), trace_path: std::env::var("LB_KIMI_TRACE").ok() })
    }

    pub fn expert_stats(&self) -> (u64, u64, u64, f64) {
        self.shards.iter().fold((0, 0, 0, 0.0), |a, s| (a.0 + s.slots.hits, a.1 + s.slots.misses, a.2 + s.slots.bytes_in, a.3 + s.slots.fill_s))
    }

    pub fn reset_stats(&mut self) {
        for s in &mut self.shards {
            s.slots.hits = 0;
            s.slots.misses = 0;
            s.slots.bytes_in = 0;
            s.slots.fill_s = 0.0;
        }
        self.wait_s.set(0.0);
        self.readback_s.set(0.0);
        self.xfer_s.set(0.0);
    }

    pub fn reset(&mut self) {
        let c = &self.m.cfg;
        for sh in &self.shards {
            for il in sh.range.clone() {
                let l = &self.layers[il];
                if let DMixer::Kda { cstate, s, .. } = &l.mixer {
                    sh.gpu.write_f32(cstate, &vec![0f32; (c.d_conv - 1) * 3 * c.d_inner()]);
                    sh.gpu.write_f32(s, &vec![0f32; c.n_head * c.kda_dim * c.kda_dim]);
                }
            }
        }
    }

    pub fn forward(&mut self, tok: u32, pos: usize, want_logits: bool) -> Result<Vec<f32>> {
        let m = self.m;
        let c = &m.cfg;
        if pos >= self.cap {
            bail!("position {pos} beyond the device context {}", self.cap);
        }
        if pos == 0 {
            self.reset();
        }
        let (ne, di, hd, nh, kk, ff) = (c.n_embd, c.d_inner(), c.kda_dim, c.n_head, c.n_used, c.ff_exp);
        let emb = m.embed(tok);
        let n_shards = self.shards.len();
        let mut carry: Option<Vec<f32>> = Some(emb);
        let mut logits_out: Vec<f32> = Vec::new();
        for si in 0..n_shards {
            let (before, rest) = self.shards.split_at_mut(si);
            let _ = before;
            let sh = &mut rest[0];
            let g = &sh.gpu;
            let (w, tab) = (&sh.ws, &sh.tab);
            let t0 = std::time::Instant::now();
            g.write_f32(&w.h, carry.as_ref().unwrap());
            g.qw_write_u32(&w.pos, &[pos as u32]);
            if si > 0 {
                self.xfer_s.set(self.xfer_s.get() + t0.elapsed().as_secs_f64());
            }
            let mut h = w.h.clone();
            let mut pend: std::collections::VecDeque<lb_q4_gpu::PendingRead<'_>> = std::collections::VecDeque::new();
            for il in sh.range.clone() {
                if self.stop_after.is_some_and(|n| il >= n) {
                    break;
                }
                let (dl, hl) = (&self.layers[il], &m.layers[il]);
                let (xn, _) = g.qw_rms(&h, &dl.attn_norm, 1, ne, c.eps);
                match &dl.mixer {
                    DMixer::Kda { q, k, v, conv, cstate, s, f_a, f_b, g_a, g_b, beta, a, dt, o_norm, o } => {
                        qmv(g, tab, q, &xn, ne, 0, &w.qkv, 3 * di, 0);
                        qmv(g, tab, k, &xn, ne, 0, &w.qkv, 3 * di, di);
                        qmv(g, tab, v, &xn, ne, 0, &w.qkv, 3 * di, 2 * di);
                        g.km_conv(&w.qkv, conv, cstate, &w.conv_out, 3 * di, c.d_conv);
                        g.km_l2(&w.conv_out, 3 * di, 2 * nh, hd, c.eps);
                        qmv(g, tab, f_a, &xn, ne, 0, &w.fa, hd, 0);
                        qmv(g, tab, f_b, &w.fa, hd, 0, &w.fb, di, 0);
                        qmv(g, tab, beta, &xn, ne, 0, &w.braw, nh, 0);
                        g.km_gates(&w.fb, dt, a, &w.braw, &w.g, &w.beta, nh, hd);
                        g.km_kda_recur(s, &w.conv_out, &w.beta, &w.g, &w.o, nh, hd);
                        qmv(g, tab, g_a, &xn, ne, 0, &w.za, hd, 0);
                        qmv(g, tab, g_b, &w.za, hd, 0, &w.z, di, 0);
                        g.km_gnorm(&w.o, &w.z, o_norm, &w.gated, nh, hd, c.eps);
                        qmv(g, tab, o, &w.gated, di, 0, &w.aout, ne, 0);
                    }
                    DMixer::Mla { q, kv_a, kv_a_norm, wk_b, wv_b, o, cache, kq } => {
                        let (lora, rope) = (c.kv_lora, c.n_rot);
                        let cache_len = self.cap * (lora + rope);
                        qmv(g, tab, q, &xn, ne, 0, &w.q, nh * c.k_mla, 0);
                        qmv(g, tab, kv_a, &xn, ne, 0, &w.kvp, lora + rope, 0);
                        if let Some((kqh, ksh)) = kq {
                            g.km_mla_prep_q8(&w.kvp, kv_a_norm, kqh, ksh, self.cap, &w.pos, lora, rope, c.eps);
                        } else {
                            g.km_mla_prep(&w.kvp, kv_a_norm, cache, cache_len, &w.pos, lora, rope, c.eps);
                        }
                        let k0 = IqMat { rows: lora, ..wk_b.clone() };
                        qmv_multi(g, tab, &k0, &w.q, nh * c.k_mla, 0, &w.qabs, nh * lora, 0, nh, lora * wk_b.row_bytes, c.k_mla, &w.ids32, 2 * nh);
                        if let Some((kqh, ksh)) = kq {
                            g.km_mla_attend_q8(&w.qabs, &w.q, kqh, ksh, &w.scores, &w.ctx, &w.pos, nh, lora, rope, c.k_mla, self.cap, 1.0 / (c.k_mla as f32).sqrt());
                        } else {
                            g.km_mla_attend(&w.qabs, &w.q, cache, cache_len, &w.scores, &w.ctx, &w.pos, nh, lora, rope, c.k_mla, self.cap, 1.0 / (c.k_mla as f32).sqrt());
                        }
                        let v0 = IqMat { rows: c.v_mla, ..wv_b.clone() };
                        qmv_multi(g, tab, &v0, &w.ctx, nh * lora, 0, &w.vout, nh * c.v_mla, 0, nh, c.v_mla * wv_b.row_bytes, lora, &w.ids32, 2 * nh);
                        qmv(g, tab, o, &w.vout, nh * c.v_mla, 0, &w.aout, ne, 0);
                    }
                }
                let h2 = g.qw_add(&h, &w.aout, ne);
                let (xn2, _) = g.qw_rms(&h2, &dl.ffn_norm, 1, ne, c.eps);
                match &dl.ffn {
                    DFfn::Dense { gate, up, down } => {
                        qmv(g, tab, gate, &xn2, ne, 0, &w.gate, c.ff_dense, 0);
                        qmv(g, tab, up, &xn2, ne, 0, &w.up, c.ff_dense, 0);
                        g.q4_silu_mul(&w.gate, &w.up, &w.hid, c.ff_dense);
                        qmv(g, tab, &down[0], &w.hid, c.ff_dense, 0, &w.d1, ne, 0);
                        qmv(g, tab, &down[1], &w.hid, c.ff_dense, c.ff_dense / 2, &w.d2, ne, 0);
                        let d = g.qw_add(&w.d1, &w.d2, ne);
                        h = g.qw_add(&h2, &d, ne);
                    }
                    DFfn::Moe { router, bias, sh_gate, sh_up, sh_down } => {
                        qmv(g, tab, router, &xn2, ne, 0, &w.logits_r, c.n_expert, 0);
                        g.km_route(&w.logits_r, bias, &w.routes, &w.weights, c.n_expert, kk, c.w_scale);
                        qmv(g, tab, sh_gate, &xn2, ne, 0, &w.sh_g, ff, 0);
                        qmv(g, tab, sh_up, &xn2, ne, 0, &w.sh_u, ff, 0);
                        g.q4_silu_mul(&w.sh_g, &w.sh_u, &w.sh_h, ff);
                        qmv(g, tab, sh_down, &w.sh_h, ff, 0, &w.sh_o, ne, 0);
                        let Ffn::Moe { gate_exps, up_exps, down_exps, .. } = &hl.ffn else { unreachable!() };
                        if let Some(r) = &sh.res[il] {
                            let mkm = |ty: GgmlType, rows: usize, cols: usize, off: usize| IqMat { w: r.h.clone(), w_words: r.words, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off };
                            let per_g = gate_exps.row_bytes() * gate_exps.rows / c.n_expert;
                            if gate_exps.ty == up_exps.ty && per_g % 4 == 0 && r.off[1] == per_g {
                                qmv_multi(g, tab, &mkm(gate_exps.ty, 2 * ff, ne, r.off[0]), &xn2, ne, 0, &w.eg, 2 * kk * ff, 0, kk, r.stride, 0, &w.routes, 2 * kk);
                                g.q4_silu_mul_gu(&w.eg, &w.eh, ff, kk);
                            } else {
                                qmv_multi(g, tab, &mkm(gate_exps.ty, ff, ne, r.off[0]), &xn2, ne, 0, &w.eg, kk * ff, 0, kk, r.stride, 0, &w.routes, 2 * kk);
                                qmv_multi(g, tab, &mkm(up_exps.ty, ff, ne, r.off[1]), &xn2, ne, 0, &w.eu, kk * ff, 0, kk, r.stride, 0, &w.routes, 2 * kk);
                                g.q4_silu_mul(&w.eg, &w.eu, &w.eh, kk * ff);
                            }
                            qmv_multi(g, tab, &mkm(down_exps.ty, ne, ff, r.off[2]), &w.eh, kk * ff, 0, &w.ey, kk * ne, 0, kk, r.stride, ff, &w.routes, 2 * kk);
                            h = g.qw_moe_combine(&h2, &w.ey, &w.weights, &w.sh_o, &w.sg30, 1, 0, ne, kk);
                            if self.pipe_depth > 0 {
                                if pend.len() >= self.pipe_depth {
                                    let p = pend.pop_front().unwrap();
                                    let tw = std::time::Instant::now();
                                    let _ = g.read_finish(p);
                                    self.wait_s.set(self.wait_s.get() + tw.elapsed().as_secs_f64());
                                }
                                pend.push_back(g.read_begin(vec![(w.sg30.clone(), 1)]));
                            }
                            continue;
                        }
                        while let Some(p) = pend.pop_front() {
                            let _ = g.read_finish(p);
                        }
                        let t0 = std::time::Instant::now();
                        let r = g.read_u32(&w.routes, 2 * kk).map_err(|e| anyhow::anyhow!(e))?;
                        self.readback_s.set(self.readback_s.get() + t0.elapsed().as_secs_f64());
                        let ids: Vec<usize> = (0..kk).map(|k| r[2 * k] as usize).collect();
                        if self.trace_path.is_some() {
                            self.trace.borrow_mut().push((il, ids.clone()));
                        }
                        let slot_of = sh.slots.ensure_set(g, il, &ids, &|e| expert_parts(hl, e, c.n_expert).unwrap());
                        let mk = |ty: GgmlType, rows: usize, cols: usize, off: usize, s: usize| -> IqMat {
                            IqMat { w: sh.slots.handles[s].clone(), w_words: sh.slots.slot_bytes / 4, kind: lb_q4_gpu::iq::kind_of(ty).unwrap(), rows, cols, row_bytes: ty.row_bytes(cols).unwrap(), w_off: off }
                        };
                        let per_g = gate_exps.row_bytes() * gate_exps.rows / c.n_expert;
                        let per_u = up_exps.row_bytes() * up_exps.rows / c.n_expert;
                        let (og, ou, od) = (0usize, per_g.div_ceil(4) * 4, per_g.div_ceil(4) * 4 + per_u.div_ceil(4) * 4);
                        for (k, &s) in slot_of.iter().enumerate() {
                            qmv(g, tab, &mk(gate_exps.ty, ff, ne, og, s), &xn2, ne, 0, &w.eg, kk * ff, k * ff);
                            qmv(g, tab, &mk(up_exps.ty, ff, ne, ou, s), &xn2, ne, 0, &w.eu, kk * ff, k * ff);
                        }
                        g.q4_silu_mul(&w.eg, &w.eu, &w.eh, kk * ff);
                        for (k, &s) in slot_of.iter().enumerate() {
                            qmv(g, tab, &mk(down_exps.ty, ne, ff, od, s), &w.eh, kk * ff, k * ff, &w.ey, kk * ne, k * ne);
                        }
                        h = g.qw_moe_combine(&h2, &w.ey, &w.weights, &w.sh_o, &w.sg30, 1, 0, ne, kk);
                    }
                }
            }
            while let Some(p) = pend.pop_front() {
                let _ = g.read_finish(p);
            }
            if self.stop_after.is_some_and(|n| sh.range.end > n || si + 1 == n_shards) {
                let _ = g.sync_recycle();
                return Ok(Vec::new());
            }
            if si + 1 == n_shards {
                if !want_logits {
                    let _ = g.sync_recycle();
                    return Ok(Vec::new());
                }
                let (hn, _) = g.qw_rms(&h, sh.out_norm.as_ref().unwrap(), 1, ne, c.eps);
                qmv(g, tab, sh.output.as_ref().unwrap(), &hn, ne, 0, &w.logits, c.vocab, 0);
                logits_out = g.read_all(vec![(w.logits.clone(), c.vocab)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
            } else {
                let tx = std::time::Instant::now();
                let hv = g.read_all(vec![(h.clone(), ne)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
                self.xfer_s.set(self.xfer_s.get() + tx.elapsed().as_secs_f64());
                carry = Some(hv);
            }
        }
        Ok(logits_out)
    }
}

pub fn open_gpu() -> Result<Gpu> {
    Gpu::open().map_err(|e| anyhow::anyhow!(e))
}

/// `cuda:N` (CUDA device N, nvidia-smi order) or `wgpu:SPEC` (e.g. `wgpu:discrete:0`); an empty spec is `Gpu::open()` (the env variables).
pub fn open_device(spec: &str) -> Result<Gpu> {
    let r = if let Some(n) = spec.strip_prefix("cuda:") {
        Gpu::open_cuda(n.parse()?)
    } else if let Some(w) = spec.strip_prefix("wgpu:") {
        Gpu::open_wgpu(w)
    } else {
        Gpu::open()
    };
    r.map_err(|e| anyhow::anyhow!(e))
}
