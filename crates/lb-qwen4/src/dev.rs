//! Device forward of qwen4exp (CubeCL kernels: wgpu/Vulkan, or CUDA with the `cuda` feature), one token at a time, mirroring the CPU
//! pass in `lib.rs` op for op. Dense weights live on the card at file density; the 256 experts of each layer live in the host mmap and
//! are copied on demand into a pool of fixed-size slots (an LRU cache sized by `budget_mb`); the router's choice is read back once per
//! layer to decide which slots to fill. The n-gram table and the token embedding stay on the host (16 + 1 rows dequantised per token).
//! Attention is dense (valid up to 2048 tokens, where QSA selects every cell): `cap` is at most 2048.

use crate::{Config, Hc, Layer, Mixer, Model, PleW};
use anyhow::{bail, Result};
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::iq::{qmv, qmv_multi, qmv_silu, tables, IqMat};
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

enum DMixer {
    Attn { q: IqMat, k: IqMat, v: IqMat, o: IqMat, qn: Handle, kn: Handle, kc: Handle, vc: Handle },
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
struct Slots {
    handles: Vec<Handle>,
    slot_bytes: usize,
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    used: Vec<u64>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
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
}

/// `LB_Q4_PROF=1`: synchronise after every phase and add up the wall time per phase (distorts the total, shows where it goes).
#[derive(Default)]
pub struct Prof {
    pub on: bool,
    /// hand the queued launches to the device thread at every phase end (`LB_Q4_FLUSH=1`), so the card works while the host encodes the next phase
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
    /// wall time between two waits on the card (the longest is what amdgpu's 10 s job timeout sees)
    job_last: std::cell::Cell<Option<std::time::Instant>>,
    pub job_max: std::cell::Cell<f64>,
    /// seconds spent inside the per-resident-layer wait (the rest of a token is host-side encoding plus GPU time already overlapped)
    pub wait_s: std::cell::Cell<f64>,
    /// wall seconds in resident layers / in slot-path layers (all tokens so far)
    pub layer_s: [std::cell::Cell<f64>; 2],
    /// the first `res.len()` layers have every expert on the card; the rest use the slot cache
    res: Vec<ResLayer>,
    m: &'m Model<'a>,
    gpu: Gpu,
    tab: Handle,
    layers: Vec<DLayer>,
    head: DHc,
    output: IqMat,
    ws: Ws,
    slots: Slots,
    simple_dn: bool,
    cap: usize,
    pub dense_bytes: usize,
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
        let handles = (0..n).map(|_| gpu.client.empty(slot_bytes)).collect();
        Slots { handles, slot_bytes, map: HashMap::new(), owner: vec![None; n], used: vec![0; n], tick: 0, hits: 0, misses: 0 }
    }
    /// The slot holding (layer, expert), filling it from the host bytes when absent. `protect` slots are not evicted.
    fn ensure(&mut self, gpu: &Gpu, key: (usize, usize), bytes: [&[u8]; 3], protect: &[usize]) -> usize {
        self.tick += 1;
        if let Some(&s) = self.map.get(&key) {
            self.used[s] = self.tick;
            self.hits += 1;
            return s;
        }
        self.misses += 1;
        let s = (0..self.handles.len()).filter(|i| !protect.contains(i)).min_by_key(|&i| (self.owner[i].is_some(), self.used[i])).expect("a free slot");
        if let Some(old) = self.owner[s] {
            self.map.remove(&old);
        }
        let total: usize = bytes.iter().map(|b| b.len()).sum();
        // each matrix starts on a 4-byte boundary
        let mut buf: Vec<u8> = Vec::with_capacity(self.slot_bytes);
        for b in bytes {
            buf.extend_from_slice(b);
            buf.resize(buf.len().div_ceil(4) * 4, 0);
        }
        let off = buf.len();
        buf.resize(self.slot_bytes, 0);
        let words: Vec<u32> = buf.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        debug_assert!(off <= self.slot_bytes && total <= off);
        gpu.write_u32(&self.handles[s], &words);
        self.owner[s] = Some(key);
        self.map.insert(key, s);
        self.used[s] = self.tick;
        s
    }
}

impl<'m, 'a> DevModel<'m, 'a> {
    /// Upload the dense weights and size the expert slot pool to `budget_mb` MB (at least 8 slots).
    pub fn new(m: &'m Model<'a>, gpu: Gpu, cap: usize, budget_mb: usize) -> Result<Self> {
        let c = &m.cfg;
        if cap > 2048 {
            bail!("the device path is dense attention: context is limited to 2048 tokens (QSA selection beyond that is CPU-only)");
        }
        let tab = tables(&gpu);
        // the n-gram table is read at 16 random rows per token from an 11.5 GB mmap: cold, every row is a page fault that goes to the
        // disk (measured 106 ms/token). Read it through once so the rows come from the page cache (`LB_Q4_NOWARM=1` skips).
        if let (Some(t), None) = (&m.ple_table, std::env::var_os("LB_Q4_NOWARM")) {
            use rayon::prelude::*;
            let t0 = std::time::Instant::now();
            let sum: u64 = t.bytes.par_chunks(1 << 24).map(|ch| ch.iter().step_by(4096).fold(0u64, |a, &b| a + b as u64)).sum();
            eprintln!("qwen4 device: n-gram table read through in {:.1}s ({})", t0.elapsed().as_secs_f64(), sum & 1);
        }
        let mut bytes = 0usize;
        let mut layers = Vec::new();
        let (nkv, hd, ch) = (c.n_head_kv, c.head_dim, c.conv_channels());
        for (il, l) in m.layers.iter().enumerate() {
            let mixer = match &l.mixer {
                Mixer::Attn(w) => {
                    if w.idx.is_some() && cap > c.idx_top_k {
                        bail!("layer {il}: QSA needs the indexer beyond {} tokens", c.idx_top_k);
                    }
                    bytes += (w.q_norm.len() + w.k_norm.len()) * 4 + 2 * cap * nkv * hd * 4;
                    DMixer::Attn { q: up(&gpu, &w.q, &mut bytes)?, k: up(&gpu, &w.k, &mut bytes)?, v: up(&gpu, &w.v, &mut bytes)?, o: up(&gpu, &w.o, &mut bytes)?, qn: f32h(&gpu, &w.q_norm), kn: f32h(&gpu, &w.k_norm), kc: zeros(&gpu, cap * nkv * hd), vc: zeros(&gpu, cap * nkv * hd) }
                }
                Mixer::Lin(w) => {
                    let qz = up(&gpu, &w.qkv_z, &mut bytes)?;
                    bytes += (w.conv.len() + w.a.len() + w.dt_bias.len() + w.norm.len()) * 4 + (2 * 3 * ch + c.n_v_heads * c.head_k * c.head_k) * 4;
                    DMixer::Lin { qkv: view(&qz, 0, ch), z: view(&qz, ch, c.d_inner), qz: qz.clone(), ba: up(&gpu, &w.beta_alpha, &mut bytes)?, conv: f32h(&gpu, &w.conv), a: f32h(&gpu, &w.a), dt: f32h(&gpu, &w.dt_bias), norm: f32h(&gpu, &w.norm), out: up(&gpu, &w.out, &mut bytes)?, st2: zeros(&gpu, 2 * 3 * ch), s: zeros(&gpu, c.n_v_heads * c.head_k * c.head_k) }
                }
            };
            let ple = match (&l.ple, &c.ple) {
                (Some(w), Some(p)) => Some(up_ple(&gpu, w, p.hist(), c.hc_dim(), &mut bytes)?),
                _ => None,
            };
            bytes += l.router.len() * 4;
            layers.push(DLayer {
                hc_attn: up_hc(&gpu, &l.hc_attn, &mut bytes)?,
                hc_ffn: up_hc(&gpu, &l.hc_ffn, &mut bytes)?,
                mixer,
                ple,
                rt: f32mat(&gpu, &[&l.router[..], &l.sh_gate_inp[..]].concat(), c.n_expert + 1, c.n_embd)?,
                shgu: {
                    let b = [l.sh_gate.bytes, l.sh_up.bytes].concat();
                    IqMat::upload(&gpu, l.sh_gate.ty, l.sh_gate.rows + l.sh_up.rows, l.sh_gate.cols, &b).map_err(|e| anyhow::anyhow!(e))?
                },
                router: f32mat(&gpu, &l.router, c.n_expert, c.n_embd)?,
                sh_gate: up(&gpu, &l.sh_gate, &mut bytes)?,
                sh_up: up(&gpu, &l.sh_up, &mut bytes)?,
                sh_down: up(&gpu, &l.sh_down, &mut bytes)?,
                sh_gate_inp: f32mat(&gpu, &l.sh_gate_inp, 1, c.n_embd)?,
            });
            let _ = il;
        }
        let head = up_hc(&gpu, &m.head, &mut bytes)?;
        let output = up(&gpu, &m.output, &mut bytes)?;
        let (ne, hcd) = (c.n_embd, c.hc_dim());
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
        };
        // the fused qwen35 delta-net kernel is written for 32-wide subgroups; other widths (Vega: 64) and LB_Q4_DN_SIMPLE=1 take the portable kernels
        let simple_dn = std::env::var("LB_Q4_DN_SIMPLE").is_ok_and(|v| v != "0") || !gpu.use_plane || gpu.plane_size.1 != 32;
        eprintln!("qwen4 device: delta-net kernel = {} (subgroup width {})", if simple_dn { "portable" } else { "fused" }, gpu.plane_size.1);
        // expert slot size: the largest gate + up + down of any layer
        let mut slot_bytes = 0usize;
        for l in &m.layers {
            let per = |q: &QuantMat<'_>| q.row_bytes() * q.rows / c.n_expert;
            slot_bytes = slot_bytes.max(per(&l.gate_exps).div_ceil(4) * 4 + per(&l.up_exps).div_ceil(4) * 4 + per(&l.down_exps).div_ceil(4) * 4);
        }
        // resident mode: every expert of every layer on the card (needs ~12 GB), no read-back, no copies
        let per_part = |q: &QuantMat<'_>| (q.row_bytes() * q.rows / c.n_expert).div_ceil(4) * 4;
        let strides: Vec<usize> = m.layers.iter().map(|l| per_part(&l.gate_exps) + per_part(&l.up_exps) + per_part(&l.down_exps)).collect();
        let total_experts: usize = strides.iter().map(|s| s * c.n_expert).sum();
        // how many leading layers go resident: the largest r whose experts, plus a slot pool of at least half the experts of the
        // remaining layers, fit the budget
        let budget = budget_mb * 1_000_000;
        let mut r_layers = 0usize;
        let mut pre = 0usize;
        let mut prefix = vec![0usize];
        for s in &strides {
            pre += s * c.n_expert;
            prefix.push(pre);
        }
        for r in (0..=c.n_layer).rev() {
            let rest = total_experts - prefix[r];
            if prefix[r] <= budget && (r == c.n_layer || (budget - prefix[r]) * 2 >= rest) {
                r_layers = r;
                break;
            }
        }
        // LB_Q4_RES=N forces the number of resident layers (the budget then only sizes the slot pool), LB_Q4_SLOTS=N the pool size
        if let Some(n) = std::env::var("LB_Q4_RES").ok().and_then(|v| v.parse::<usize>().ok()) {
            r_layers = n.min(c.n_layer);
        }
        let resident = r_layers > 0;
        let slot_budget = if r_layers == c.n_layer { 0 } else { budget.saturating_sub(prefix[r_layers]) };
        let mut res_layers = Vec::new();
        if resident {
            let t0 = std::time::Instant::now();
            for (l, &stride) in m.layers.iter().zip(&strides).take(r_layers) {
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
            eprintln!("qwen4 device: experts of the first {r_layers} of {} layers resident, {:.0} MB uploaded in {:.1}s", c.n_layer, prefix[r_layers] as f64 / 1e6, t0.elapsed().as_secs_f64());
        }
        let n_slots = if let Some(n) = std::env::var("LB_Q4_SLOTS").ok().and_then(|v| v.parse::<usize>().ok()) { n.max(c.n_used) } else if r_layers == c.n_layer { c.n_used } else { (slot_budget / slot_bytes).clamp(c.n_used, c.n_layer * c.n_expert) };
        let slots = Slots::new(&gpu, n_slots, slot_bytes);
        eprintln!("qwen4 device: dense weights + state {:.0} MB, {} expert slots of {:.2} MB = {:.0} MB (of {} experts)", bytes as f64 / 1e6, n_slots, slot_bytes as f64 / 1e6, (n_slots * slot_bytes) as f64 / 1e6, c.n_layer * c.n_expert);
        Ok(DevModel { job_last: Default::default(), job_max: Default::default(), wait_s: Default::default(), layer_s: Default::default(), sync_every: Some(std::env::var("LB_Q4_SYNC_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize)).filter(|&n| n > 0), res: res_layers, prof: Prof { on: std::env::var("LB_Q4_PROF").is_ok(), flush: std::env::var_os("LB_Q4_FLUSH").is_some(), gpu_on: std::env::var_os("LB_Q4_GPUPROF").is_some(), ..Default::default() }, m, gpu, tab, layers, head, output, ws, slots, simple_dn, cap, dense_bytes: bytes })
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
        let h = &self.head;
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

    pub fn expert_stats(&self) -> (u64, u64) {
        (self.slots.hits, self.slots.misses)
    }

    /// Zero the recurrent state and the PLE history (a new sequence); the K/V caches need no clearing.
    pub fn reset(&mut self) {
        let c = &self.m.cfg;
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

    fn hc_block(&self, h: &DHc, x: &Handle) {
        let c = &self.m.cfg;
        let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
        let (ne, hc, hcd) = (c.n_embd, c.hc, c.hc_dim());
        let lo_len = c.hc_lr + c.hc;
        g.q4_rms_rows(x, &h.norm, &w.xn, hc, ne, hcd, ne, c.eps);
        // one launch for down (+ the injection logits when the block has them), silu folded into the up launch
        match &h.dn_inj {
            Some(m) => qmv(g, tab, m, &w.xn, hcd, 0, &w.lo, lo_len, 0),
            None => qmv(g, tab, &h.down, &w.xn, hcd, 0, &w.lo, lo_len, 0),
        }
        qmv_silu(g, tab, &h.up, &w.lo, lo_len, 0, &w.gate, hcd, 0, 1.0 / hc as f32);
        g.q4_hc_mix(&w.xn, &w.gate, &w.cur, ne, hc);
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
        self.job_mark(false);
        let mut emb = vec![0f32; ne];
        m.tok_embd.dequant_row(tok as usize, &mut emb);
        self.gpu.write_f32(&self.ws.emb, &emb);
        self.gpu.qw_write_u32(&self.ws.pos, &[pos as u32]);
        if let (Some(p), Some(t)) = (&c.ple, &m.ple_table) {
            let t0 = std::time::Instant::now();
            let e = crate::ple::gather(p, t, tokens);
            self.prof.add("host_ple_gather", t0.elapsed().as_secs_f64());
            self.gpu.write_f32(&self.ws.ple_emb, &e);
        }
        self.gpu.q4_hc_init(&self.ws.emb, &self.ws.res, ne, hc);
        let ts = c.rope_base.powf(-2.0 / c.n_rot as f32);
        self.prof.mark(&self.gpu, "embed+upload");
        let mut tl = std::time::Instant::now();
        // LB_Q4_PIPE=N (default 2, 0 = wait for every resident layer): enqueue a 1-float read after each resident layer and wait for the one N layers back
        let pipe_depth: usize = std::env::var("LB_Q4_PIPE").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let pipe = pipe_depth > 0;
        let gref: &Gpu = &self.gpu;
        let mut pend: std::collections::VecDeque<lb_q4_gpu::PendingRead<'_>> = std::collections::VecDeque::new();
        for il in 0..c.n_layer {
            if il > 0 {
                let d = tl.elapsed().as_secs_f64();
                let k = if il - 1 < self.res.len() { 0 } else { 1 };
                self.layer_s[k].set(self.layer_s[k].get() + d);
                tl = std::time::Instant::now();
            }
            let (dl, hl) = (&self.layers[il], &m.layers[il]);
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
                DMixer::Attn { q, k, v, o, qn, kn, kc, vc } => {
                    let (nh, nkv, hd) = (c.n_head, c.n_head_kv, c.head_dim);
                    qmv(g, tab, q, &w.cur, ne, 0, &w.qf, nh * hd * 2, 0);
                    qmv(g, tab, k, &w.cur, ne, 0, &w.kraw, nkv * hd, 0);
                    qmv(g, tab, v, &w.cur, ne, 0, &w.vraw, nkv * hd, 0);
                    let a = g.qw_attention(&w.qf, &w.kraw, &w.vraw, qn, kn, kc, vc, &w.pos, (nh, nkv, hd, c.n_rot / 2, self.cap), c.eps, ts);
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
            self.prof.mark(g, "hc_ffn");
            // router, shared expert (queued before the read-back so the card works while the host decides)
            qmv(g, tab, &dl.rt, &w.cur, ne, 0, &w.logits_r, c.n_expert + 1, 0);
            let (routes, weights) = g.qw_route(&w.logits_r, c.n_expert, c.n_used);
            g.q4_copy(&weights, &w.w8, c.n_used, c.n_used, 0);
            qmv(g, tab, &dl.shgu, &w.cur, ne, 0, &w.sh_g, 2 * c.ff_shexp, 0);
            g.q4_silu_mul(&w.sh_g, &w.sh_u, &w.sh_h, c.ff_shexp);
            qmv(g, tab, &dl.sh_down, &w.sh_h, c.ff_shexp, 0, &w.sh_o, ne, 0);
            if il < self.res.len() {
                let rl = &self.res;
                // no read-back: the router's ids stay on the card and index the layer's expert buffer
                let r = &rl[il];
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
                } else if let Some(n) = self.sync_every {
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
            self.prof.mark(g, "route+shared");
            let r = g.read_u32(&routes, 2 * c.n_used).map_err(|e| anyhow::anyhow!(e))?;
            self.job_mark(true);
            let ids: Vec<usize> = (0..c.n_used).map(|k| r[2 * k] as usize).collect();
            let ff = c.ff_exp;
            fn eb<'q>(q: &QuantMat<'q>, e: usize, n_expert: usize) -> (&'q [u8], usize) {
                let per = q.row_bytes() * q.rows / n_expert;
                (&q.bytes[e * per..(e + 1) * per], per)
            }
            self.prof.mark(g, "readback");
            let mut prot: Vec<usize> = Vec::new();
            let mut slot_of = Vec::new();
            for &e in &ids {
                let (gb, _) = eb(&hl.gate_exps, e, c.n_expert);
                let (ub, _) = eb(&hl.up_exps, e, c.n_expert);
                let (db, _) = eb(&hl.down_exps, e, c.n_expert);
                let s = self.slots.ensure(&self.gpu, (il, e), [gb, ub, db], &prot);
                prot.push(s);
                slot_of.push(s);
            }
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
        while let Some(p) = pend.pop_front() {
            let _ = gref.read_finish(p);
        }
        if !want_logits {
            let _ = self.gpu.sync_recycle();
            self.job_mark(true);
            return Ok(Vec::new());
        }
        let (g, w, tab) = (&self.gpu, &self.ws, &self.tab);
        self.hc_block(&self.head, &w.res);
        qmv(g, tab, &self.output, &w.cur, ne, 0, &w.logits, c.vocab, 0);
        self.prof.mark(g, "head");
        let l = g.read_all(vec![(w.logits.clone(), c.vocab)]).map_err(|e| anyhow::anyhow!(e))?.remove(0);
        self.job_mark(true);
        Ok(l)
    }
}

fn up_ple(gpu: &Gpu, w: &PleW<'_>, hist_cols: usize, hcd: usize, bytes: &mut usize) -> Result<DPle> {
    *bytes += (w.norm_key.len() * 3 + w.conv.len() + hist_cols * hcd) * 4;
    Ok(DPle { key: up(gpu, &w.key, bytes)?, value: up(gpu, &w.value, bytes)?, nk: f32h(gpu, &w.norm_key), nq: f32h(gpu, &w.norm_query), nc: f32h(gpu, &w.norm_conv), cw: f32h(gpu, &w.conv), hist: zeros(gpu, hist_cols * hcd) })
}

#[allow(dead_code)]
fn _unused(_: &Config, _: &Layer<'_>) {}

/// Open the card named by `LB_CUDA_DEVICE` (CUDA build) or `LB_WGPU_DEVICE` (wgpu / Vulkan), as every engine here does.
pub fn open_gpu() -> Result<Gpu> {
    Gpu::open().map_err(|e| anyhow::anyhow!(e))
}
