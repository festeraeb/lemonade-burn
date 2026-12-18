//! Device forward pass for DeepSeek V4.1 Flash (`deepseek41`) on CubeCL (`lb-q4-gpu`).
//!
//! Designed for heterogeneous multi-GPU rigs like `cesarops1` (1x MI25 16 GB ReBAR HBM2 + RX 6700 XT 12 GB + WX 5100 8 GB):
//! - `dense` card (e.g. RX 6700 XT, no ReBAR): holds all static dense weights (hyper-connections, CSA2/MQA attention, KV
//!   compressors, routers, shared experts, Engram projections, KV cache).
//! - `expert` card (e.g. MI25 16 GB ReBAR HBM2; or same as `dense`): holds an LRU cache of hot routed experts.
//! - `head` card (e.g. WX 5100 8 GB, no ReBAR; or same as `dense`): holds the static LM output head (`[129280, 5120]`).
//! - `tandem`-style cold-miss fallback: cold routed experts not in the VRAM LRU cache run in parallel on host CPUs (`rayon`)
//!   instead of stalling the GPU on PCIe DMA, and are promoted into the ReBAR expert cache once their hit count reaches
//!   `promote_threshold`.
//! - Engram (`per_layer_token_embd`, 110.6 GB `IQ4_NL`): stays host-mmapped; only 24 x 256 floats (24 KB) per Engram layer
//!   are gathered on CPU and uploaded to `dense`.

use crate::math::{rms_norm, swiglu_clamp, Rope};
use crate::{Model, MAX_CTX};
use anyhow::{anyhow, bail, Result};
use lb_gguf::{matvec_f32, QuantMat};
use lb_q4_gpu::deepseek4_ops;
use lb_q4_gpu::iq::{self, qmv, qmv_gate_up_swiglu_clamp, IqMat};
use lb_q4_gpu::{Gpu, Handle};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// Configuration for the multi-card DeepSeek V4.1 device runner.
#[derive(Clone, Debug)]
pub struct DevConfig {
    /// Device spec (`LB_WGPU_DEVICE` syntax: `bus:0000:0c:00.0`, `default`, etc.) for dense attention/HC/shared/KV.
    pub dense_card: String,
    /// Optional separate ReBAR card (e.g. MI25 `bus:0000:23:00.0`) for the hot routed-expert LRU cache.
    pub expert_card: Option<String>,
    /// Optional separate card (e.g. WX 5100 `bus:0000:04:00.0`) for the static LM head.
    pub head_card: Option<String>,
    /// VRAM budget in MiB for cached routed experts on `expert_card`.
    pub expert_budget_mb: usize,
    /// Number of hits before a cold expert is DMA-promoted into the VRAM LRU cache (`1` = promote on first miss,
    /// `2` = tandem-style filter against one-off misses).
    pub promote_threshold: u32,
    /// Maximum context length (capped at `MAX_CTX` = 128 until lightning indexer is wired on device).
    pub max_ctx: usize,
}

impl Default for DevConfig {
    fn default() -> Self {
        Self {
            dense_card: std::env::var("LB_DS4_DENSE_CARD").unwrap_or_else(|_| "default".into()),
            expert_card: std::env::var("LB_DS4_EXPERT_CARD").ok().filter(|s| !s.is_empty()),
            head_card: std::env::var("LB_DS4_HEAD_CARD").ok().filter(|s| !s.is_empty()),
            expert_budget_mb: std::env::var("LB_DS4_EXPERT_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(13_500),
            promote_threshold: std::env::var("LB_DS4_PROMOTE_HITS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2),
            max_ctx: MAX_CTX,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub cpu_misses: u64,
    pub promotions: u64,
    pub lookahead_pins: u64,
    pub lookahead_hits: u64,
}

struct DevComp {
    kv: IqMat,
    gate: Option<IqMat>,
    norm: Handle,
}

struct DevEngram {
    kv: IqMat,
    gate: Handle,
}

struct DevLayer {
    hc_attn_fn: Vec<IqMat>,
    hc_attn_scale: Handle,
    hc_attn_base: Handle,
    hc_ffn_fn: Vec<IqMat>,
    hc_ffn_scale: Handle,
    hc_ffn_base: Handle,
    attn_norm: Handle,
    q_a: IqMat,
    q_a_norm: Handle,
    q_b: IqMat,
    kv: IqMat,
    kv_norm: Handle,
    sinks: Handle,
    wo_a_groups: Vec<IqMat>,
    wo_b: IqMat,
    comp: Option<DevComp>,
    engram: Option<DevEngram>,
    ffn_norm: Handle,
    router: IqMat,
    bias: Handle,
    gate_sh: IqMat,
    up_sh: IqMat,
    down_sh: IqMat,
    raw_kv: Handle,
    comp_kv: Option<Handle>,
    comp_pending_v: Option<Handle>,
    comp_pending_s: Option<Handle>,
}

struct CachedExpert {
    gate: IqMat,
    up: IqMat,
    down: IqMat,
}

struct ExpertCache {
    gpu: Arc<Gpu>,
    tab: Handle,
    max_slots: usize,
    promote_threshold: u32,
    slots: Vec<Option<((usize, usize), CachedExpert)>>,
    map: HashMap<(usize, usize), usize>,
    lru: Vec<u64>,
    pinned_until: Vec<u64>,
    tick: u64,
    hit_counts: HashMap<(usize, usize), u32>,
    /// Online L -> L+1 conditional co-firing counts: `(layer_l, expert_l) -> { expert_{l+1} -> count }`
    cofire: HashMap<(usize, usize), HashMap<usize, u32>>,
    // Persistent scratch buffers on `expert` card
    mid_buf: Handle,
    hits_buf: Handle,
    zero_buf: Handle,
    out_buf: Handle,
    id0: Handle,
    max_k: usize,
    pub stats: CacheStats,
}

impl ExpertCache {
    fn new(gpu: Arc<Gpu>, tab: Handle, max_slots: usize, promote_threshold: u32, d: usize, ff: usize, max_k: usize) -> Self {
        let mk = max_k.max(1);
        let mid_buf = gpu.upload_f32(&vec![0f32; ff]);
        let hits_buf = gpu.upload_f32(&vec![0f32; mk * d]);
        let zero_buf = gpu.upload_f32(&vec![0f32; d]);
        let out_buf = gpu.upload_f32(&vec![0f32; d]);
        let id0 = gpu.upload_u32(vec![0u32, 0u32]);
        Self {
            gpu,
            tab,
            max_slots,
            promote_threshold: promote_threshold.max(1),
            slots: (0..max_slots).map(|_| None).collect(),
            map: HashMap::new(),
            lru: vec![0u64; max_slots],
            pinned_until: vec![0u64; max_slots],
            tick: 0,
            hit_counts: HashMap::new(),
            cofire: HashMap::new(),
            mid_buf,
            hits_buf,
            zero_buf,
            out_buf,
            id0,
            max_k: mk,
            stats: CacheStats::default(),
        }
    }

    fn get_slot(&mut self, key: (usize, usize)) -> Option<usize> {
        if let Some(&slot) = self.map.get(&key) {
            self.tick += 1;
            if self.pinned_until[slot] >= self.tick {
                self.stats.lookahead_hits += 1;
            }
            self.lru[slot] = self.tick;
            Some(slot).inspect(|_| self.stats.hits += 1)
        } else {
            None
        }
    }

    /// Update online co-firing transitions from `prev_layer` picks -> `cur_layer` picks.
    fn observe_transition(&mut self, prev_layer: usize, prev_eids: &[usize], cur_eids: &[usize]) {
        for &pe in prev_eids {
            let entry = self.cofire.entry((prev_layer, pe)).or_default();
            for &ce in cur_eids {
                *entry.entry(ce).or_insert(0) += 1;
            }
        }
    }

    /// Pin cached slots predicted to fire in `next_layer` so LRU eviction during `cur_layer` skips them.
    fn pin_lookahead(&mut self, cur_layer: usize, cur_eids: &[usize], next_layer: usize, top_n: usize) {
        if self.max_slots == 0 || top_n == 0 {
            return;
        }
        let mut scores: HashMap<usize, u32> = HashMap::new();
        for &ce in cur_eids {
            if let Some(m) = self.cofire.get(&(cur_layer, ce)) {
                for (&ne, &cnt) in m {
                    *scores.entry(ne).or_insert(0) += cnt;
                }
            }
        }
        if scores.is_empty() {
            return;
        }
        let mut ranked: Vec<(usize, u32)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1));
        let horizon = self.tick + (self.max_k as u64) * 2 + 4;
        for (ne, _) in ranked.into_iter().take(top_n) {
            if let Some(&slot) = self.map.get(&(next_layer, ne)) {
                self.pinned_until[slot] = self.pinned_until[slot].max(horizon);
                self.stats.lookahead_pins += 1;
            }
        }
    }

    fn record_miss_and_maybe_promote(&mut self, key: (usize, usize), m: &Model<'_>) -> Result<()> {
        self.stats.cpu_misses += 1;
        if self.max_slots == 0 {
            return Ok(());
        }
        let cnt = self.hit_counts.entry(key).or_insert(0);
        *cnt += 1;
        if *cnt < self.promote_threshold {
            return Ok(());
        }
        // Evict coldest unpinned LRU slot (fall back to global coldest if all slots are pinned)
        self.tick += 1;
        let now = self.tick;
        let victim = self
            .lru
            .iter()
            .enumerate()
            .filter(|&(i, _)| self.pinned_until[i] < now)
            .min_by_key(|&(_, &t)| t)
            .or_else(|| self.lru.iter().enumerate().min_by_key(|&(_, &t)| t))
            .map(|(i, _)| i)
            .unwrap();
        if let Some((old_key, _)) = self.slots[victim].take() {
            self.map.remove(&old_key);
        }
        let (il, eid) = key;
        let l = &m.layers[il];
        let (d, ff) = (m.cfg.n_embd, m.cfg.ff_exp);
        let slice_exp = |mat: QuantMat<'_>, rows_per_e: usize| -> Result<IqMat> {
            let rb = mat.row_bytes();
            let start = eid * rows_per_e * rb;
            let end = start + rows_per_e * rb;
            IqMat::upload(&self.gpu, mat.ty, rows_per_e, mat.cols, &mat.bytes[start..end]).map_err(|e| anyhow!(e))
        };
        let exp = CachedExpert {
            gate: slice_exp(l.gate_exps, ff)?,
            up: slice_exp(l.up_exps, ff)?,
            down: slice_exp(l.down_exps, d)?,
        };
        self.slots[victim] = Some((key, exp));
        self.map.insert(key, victim);
        self.lru[victim] = self.tick;
        self.pinned_until[victim] = 0;
        self.stats.promotions += 1;
        Ok(())
    }

    /// Execute all cached GPU hits for one layer in a single batched GPU pass:
    /// 1 upload of `x_host`, `hits.len()` fused gate+up+down kernels into `hits_buf`,
    /// 1 on-device `moe_combine_add` weighted reduction, and 1 single 20 KB readback.
    fn run_hits_batched(&self, hits: &[(usize, f32)], x_host: &[f32], limit: f32, d: usize) -> Result<Vec<f32>> {
        if hits.is_empty() {
            return Ok(vec![0f32; d]);
        }
        let nh = hits.len();
        debug_assert!(nh <= self.max_k);
        let xh = self.gpu.upload_f32(x_host);
        let mut ids_w = Vec::with_capacity(2 * nh);
        for (j, &(slot, w)) in hits.iter().enumerate() {
            let (_, exp) = self.slots[slot].as_ref().unwrap();
            let ff = exp.gate.rows;
            qmv_gate_up_swiglu_clamp(
                &self.gpu,
                &self.tab,
                &exp.gate,
                &exp.up,
                &xh,
                d,
                0,
                &self.mid_buf,
                ff,
                0,
                1,
                0,
                0,
                &self.id0,
                2,
                limit,
            );
            qmv(&self.gpu, &self.tab, &exp.down, &self.mid_buf, ff, 0, &self.hits_buf, self.max_k * d, j * d);
            ids_w.push(f32::from_bits(j as u32));
            ids_w.push(w);
        }
        let h_iw = self.gpu.upload_f32(&ids_w);
        deepseek4_ops::moe_combine_add(&self.gpu, &self.zero_buf, &self.hits_buf, &h_iw, &self.out_buf, d, nh);
        Ok(self.gpu.read_all(vec![(self.out_buf.clone(), d)]).map_err(|e| anyhow!(e))?.remove(0))
    }
}

/// Multi-card DeepSeek V4.1 Flash device runner.
pub struct DevModel<'m, 'a> {
    pub model: &'m Model<'a>,
    pub cfg: DevConfig,
    dense: Arc<Gpu>,
    dense_tab: Handle,
    head_gpu: Arc<Gpu>,
    head_tab: Handle,
    layers: Vec<DevLayer>,
    out_norm: Handle,
    output: IqMat,
    experts: ExpertCache,
    ropes: Vec<Rope>,
    // Sequence state
    pub pos: usize,
    pub tokens: Vec<u32>,
    // Persistent scratch buffers on `dense` card
    x_streams: Handle,
    x_next: Handle,
    x_flat: Handle,
    ones_hc: Handle,
    hc_mix_parts: Handle,
    hc_zeros_24: Handle,
    hc_ones_iw: Handle,
    hc_mix_raw: Handle,
    hc_mix_attn: Handle,
    hc_mix_ffn: Handle,
    hc_pre_prev: Handle,
    cur: Handle,
    xn: Handle,
    qa: Handle,
    qr: Handle,
    q: Handle,
    kv_a: Handle,
    kv_n: Handle,
    attn_o: Handle,
    oa: Handle,
    attn_out: Handle,
    router_logits: Handle,
    router_ids_w: Handle,
    sh_mid: Handle,
    sh_out: Handle,
    ffn_out: Handle,
    id0: Handle,
}

fn upload_qmat(gpu: &Gpu, m: QuantMat<'_>) -> Result<IqMat> {
    IqMat::upload(gpu, m.ty, m.rows, m.cols, m.bytes).map_err(|e| anyhow!(e))
}

/// Split a wide matrix `[rows, n_chunks * chunk_cols]` (e.g. hyper-connection `[24, 20480]`) along columns
/// into `n_chunks` matrices of `[rows, chunk_cols]` so each chunk fits inside `qmv`'s 8192-col shared memory.
fn upload_qmat_cols_split(gpu: &Gpu, m: QuantMat<'_>, n_chunks: usize) -> Result<Vec<IqMat>> {
    assert_eq!(m.cols % n_chunks, 0, "cols {} not divisible by {n_chunks}", m.cols);
    let c_cols = m.cols / n_chunks;
    let full_rb = m.row_bytes();
    let chunk_rb = m.ty.row_bytes(c_cols).ok_or_else(|| anyhow!("chunk row_bytes"))?;
    assert_eq!(full_rb, chunk_rb * n_chunks, "quant block boundary mismatch for col split");
    let mut out = Vec::with_capacity(n_chunks);
    for s in 0..n_chunks {
        let mut buf = Vec::with_capacity(m.rows * chunk_rb);
        for r in 0..m.rows {
            let off = r * full_rb + s * chunk_rb;
            buf.extend_from_slice(&m.bytes[off..off + chunk_rb]);
        }
        out.push(IqMat::upload(gpu, m.ty, m.rows, c_cols, &buf).map_err(|e| anyhow!(e))?);
    }
    Ok(out)
}

fn open_card(spec: &str) -> Result<Arc<Gpu>> {
    let gpu = if spec == "default" {
        Gpu::open().map_err(|e| anyhow!("open default gpu: {e}"))?
    } else {
        Gpu::open_wgpu(spec).map_err(|e| anyhow!("open {spec}: {e}"))?
    };
    Ok(Arc::new(gpu))
}

impl<'m, 'a> DevModel<'m, 'a> {
    pub fn new(model: &'m Model<'a>, cfg: DevConfig) -> Result<Self> {
        let c = &model.cfg;
        if cfg.max_ctx > MAX_CTX {
            bail!("max_ctx {} exceeds short-context limit {MAX_CTX} (indexer not yet wired)", cfg.max_ctx);
        }
        let dense = open_card(&cfg.dense_card)?;
        let dense_tab = iq::tables(&dense);

        let (expert_gpu, expert_tab) = match &cfg.expert_card {
            Some(spec) if spec != &cfg.dense_card => {
                let g = open_card(spec)?;
                let t = iq::tables(&g);
                (g, t)
            }
            _ => (Arc::clone(&dense), dense_tab.clone()),
        };

        let (head_gpu, head_tab) = match &cfg.head_card {
            Some(spec) if spec != &cfg.dense_card => {
                let g = open_card(spec)?;
                let t = iq::tables(&g);
                (g, t)
            }
            _ => (Arc::clone(&dense), dense_tab.clone()),
        };

        let (d, nh, hd, hc, ff) = (c.n_embd, c.n_head, c.head_dim, c.hc, c.ff_exp);
        let hpg = nh / c.o_groups;
        let mut layers = Vec::with_capacity(c.n_layer);
        let mut ropes = Vec::with_capacity(c.n_layer);

        for il in 0..c.n_layer {
            let l = &model.layers[il];
            ropes.push(c.rope(il, hd - c.n_rot));
            let mut wo_a_groups = Vec::with_capacity(c.o_groups);
            let wo_a_rb = l.wo_a.row_bytes();
            for g in 0..c.o_groups {
                let r0 = g * c.o_lora;
                let bytes = &l.wo_a.bytes[r0 * wo_a_rb..(r0 + c.o_lora) * wo_a_rb];
                wo_a_groups.push(
                    IqMat::upload(&dense, l.wo_a.ty, c.o_lora, hpg * hd, bytes).map_err(|e| anyhow!(e))?,
                );
            }
            let comp = match &l.comp {
                Some(cp) => Some(DevComp {
                    kv: upload_qmat(&dense, cp.kv)?,
                    gate: cp.gate.map(|gm| upload_qmat(&dense, gm)).transpose()?,
                    norm: dense.upload_f32(&cp.norm),
                }),
                None => None,
            };
            let engram = match &l.engram {
                Some(eg) => Some(DevEngram {
                    kv: upload_qmat(&dense, eg.kv)?,
                    gate: dense.upload_f32(&eg.gate),
                }),
                None => None,
            };
            let is_kv_src = c.kv_src[il] == Some(il);
            layers.push(DevLayer {
                hc_attn_fn: upload_qmat_cols_split(&dense, l.hc_attn.0, hc)?,
                hc_attn_scale: dense.upload_f32(&l.hc_attn.1),
                hc_attn_base: dense.upload_f32(&l.hc_attn.2),
                hc_ffn_fn: upload_qmat_cols_split(&dense, l.hc_ffn.0, hc)?,
                hc_ffn_scale: dense.upload_f32(&l.hc_ffn.1),
                hc_ffn_base: dense.upload_f32(&l.hc_ffn.2),
                attn_norm: dense.upload_f32(&l.attn_norm),
                q_a: upload_qmat(&dense, l.q_a)?,
                q_a_norm: dense.upload_f32(&l.q_a_norm),
                q_b: upload_qmat(&dense, l.q_b)?,
                kv: upload_qmat(&dense, l.kv)?,
                kv_norm: dense.upload_f32(&l.kv_norm),
                sinks: dense.upload_f32(&l.sinks),
                wo_a_groups,
                wo_b: upload_qmat(&dense, l.wo_b)?,
                comp,
                engram,
                ffn_norm: dense.upload_f32(&l.ffn_norm),
                router: upload_qmat(&dense, l.router)?,
                bias: dense.upload_f32(&l.bias),
                gate_sh: upload_qmat(&dense, l.gate_sh)?,
                up_sh: upload_qmat(&dense, l.up_sh)?,
                down_sh: upload_qmat(&dense, l.down_sh)?,
                raw_kv: dense.upload_f32(&vec![0f32; cfg.max_ctx * hd]),
                comp_kv: is_kv_src.then(|| dense.upload_f32(&vec![0f32; cfg.max_ctx * hd])),
                comp_pending_v: is_kv_src.then(|| dense.upload_f32(&vec![0f32; hd])),
                comp_pending_s: is_kv_src.then(|| dense.upload_f32(&vec![0f32; hd])),
            });
        }

        // Compute expert slot count from layer 0 expert byte size (~7.4-8.5 MB per expert in UD-IQ1_M)
        let l0 = &model.layers[0];
        let one_exp_bytes = l0.gate_exps.row_bytes() * ff + l0.up_exps.row_bytes() * ff + l0.down_exps.row_bytes() * d;
        let max_slots = (cfg.expert_budget_mb * 1024 * 1024) / one_exp_bytes.max(1);
        let experts = ExpertCache::new(expert_gpu, expert_tab, max_slots, cfg.promote_threshold, d, ff, c.n_used);

        let out_norm = head_gpu.upload_f32(&model.out_norm);
        let output = upload_qmat(&head_gpu, model.output)?;

        let x_streams = dense.upload_f32(&vec![0f32; hc * d]);
        let x_next = dense.upload_f32(&vec![0f32; hc * d]);
        let x_flat = dense.upload_f32(&vec![0f32; hc * d]);
        let ones_hc = dense.upload_f32(&vec![1.0f32; hc * d]);
        let hc_mix_parts = dense.upload_f32(&vec![0f32; hc * 24]);
        let hc_zeros_24 = dense.upload_f32(&vec![0f32; 24]);
        let hc_ones_iw_v: Vec<f32> = (0..hc).flat_map(|s| [f32::from_bits(s as u32), 1.0f32]).collect();
        let hc_ones_iw = dense.upload_f32(&hc_ones_iw_v);
        let hc_mix_raw = dense.upload_f32(&vec![0f32; 24]);
        let hc_mix_attn = dense.upload_f32(&vec![0f32; 24]);
        let hc_mix_ffn = dense.upload_f32(&vec![0f32; 24]);
        let hc_pre_prev = dense.upload_f32(&vec![0f32; 4]);
        let cur = dense.upload_f32(&vec![0f32; d]);
        let xn = dense.upload_f32(&vec![0f32; d]);
        let qa = dense.upload_f32(&vec![0f32; c.q_lora]);
        let qr = dense.upload_f32(&vec![0f32; c.q_lora]);
        let q = dense.upload_f32(&vec![0f32; nh * hd]);
        let kv_a = dense.upload_f32(&vec![0f32; hd]);
        let kv_n = dense.upload_f32(&vec![0f32; hd]);
        let attn_o = dense.upload_f32(&vec![0f32; nh * hd]);
        let oa = dense.upload_f32(&vec![0f32; c.o_groups * c.o_lora]);
        let attn_out = dense.upload_f32(&vec![0f32; d]);
        let router_logits = dense.upload_f32(&vec![0f32; c.n_expert]);
        let router_ids_w = dense.upload_u32(vec![0u32; 2 * c.n_used]);
        let sh_mid = dense.upload_f32(&vec![0f32; ff]);
        let sh_out = dense.upload_f32(&vec![0f32; d]);
        let ffn_out = dense.upload_f32(&vec![0f32; d]);
        let id0 = dense.upload_u32(vec![0u32, 0u32]);

        Ok(Self {
            model,
            cfg,
            dense,
            dense_tab,
            head_gpu,
            head_tab,
            layers,
            out_norm,
            output,
            experts,
            ropes,
            pos: 0,
            tokens: Vec::new(),
            x_streams,
            x_next,
            x_flat,
            ones_hc,
            hc_mix_parts,
            hc_zeros_24,
            hc_ones_iw,
            hc_mix_raw,
            hc_mix_attn,
            hc_mix_ffn,
            hc_pre_prev,
            cur,
            xn,
            qa,
            qr,
            q,
            kv_a,
            kv_n,
            attn_o,
            oa,
            attn_out,
            router_logits,
            router_ids_w,
            sh_mid,
            sh_out,
            ffn_out,
            id0,
        })
    }

    pub fn stats(&self) -> CacheStats {
        self.experts.stats
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.tokens.clear();
    }

    /// Run one token through all 40 layers and return logits `[vocab]` on host.
    pub fn forward_token(&mut self, token: u32) -> Result<Vec<f32>> {
        let c = &self.model.cfg;
        if self.pos >= self.cfg.max_ctx {
            bail!("position {} reached max_ctx {}", self.pos, self.cfg.max_ctx);
        }
        if token as usize >= c.vocab {
            bail!("token {token} outside vocab {}", c.vocab);
        }
        let p = self.pos;
        self.tokens.push(token);
        let (d, nh, hd, hc, ff, k) = (c.n_embd, c.n_head, c.head_dim, c.hc, c.ff_exp, c.n_used);

        // 1. Embed on host -> replicate across 4 streams on `dense` card
        let emb = self.model.embed(&[token]);
        let mut init_x = Vec::with_capacity(hc * d);
        for _ in 0..hc {
            init_x.extend_from_slice(&emb);
        }
        self.x_streams = self.dense.upload_f32(&init_x);

        let mut pre_prev_host: Option<[f32; 4]> = None;
        let mut prev_eids: Vec<usize> = Vec::new();

        for il in 0..c.n_layer {
            // 1a. Engram (layers 1 and 14): host mmap gather of 24 rows -> 24 KB upload
            if let Some(e) = c.engram[il] {
                let ple = self.model.ple.as_ref().unwrap();
                let n_cols = (c.ngram - 1) * c.ngram_heads;
                let mult = &c.ple_mult[e * c.ngram..(e + 1) * c.ngram];
                let primes = &c.ple_primes[e * n_cols..(e + 1) * n_cols];
                let offs = &c.ple_offs[e * n_cols..(e + 1) * n_cols];
                let toks = crate::math::engram_toks(
                    token as i64,
                    p as i64,
                    c.ngram,
                    &c.token_map,
                    c.engram_pad,
                    |s| self.tokens[p - s] as i64,
                );
                let ids = crate::math::engram_rows(&toks, mult, primes, offs, c.ngram_heads);
                let mut rows = vec![0f32; n_cols * c.ple_dim];
                for (j, &id) in ids.iter().enumerate() {
                    ple.dequant_row(id as u32 as usize, &mut rows[j * c.ple_dim..(j + 1) * c.ple_dim]);
                }
                let h_rows = self.dense.upload_f32(&rows);
                let eg = self.layers[il].engram.as_ref().unwrap();
                let h_kv = self.dense.upload_f32(&vec![0f32; (hc + 1) * d]);
                qmv(&self.dense, &self.dense_tab, &eg.kv, &h_rows, rows.len(), 0, &h_kv, (hc + 1) * d, 0);
                deepseek4_ops::engram_apply(&self.dense, &self.x_streams, &h_kv, &eg.gate, d, c.eps);
            }

            // 1b. Attention hyper-connection mixes + lagged pre collapse
            self.dense.q4_rms_rows(&self.x_streams, &self.ones_hc, &self.x_flat, 1, hc * d, hc * d, 0, c.eps);
            for s in 0..hc {
                qmv(&self.dense, &self.dense_tab, &self.layers[il].hc_attn_fn[s], &self.x_flat, hc * d, s * d, &self.hc_mix_parts, hc * 24, s * 24);
            }
            deepseek4_ops::moe_combine_add(&self.dense, &self.hc_zeros_24, &self.hc_mix_parts, &self.hc_ones_iw, &self.hc_mix_raw, 24, hc);
            deepseek4_ops::hc_mix_params(
                &self.dense,
                &self.hc_mix_raw,
                &self.layers[il].hc_attn_scale,
                &self.layers[il].hc_attn_base,
                &self.hc_mix_attn,
                c.hc_eps,
                c.hc_iters as u32,
            );
            let pre_weights = match pre_prev_host {
                Some(pw) => pw,
                None => [1.0, 0.0, 0.0, 0.0],
            };
            self.hc_pre_prev = self.dense.upload_f32(&pre_weights);
            deepseek4_ops::hc_pre(&self.dense, &self.x_streams, &self.hc_pre_prev, 4, 0, &self.cur, d);
            self.dense.q4_rms_rows(&self.cur, &self.layers[il].attn_norm, &self.xn, 1, d, d, 0, c.eps);

            // 1c. Attention: Q LoRA, KV, NORM RoPE, KV cache update, compressor, MQA decode, de-rope, grouped out_proj
            qmv(&self.dense, &self.dense_tab, &self.layers[il].q_a, &self.xn, d, 0, &self.qa, c.q_lora, 0);
            self.dense.q4_rms_rows(&self.qa, &self.layers[il].q_a_norm, &self.qr, 1, c.q_lora, c.q_lora, 0, c.eps);
            qmv(&self.dense, &self.dense_tab, &self.layers[il].q_b, &self.qr, c.q_lora, 0, &self.q, nh * hd, 0);
            qmv(&self.dense, &self.dense_tab, &self.layers[il].kv, &self.xn, d, 0, &self.kv_a, hd, 0);
            self.dense.q4_rms_rows(&self.kv_a, &self.layers[il].kv_norm, &self.kv_n, 1, hd, hd, 0, c.eps);

            let cs_fwd: Vec<f32> = self.ropes[il].cache(p as i64, 1.0).into_iter().flat_map(|(co, si)| [co, si]).collect();
            let h_cs_fwd = self.dense.upload_f32(&cs_fwd);
            deepseek4_ops::rope_norm(&self.dense, &self.q, &h_cs_fwd, nh, hd, hd - c.n_rot, c.n_rot);
            deepseek4_ops::rope_norm(&self.dense, &self.kv_n, &h_cs_fwd, 1, hd, hd - c.n_rot, c.n_rot);

            // Copy roped KV row directly into `raw_kv[p]` on-device (zero host round-trip)
            self.dense.q4_copy(&self.kv_n, &self.layers[il].raw_kv, hd, self.cfg.max_ctx * hd, p * hd);

            // KV compressor at KV-source layers (2, 8, 14, 20)
            let ratio = c.ratio[il];
            if self.layers[il].comp.is_some() {
                let ckv = self.dense.upload_f32(&vec![0f32; hd]);
                let csc = self.dense.upload_f32(&vec![0f32; hd]);
                let cp = self.layers[il].comp.as_ref().unwrap();
                qmv(&self.dense, &self.dense_tab, &cp.kv, &self.xn, d, 0, &ckv, hd, 0);
                if let Some(gm) = &cp.gate {
                    qmv(&self.dense, &self.dense_tab, gm, &self.xn, d, 0, &csc, hd, 0);
                }
                if ratio == 1 {
                    let lat = self.dense.upload_f32(&vec![0f32; hd]);
                    self.dense.q4_rms_rows(&ckv, &cp.norm, &lat, 1, hd, hd, 0, c.eps);
                    deepseek4_ops::rope_norm(&self.dense, &lat, &h_cs_fwd, 1, hd, hd - c.n_rot, c.n_rot);
                    let comp_h = self.layers[il].comp_kv.as_ref().unwrap();
                    self.dense.q4_copy(&lat, comp_h, hd, self.cfg.max_ctx * hd, p * hd);
                } else if ratio == 2 {
                    if p % 2 == 0 {
                        self.layers[il].comp_pending_v = Some(ckv);
                        self.layers[il].comp_pending_s = Some(csc);
                    } else {
                        let v0 = self.layers[il].comp_pending_v.as_ref().unwrap();
                        let s0 = self.layers[il].comp_pending_s.as_ref().unwrap();
                        let lat = self.dense.upload_f32(&vec![0f32; hd]);
                        deepseek4_ops::kv_compress_ratio2(&self.dense, v0, &ckv, s0, &csc, &cp.norm, &lat, hd, 0, c.eps);
                        let cs_start: Vec<f32> = self.ropes[il].cache((p - 1) as i64, 1.0).into_iter().flat_map(|(co, si)| [co, si]).collect();
                        let h_cs_start = self.dense.upload_f32(&cs_start);
                        deepseek4_ops::rope_norm(&self.dense, &lat, &h_cs_start, 1, hd, hd - c.n_rot, c.n_rot);
                        let row_idx = p / 2;
                        let comp_h = self.layers[il].comp_kv.as_ref().unwrap();
                        self.dense.q4_copy(&lat, comp_h, hd, self.cfg.max_ctx * hd, row_idx * hd);
                    }
                }
            }

            // MQA decode over raw sliding window + visible compressed rows
            let raw_lo = (p + 1).saturating_sub(c.n_swa);
            let raw_n = p + 1 - raw_lo;
            let comp_n = if ratio == 0 { 0 } else { (p + 1) / ratio };
            let comp_buf = match c.kv_src[il] {
                Some(src_il) if ratio != 0 => self.layers[src_il].comp_kv.as_ref().unwrap(),
                _ => &self.layers[il].raw_kv,
            };
            deepseek4_ops::mqa_decode(
                &self.dense,
                &self.q,
                nh,
                &self.layers[il].raw_kv,
                self.cfg.max_ctx,
                raw_lo,
                raw_n,
                comp_buf,
                self.cfg.max_ctx,
                comp_n,
                &self.layers[il].sinks,
                &self.attn_o,
                1.0 / (hd as f32).sqrt(),
            );
            let cs_bwd: Vec<f32> = self.ropes[il].cache(p as i64, -1.0).into_iter().flat_map(|(co, si)| [co, si]).collect();
            let h_cs_bwd = self.dense.upload_f32(&cs_bwd);
            deepseek4_ops::rope_norm(&self.dense, &self.attn_o, &h_cs_bwd, nh, hd, hd - c.n_rot, c.n_rot);

            // Grouped output projection: 8 groups of 4096 -> 1024, then 8192 -> 5120
            let hpg = nh / c.o_groups;
            for g in 0..c.o_groups {
                qmv(
                    &self.dense,
                    &self.dense_tab,
                    &self.layers[il].wo_a_groups[g],
                    &self.attn_o,
                    nh * hd,
                    g * hpg * hd,
                    &self.oa,
                    c.o_groups * c.o_lora,
                    g * c.o_lora,
                );
            }
            qmv(&self.dense, &self.dense_tab, &self.layers[il].wo_b, &self.oa, c.o_groups * c.o_lora, 0, &self.attn_out, d, 0);

            // Attention hyper-connection post
            deepseek4_ops::hc_post(&self.dense, &self.attn_out, &self.x_streams, &self.hc_mix_attn, &self.x_next, d);
            std::mem::swap(&mut self.x_streams, &mut self.x_next);

            // 1d. FFN hyper-connection mixes + collapse with THIS layer's attention pre
            self.dense.q4_rms_rows(&self.x_streams, &self.ones_hc, &self.x_flat, 1, hc * d, hc * d, 0, c.eps);
            for s in 0..hc {
                qmv(&self.dense, &self.dense_tab, &self.layers[il].hc_ffn_fn[s], &self.x_flat, hc * d, s * d, &self.hc_mix_parts, hc * 24, s * 24);
            }
            deepseek4_ops::moe_combine_add(&self.dense, &self.hc_zeros_24, &self.hc_mix_parts, &self.hc_ones_iw, &self.hc_mix_raw, 24, hc);
            deepseek4_ops::hc_mix_params(
                &self.dense,
                &self.hc_mix_raw,
                &self.layers[il].hc_ffn_scale,
                &self.layers[il].hc_ffn_base,
                &self.hc_mix_ffn,
                c.hc_eps,
                c.hc_iters as u32,
            );
            deepseek4_ops::hc_pre(&self.dense, &self.x_streams, &self.hc_mix_attn, 24, 0, &self.cur, d);
            self.dense.q4_rms_rows(&self.cur, &self.layers[il].ffn_norm, &self.xn, 1, d, d, 0, c.eps);

            // 1e. Router on `dense` + overlap shared expert (dense) with routed experts (MI25 hits + Xeon CPU cold misses)
            qmv(&self.dense, &self.dense_tab, &self.layers[il].router, &self.xn, d, 0, &self.router_logits, c.n_expert, 0);
            deepseek4_ops::route_sqrt_softplus(
                &self.dense,
                &self.router_logits,
                &self.layers[il].bias,
                &self.router_ids_w,
                c.n_expert,
                k,
                c.w_scale,
                c.w_norm,
            );
            // Launch shared expert immediately on `dense` (fused gate+up+swiglu_clamp -> down)
            qmv_gate_up_swiglu_clamp(
                &self.dense,
                &self.dense_tab,
                &self.layers[il].gate_sh,
                &self.layers[il].up_sh,
                &self.xn,
                d,
                0,
                &self.sh_mid,
                ff,
                0,
                1,
                0,
                0,
                &self.id0,
                2,
                c.clamp_shexp[il],
            );
            qmv(&self.dense, &self.dense_tab, &self.layers[il].down_sh, &self.sh_mid, ff, 0, &self.sh_out, d, 0);

            // Read back 20 KB activation + 48 B router picks + 16 B ffn_pre_next
            let reads = self
                .dense
                .read_all(vec![
                    (self.xn.clone(), d),
                    (self.router_ids_w.clone(), 2 * k),
                    (self.hc_mix_ffn.clone(), 4),
                    (self.sh_out.clone(), d),
                ])
                .map_err(|e| anyhow!(e))?;
            let x_host = &reads[0];
            let iw_f = &reads[1];
            pre_prev_host = Some([reads[2][0], reads[2][1], reads[2][2], reads[2][3]]);
            let mut acc = reads[3].clone();

            let mut picks: Vec<(usize, f32)> = Vec::with_capacity(k);
            let mut cur_eids: Vec<usize> = Vec::with_capacity(k);
            for j in 0..k {
                let eid = iw_f[2 * j].to_bits() as usize;
                picks.push((eid, iw_f[2 * j + 1]));
                cur_eids.push(eid);
            }
            if il > 0 && !prev_eids.is_empty() {
                self.experts.observe_transition(il - 1, &prev_eids, &cur_eids);
            }
            if il + 1 < c.n_layer {
                self.experts.pin_lookahead(il, &cur_eids, il + 1, k);
            }
            prev_eids = cur_eids;

            let mut gpu_hits: Vec<(usize, f32)> = Vec::new();
            let mut cpu_misses: Vec<(usize, f32)> = Vec::new();
            for &(eid, w) in &picks {
                if let Some(slot) = self.experts.get_slot((il, eid)) {
                    gpu_hits.push((slot, w));
                } else {
                    cpu_misses.push((eid, w));
                }
            }

            // Overlap batched GPU hits on `expert_card` (MI25 HBM2) with parallel CPU cold misses (Xeon rayon)
            let clamp_e = c.clamp_exp[il];
            let (gpu_sum_res, miss_outs): (Result<Vec<f32>>, Vec<(f32, Vec<f32>)>) = std::thread::scope(|sc| {
                let g_handle = sc.spawn(|| self.experts.run_hits_batched(&gpu_hits, x_host, clamp_e, d));
                let misses = if cpu_misses.is_empty() {
                    Vec::new()
                } else {
                    let l_cpu = &self.model.layers[il];
                    cpu_misses
                        .par_iter()
                        .map(|&(eid, w)| {
                            fn sub_qmat<'b>(mat: QuantMat<'b>, r0: usize, n: usize) -> QuantMat<'b> {
                                let rb = mat.row_bytes();
                                QuantMat::new(mat.ty, n, mat.cols, &mat.bytes[r0 * rb..(r0 + n) * rb])
                            }
                            let mut g = vec![0f32; ff];
                            let mut u = vec![0f32; ff];
                            matvec_f32(sub_qmat(l_cpu.gate_exps, eid * ff, ff), x_host, 1, &mut g);
                            matvec_f32(sub_qmat(l_cpu.up_exps, eid * ff, ff), x_host, 1, &mut u);
                            for i in 0..ff {
                                g[i] = swiglu_clamp(g[i], u[i], clamp_e);
                            }
                            let mut o = vec![0f32; d];
                            matvec_f32(sub_qmat(l_cpu.down_exps, eid * d, d), &g, 1, &mut o);
                            (w, o)
                        })
                        .collect()
                };
                (g_handle.join().expect("gpu hit thread"), misses)
            });
            let gpu_sum = gpu_sum_res?;
            if !gpu_hits.is_empty() {
                for i in 0..d {
                    acc[i] += gpu_sum[i];
                }
            }
            for (w, eo) in miss_outs {
                for i in 0..d {
                    acc[i] += eo[i] * w;
                }
            }
            for &(eid, _) in &cpu_misses {
                self.experts.record_miss_and_maybe_promote((il, eid), self.model)?;
            }

            self.ffn_out = self.dense.upload_f32(&acc);
            deepseek4_ops::hc_post(&self.dense, &self.ffn_out, &self.x_streams, &self.hc_mix_ffn, &self.x_next, d);
            std::mem::swap(&mut self.x_streams, &mut self.x_next);
        }

        // 2. Final head collapse + RMS norm + LM output projection on `head_gpu` (WX 5100 or dense)
        let pp = pre_prev_host.unwrap_or([1.0, 0.0, 0.0, 0.0]);
        self.hc_pre_prev = self.dense.upload_f32(&pp);
        deepseek4_ops::hc_pre(&self.dense, &self.x_streams, &self.hc_pre_prev, 4, 0, &self.cur, d);
        let hc_out = self.dense.read_all(vec![(self.cur.clone(), d)]).map_err(|e| anyhow!(e))?.remove(0);

        let mut xo = vec![0f32; d];
        rms_norm(&hc_out, Some(&self.model.out_norm), d, c.eps, &mut xo);
        let _ = &self.out_norm;
        let h_xo = self.head_gpu.upload_f32(&xo);
        let h_logits = self.head_gpu.upload_f32(&vec![0f32; c.vocab]);
        qmv(&self.head_gpu, &self.head_tab, &self.output, &h_xo, d, 0, &h_logits, c.vocab, 0);
        let logits = self.head_gpu.read_all(vec![(h_logits, c.vocab)]).map_err(|e| anyhow!(e))?.remove(0);

        self.pos += 1;
        Ok(logits)
    }
}
