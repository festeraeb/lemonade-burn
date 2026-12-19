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
use lb_gguf::{matvec_f32, GgmlType, QuantMat};
use lb_q4_gpu::deepseek4_ops;
use lb_q4_gpu::iq::{self, qmv, qmv_gate_up_swiglu_clamp, IqMat};
use lb_q4_gpu::{Gpu, Handle};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Maximum context length on the GPU device runner (`index_topk = 512` and `mqa_decode` covers 128 SWA + compressed KV).
pub const DEV_MAX_CTX: usize = 512;

/// Configuration for the multi-card DeepSeek V4.1 device runner.
#[derive(Clone, Debug)]
pub struct DevConfig {
    /// Device spec (`LB_WGPU_DEVICE` or `cuda:N`) for dense attention/HC/shared/KV.
    pub dense_card: String,
    /// Optional separate card (`LB_DS4_EXPERT_CARD`) for the hot routed-expert LRU cache.
    pub expert_card: Option<String>,
    /// Optional list of cards (`LB_DS4_EXPERT_CARDS`, comma-separated) for balanced multi-card expert sharding.
    pub expert_cards: Vec<String>,
    /// Optional separate card (`LB_DS4_HEAD_CARD`) for the static LM head.
    pub head_card: Option<String>,
    /// VRAM budget in MiB per expert card (`LB_DS4_EXPERT_MB`).
    pub expert_budget_mb: usize,
    /// Optional per-card VRAM budgets in MiB (`LB_DS4_EXPERT_MBS`, comma-separated).
    pub expert_budgets_mb: Vec<usize>,
    /// Host DDR4 RAM expert tier budget in MiB (`LB_DS4_RAM_MB`).
    pub ram_budget_mb: usize,
    /// Optional shared disk/tmpfs expert tier path (`LB_DS4_TIER_PATH`) and budget (`LB_DS4_TIER_MB`).
    pub disk_tier_path: Option<String>,
    pub disk_tier_mb: usize,
    /// Optional persistent expert heat profile path (`LB_DS4_EXPERT_PROFILE`).
    pub expert_profile: Option<String>,
    /// Save updated expert heat profile on Drop (`LB_DS4_EXPERT_PROFILE_SAVE=1`).
    pub expert_profile_save: bool,
    /// Number of hits before a cold expert is DMA-promoted into VRAM (`0` = static preload only, `1` = first miss, `2` = tandem filter).
    pub promote_threshold: u32,
    /// Maximum context length (up to `DEV_MAX_CTX` = 512 on GPU).
    pub max_ctx: usize,
}

impl Default for DevConfig {
    fn default() -> Self {
        let expert_card = std::env::var("LB_DS4_EXPERT_CARD").ok().filter(|s| !s.is_empty());
        let expert_cards: Vec<String> = std::env::var("LB_DS4_EXPERT_CARDS")
            .ok()
            .map(|s| s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect())
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| expert_card.clone().into_iter().collect());
        let expert_budgets_mb: Vec<usize> = std::env::var("LB_DS4_EXPERT_MBS")
            .ok()
            .map(|s| s.split(',').filter_map(|x| x.trim().parse::<usize>().ok()).collect())
            .unwrap_or_default();
        Self {
            dense_card: std::env::var("LB_DS4_DENSE_CARD").unwrap_or_else(|_| "default".into()),
            expert_card,
            expert_cards,
            head_card: std::env::var("LB_DS4_HEAD_CARD").ok().filter(|s| !s.is_empty()),
            expert_budget_mb: std::env::var("LB_DS4_EXPERT_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(13_500),
            expert_budgets_mb,
            ram_budget_mb: std::env::var("LB_DS4_RAM_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0),
            disk_tier_path: std::env::var("LB_DS4_TIER_PATH").ok().filter(|s| !s.is_empty()),
            disk_tier_mb: std::env::var("LB_DS4_TIER_MB")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(8192),
            expert_profile: std::env::var("LB_DS4_EXPERT_PROFILE").ok().filter(|s| !s.is_empty()),
            expert_profile_save: std::env::var("LB_DS4_EXPERT_PROFILE_SAVE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            promote_threshold: std::env::var("LB_DS4_PROMOTE_HITS")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(2),
            max_ctx: DEV_MAX_CTX.max(MAX_CTX),
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub ram_hits: u64,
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
            promote_threshold,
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

    fn new_with_threshold_init(promote_threshold: u32) -> u32 {
        promote_threshold
    }

    fn record_miss_and_maybe_promote(
        &mut self,
        key: (usize, usize),
        m: &Model<'_>,
        ram: Option<&RamExpert>,
    ) -> Result<()> {
        self.stats.cpu_misses += 1;
        if self.max_slots == 0 || self.promote_threshold == 0 {
            return Ok(());
        }
        let cnt = self.hit_counts.entry(key).or_insert(0);
        *cnt += 1;
        if *cnt < self.promote_threshold {
            return Ok(());
        }
        self.insert_vram_expert(key, m, ram)
    }

    fn insert_vram_expert(
        &mut self,
        key: (usize, usize),
        m: &Model<'_>,
        ram: Option<&RamExpert>,
    ) -> Result<()> {
        if self.max_slots == 0 || self.map.contains_key(&key) {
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
        let exp = if let Some(re) = ram {
            CachedExpert {
                gate: IqMat::upload(&self.gpu, l.gate_exps.ty, ff, l.gate_exps.cols, &re.gate).map_err(|e| anyhow!(e))?,
                up: IqMat::upload(&self.gpu, l.up_exps.ty, ff, l.up_exps.cols, &re.up).map_err(|e| anyhow!(e))?,
                down: IqMat::upload(&self.gpu, l.down_exps.ty, d, l.down_exps.cols, &re.down).map_err(|e| anyhow!(e))?,
            }
        } else {
            let slice_exp = |mat: QuantMat<'_>, rows_per_e: usize| -> Result<IqMat> {
                let rb = mat.row_bytes();
                let start = eid * rows_per_e * rb;
                let end = start + rows_per_e * rb;
                IqMat::upload(&self.gpu, mat.ty, rows_per_e, mat.cols, &mat.bytes[start..end]).map_err(|e| anyhow!(e))
            };
            CachedExpert {
                gate: slice_exp(l.gate_exps, ff)?,
                up: slice_exp(l.up_exps, ff)?,
                down: slice_exp(l.down_exps, d)?,
            }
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

/// Owned DDR4 RAM copy of one routed expert `(gate, up, down)` to avoid NFS page-fault stalls on CPU misses.
struct RamExpert {
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_cols: usize,
    up_cols: usize,
    down_cols: usize,
    gate: Vec<u8>,
    up: Vec<u8>,
    down: Vec<u8>,
}

impl RamExpert {
    fn from_model(m: &Model<'_>, il: usize, eid: usize) -> Self {
        let l = &m.layers[il];
        let (d, ff) = (m.cfg.n_embd, m.cfg.ff_exp);
        let copy_slice = |mat: QuantMat<'_>, rows: usize| -> Vec<u8> {
            let rb = mat.row_bytes();
            let start = eid * rows * rb;
            mat.bytes[start..start + rows * rb].to_vec()
        };
        Self {
            gate_ty: l.gate_exps.ty,
            up_ty: l.up_exps.ty,
            down_ty: l.down_exps.ty,
            gate_cols: l.gate_exps.cols,
            up_cols: l.up_exps.cols,
            down_cols: l.down_exps.cols,
            gate: copy_slice(l.gate_exps, ff),
            up: copy_slice(l.up_exps, ff),
            down: copy_slice(l.down_exps, d),
        }
    }

    fn total_bytes(&self) -> usize {
        self.gate.len() + self.up.len() + self.down.len()
    }
}

/// Balanced multi-card expert pool + host RAM expert tier + persistent heat profile.
struct ExpertPool {
    caches: Vec<ExpertCache>,
    layer_card: Vec<usize>,
    ram: HashMap<(usize, usize), RamExpert>,
    ram_used_bytes: u64,
    ram_budget_bytes: u64,
    profile_path: Option<String>,
    profile_save: bool,
    global_hits: HashMap<(usize, usize), u64>,
}

/// Assign `n_layer` layers contiguously in proportion to each card's `max_slots` capacity.
pub fn assign_layers_to_cards(n_layer: usize, capacities: &[usize]) -> Vec<usize> {
    if capacities.is_empty() {
        return vec![0; n_layer];
    }
    let total: usize = capacities.iter().sum();
    if total == 0 {
        return (0..n_layer).map(|il| (il * capacities.len()) / n_layer.max(1)).collect();
    }
    let mut out = Vec::with_capacity(n_layer);
    let mut acc = 0usize;
    let mut assigned = 0usize;
    for (ci, &cap) in capacities.iter().enumerate() {
        acc += cap;
        let target_end = if ci + 1 == capacities.len() {
            n_layer
        } else {
            ((acc * n_layer + total / 2) / total).min(n_layer)
        };
        while assigned < target_end {
            out.push(ci);
            assigned += 1;
        }
    }
    while out.len() < n_layer {
        out.push(capacities.len() - 1);
    }
    out
}

/// Parse `<layer> <expert> <hits>` lines from a Strata/Burn expert heat profile.
pub fn parse_expert_profile(text: &str, n_layer: usize, n_expert: usize) -> Vec<((usize, usize), u64)> {
    let mut merged: HashMap<(usize, usize), u64> = HashMap::new();
    for line in text.lines() {
        let s = line.trim();
        if s.is_empty() || s.starts_with('#') {
            continue;
        }
        let mut it = s.split_whitespace();
        let (Some(ls), Some(es), Some(hs)) = (it.next(), it.next(), it.next()) else {
            continue;
        };
        if let (Ok(il), Ok(eid), Ok(hits)) = (ls.parse::<usize>(), es.parse::<usize>(), hs.parse::<u64>()) {
            if il < n_layer && eid < n_expert && hits > 0 {
                let e = merged.entry((il, eid)).or_insert(0);
                *e = (*e).max(hits);
            }
        }
    }
    let mut out: Vec<((usize, usize), u64)> = merged.into_iter().collect();
    out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    out
}

impl ExpertPool {
    fn new(
        caches: Vec<ExpertCache>,
        n_layer: usize,
        ram_budget_mb: usize,
        profile_path: Option<String>,
        profile_save: bool,
    ) -> Self {
        let caps: Vec<usize> = caches.iter().map(|c| c.max_slots).collect();
        let layer_card = assign_layers_to_cards(n_layer, &caps);
        Self {
            caches,
            layer_card,
            ram: HashMap::new(),
            ram_used_bytes: 0,
            ram_budget_bytes: (ram_budget_mb as u64).saturating_mul(1024 * 1024),
            profile_path,
            profile_save,
            global_hits: HashMap::new(),
        }
    }

    fn preload_from_profile(&mut self, m: &Model<'_>) -> Result<()> {
        let Some(path) = self.profile_path.clone() else {
            return Ok(());
        };
        let Ok(txt) = std::fs::read_to_string(&path) else {
            eprintln!("ds4: expert profile {path} not found; starting cold");
            return Ok(());
        };
        let entries = parse_expert_profile(&txt, m.cfg.n_layer, m.cfg.n_expert);
        if entries.is_empty() {
            return Ok(());
        }
        for &(k, h) in &entries {
            self.global_hits.insert(k, h);
        }

        let mut vram_loaded: HashSet<(usize, usize)> = HashSet::new();
        let mut per_card_counts = vec![0usize; self.caches.len()];
        for &(key @ (il, _eid), _hits) in &entries {
            let ci = self.layer_card[il];
            let cache = &mut self.caches[ci];
            if per_card_counts[ci] < cache.max_slots {
                cache.insert_vram_expert(key, m, None)?;
                vram_loaded.insert(key);
                per_card_counts[ci] += 1;
            }
        }
        eprintln!(
            "ds4: preloaded {} experts into VRAM across {} card(s) from {path}: {:?}",
            vram_loaded.len(),
            self.caches.len(),
            per_card_counts
        );

        if self.ram_budget_bytes > 0 {
            let mut to_ram: Vec<(usize, usize)> = Vec::new();
            let mut rem = self.ram_budget_bytes;
            for &(key @ (il, _eid), _hits) in &entries {
                if vram_loaded.contains(&key) || self.ram.contains_key(&key) {
                    continue;
                }
                let l = &m.layers[il];
                let (d, ff) = (m.cfg.n_embd, m.cfg.ff_exp);
                let sz = (l.gate_exps.row_bytes() * ff + l.up_exps.row_bytes() * ff + l.down_exps.row_bytes() * d) as u64;
                if let Some(next_rem) = rem.checked_sub(sz) {
                    rem = next_rem;
                    to_ram.push(key);
                } else {
                    break;
                }
            }
            let built: Vec<((usize, usize), RamExpert)> = to_ram
                .into_par_iter()
                .map(|key @ (il, eid)| (key, RamExpert::from_model(m, il, eid)))
                .collect();
            for (k, re) in built {
                self.ram_used_bytes = self.ram_used_bytes.saturating_add(re.total_bytes() as u64);
                self.ram.insert(k, re);
            }
            eprintln!(
                "ds4: preloaded {} experts into host RAM ({} MiB / {} MiB)",
                self.ram.len(),
                self.ram_used_bytes >> 20,
                self.ram_budget_bytes >> 20
            );
        }
        Ok(())
    }

    fn stats(&self) -> CacheStats {
        let mut s = CacheStats::default();
        for c in &self.caches {
            s.hits += c.stats.hits;
            s.ram_hits += c.stats.ram_hits;
            s.cpu_misses += c.stats.cpu_misses;
            s.promotions += c.stats.promotions;
            s.lookahead_pins += c.stats.lookahead_pins;
            s.lookahead_hits += c.stats.lookahead_hits;
        }
        s
    }

    fn get_slot(&mut self, key: (usize, usize)) -> Option<usize> {
        let ci = self.layer_card[key.0];
        *self.global_hits.entry(key).or_insert(0) += 1;
        self.caches[ci].get_slot(key)
    }

    fn observe_transition(&mut self, prev_layer: usize, prev_eids: &[usize], cur_eids: &[usize]) {
        let ci = self.layer_card[prev_layer];
        if self.layer_card.get(prev_layer + 1) == Some(&ci) {
            self.caches[ci].observe_transition(prev_layer, prev_eids, cur_eids);
        }
    }

    fn pin_lookahead(&mut self, cur_layer: usize, cur_eids: &[usize], next_layer: usize, top_n: usize) {
        let ci = self.layer_card[cur_layer];
        if self.layer_card.get(next_layer) == Some(&ci) {
            self.caches[ci].pin_lookahead(cur_layer, cur_eids, next_layer, top_n);
        }
    }

    fn ram_get(&self, il: usize, eid: usize) -> Option<&RamExpert> {
        self.ram.get(&(il, eid))
    }

    fn record_ram_hit(&mut self, il: usize) {
        let ci = self.layer_card[il];
        self.caches[ci].stats.ram_hits += 1;
    }

    fn record_miss_and_maybe_promote(&mut self, key: (usize, usize), m: &Model<'_>) -> Result<()> {
        let ci = self.layer_card[key.0];
        let ram_ref = self.ram.get(&key);
        self.caches[ci].record_miss_and_maybe_promote(key, m, ram_ref)
    }

    fn run_hits_batched(&self, il: usize, hits: &[(usize, f32)], x_host: &[f32], limit: f32, d: usize) -> Result<Vec<f32>> {
        let ci = self.layer_card[il];
        self.caches[ci].run_hits_batched(hits, x_host, limit, d)
    }
}

impl Drop for ExpertPool {
    fn drop(&mut self) {
        if !self.profile_save {
            return;
        }
        let Some(ref path) = self.profile_path else {
            return;
        };
        let mut lines: Vec<((usize, usize), u64)> = self.global_hits.iter().map(|(&k, &v)| (k, v)).collect();
        lines.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut buf = String::new();
        for ((il, eid), hits) in lines {
            buf.push_str(&format!("{il} {eid} {hits}\n"));
        }
        let tmp = format!("{path}.tmp");
        if std::fs::write(&tmp, buf).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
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
    experts: ExpertPool,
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
    engram_kv: Handle,
    ckv_tmp: Handle,
    csc_tmp: Handle,
    lat_tmp: Handle,
    head_logits: Handle,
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
    } else if let Some(idx_s) = spec.strip_prefix("cuda:") {
        #[cfg(feature = "cuda")]
        {
            let idx: usize = idx_s.parse().map_err(|_| anyhow!("invalid cuda index in {spec}"))?;
            Gpu::open_cuda(idx).map_err(|e| anyhow!("open {spec}: {e}"))?
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = idx_s;
            bail!("spec {spec} requires building lb-deepseek4 with feature `cuda`");
        }
    } else {
        Gpu::open_wgpu(spec).map_err(|e| anyhow!("open {spec}: {e}"))?
    };
    Ok(Arc::new(gpu))
}

impl<'m, 'a> DevModel<'m, 'a> {
    pub fn new(model: &'m Model<'a>, cfg: DevConfig) -> Result<Self> {
        let c = &model.cfg;
        if cfg.max_ctx > DEV_MAX_CTX {
            bail!("max_ctx {} exceeds GPU short-context limit {DEV_MAX_CTX} (indexer not yet wired)", cfg.max_ctx);
        }
        let mut opened: HashMap<String, (Arc<Gpu>, Handle)> = HashMap::new();
        let mut get_gpu = |spec: &str| -> Result<(Arc<Gpu>, Handle)> {
            if let Some(pair) = opened.get(spec) {
                return Ok(pair.clone());
            }
            let g = open_card(spec)?;
            let t = iq::tables(&g);
            opened.insert(spec.to_string(), (Arc::clone(&g), t.clone()));
            Ok((g, t))
        };

        let (dense, dense_tab) = get_gpu(&cfg.dense_card)?;
        let (head_gpu, head_tab) = match &cfg.head_card {
            Some(spec) => get_gpu(spec)?,
            None => (Arc::clone(&dense), dense_tab.clone()),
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
        let expert_specs: Vec<String> = if cfg.expert_cards.is_empty() {
            vec![cfg.dense_card.clone()]
        } else {
            cfg.expert_cards.clone()
        };
        let mut caches = Vec::with_capacity(expert_specs.len());
        for (idx, spec) in expert_specs.iter().enumerate() {
            let (egpu, etab) = get_gpu(spec)?;
            let budget_mb = cfg.expert_budgets_mb.get(idx).copied().unwrap_or(cfg.expert_budget_mb);
            let max_slots = (budget_mb * 1024 * 1024) / one_exp_bytes.max(1);
            caches.push(ExpertCache::new(egpu, etab, max_slots, cfg.promote_threshold, d, ff, c.n_used));
        }
        let mut experts = ExpertPool::new(
            caches,
            c.n_layer,
            cfg.ram_budget_mb,
            cfg.expert_profile.clone(),
            cfg.expert_profile_save,
        );
        experts.preload_from_profile(model)?;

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
        let engram_kv = dense.upload_f32(&vec![0f32; (hc + 1) * d]);
        let ckv_tmp = dense.upload_f32(&vec![0f32; hd]);
        let csc_tmp = dense.upload_f32(&vec![0f32; hd]);
        let lat_tmp = dense.upload_f32(&vec![0f32; hd]);
        let head_logits = head_gpu.upload_f32(&vec![0f32; c.vocab]);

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
            engram_kv,
            ckv_tmp,
            csc_tmp,
            lat_tmp,
            head_logits,
        })
    }

    pub fn stats(&self) -> CacheStats {
        self.experts.stats()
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
                qmv(&self.dense, &self.dense_tab, &eg.kv, &h_rows, rows.len(), 0, &self.engram_kv, (hc + 1) * d, 0);
                deepseek4_ops::engram_apply(&self.dense, &self.x_streams, &self.engram_kv, &eg.gate, d, c.eps);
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
                let cp = self.layers[il].comp.as_ref().unwrap();
                if ratio == 2 && p % 2 == 0 {
                    let ckv = self.dense.upload_f32(&vec![0f32; hd]);
                    let csc = self.dense.upload_f32(&vec![0f32; hd]);
                    qmv(&self.dense, &self.dense_tab, &cp.kv, &self.xn, d, 0, &ckv, hd, 0);
                    if let Some(gm) = &cp.gate {
                        qmv(&self.dense, &self.dense_tab, gm, &self.xn, d, 0, &csc, hd, 0);
                    }
                    self.layers[il].comp_pending_v = Some(ckv);
                    self.layers[il].comp_pending_s = Some(csc);
                } else {
                    qmv(&self.dense, &self.dense_tab, &cp.kv, &self.xn, d, 0, &self.ckv_tmp, hd, 0);
                    if let Some(gm) = &cp.gate {
                        qmv(&self.dense, &self.dense_tab, gm, &self.xn, d, 0, &self.csc_tmp, hd, 0);
                    }
                    if ratio == 1 {
                        self.dense.q4_rms_rows(&self.ckv_tmp, &cp.norm, &self.lat_tmp, 1, hd, hd, 0, c.eps);
                        deepseek4_ops::rope_norm(&self.dense, &self.lat_tmp, &h_cs_fwd, 1, hd, hd - c.n_rot, c.n_rot);
                        let comp_h = self.layers[il].comp_kv.as_ref().unwrap();
                        self.dense.q4_copy(&self.lat_tmp, comp_h, hd, self.cfg.max_ctx * hd, p * hd);
                    } else if ratio == 2 {
                        let v0 = self.layers[il].comp_pending_v.as_ref().unwrap();
                        let s0 = self.layers[il].comp_pending_s.as_ref().unwrap();
                        deepseek4_ops::kv_compress_ratio2(&self.dense, v0, &self.ckv_tmp, s0, &self.csc_tmp, &cp.norm, &self.lat_tmp, hd, 0, c.eps);
                        let cs_start: Vec<f32> = self.ropes[il].cache((p - 1) as i64, 1.0).into_iter().flat_map(|(co, si)| [co, si]).collect();
                        let h_cs_start = self.dense.upload_f32(&cs_start);
                        deepseek4_ops::rope_norm(&self.dense, &self.lat_tmp, &h_cs_start, 1, hd, hd - c.n_rot, c.n_rot);
                        let row_idx = p / 2;
                        let comp_h = self.layers[il].comp_kv.as_ref().unwrap();
                        self.dense.q4_copy(&self.lat_tmp, comp_h, hd, self.cfg.max_ctx * hd, row_idx * hd);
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
            let ram_map = &self.experts.ram;
            let ram_hit_cnt = cpu_misses.iter().filter(|&&(eid, _)| ram_map.contains_key(&(il, eid))).count();
            let ci = self.experts.layer_card[il];
            let card_cache = &self.experts.caches[ci];

            // Overlap batched GPU hits on `expert` card with parallel CPU cold misses (DDR4 RAM tier first, then mmap)
            let clamp_e = c.clamp_exp[il];
            let (gpu_sum_res, miss_outs): (Result<Vec<f32>>, Vec<(f32, Vec<f32>)>) = std::thread::scope(|sc| {
                let g_handle = sc.spawn(|| card_cache.run_hits_batched(&gpu_hits, x_host, clamp_e, d));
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
                            let (gm, um, dm) = if let Some(re) = ram_map.get(&(il, eid)) {
                                (
                                    QuantMat::new(re.gate_ty, ff, re.gate_cols, &re.gate),
                                    QuantMat::new(re.up_ty, ff, re.up_cols, &re.up),
                                    QuantMat::new(re.down_ty, d, re.down_cols, &re.down),
                                )
                            } else {
                                (
                                    sub_qmat(l_cpu.gate_exps, eid * ff, ff),
                                    sub_qmat(l_cpu.up_exps, eid * ff, ff),
                                    sub_qmat(l_cpu.down_exps, eid * d, d),
                                )
                            };
                            let mut g = vec![0f32; ff];
                            let mut u = vec![0f32; ff];
                            matvec_f32(gm, x_host, 1, &mut g);
                            matvec_f32(um, x_host, 1, &mut u);
                            for i in 0..ff {
                                g[i] = swiglu_clamp(g[i], u[i], clamp_e);
                            }
                            let mut o = vec![0f32; d];
                            matvec_f32(dm, &g, 1, &mut o);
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
            for _ in 0..ram_hit_cnt {
                self.experts.record_ram_hit(il);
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
        qmv(&self.head_gpu, &self.head_tab, &self.output, &h_xo, d, 0, &self.head_logits, c.vocab, 0);
        let logits = self.head_gpu.read_all(vec![(self.head_logits.clone(), c.vocab)]).map_err(|e| anyhow!(e))?.remove(0);

        self.pos += 1;
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assign_layers_proportional_and_balanced() {
        // E.g. 4 P100s: card 0 (6 GB) + cards 1..3 (12.5 GB each)
        let map = assign_layers_to_cards(40, &[600, 1250, 1250, 1250]);
        assert_eq!(map.len(), 40);
        let counts: Vec<usize> = (0..4).map(|c| map.iter().filter(|&&x| x == c).count()).collect();
        assert_eq!(counts.iter().sum::<usize>(), 40);
        assert!(counts[0] >= 5 && counts[0] <= 7, "card 0 count: {:?}", counts);
        for &c in &counts[1..] {
            assert!(c >= 10 && c <= 13, "card 1..3 count: {:?}", counts);
        }
    }

    #[test]
    fn parse_profile_dedup_and_sort() {
        let txt = "# comment\n0 12 5\n1 3 10\n0 12 8\n99 1 100\n2 bad line\n";
        let out = parse_expert_profile(txt, 40, 384);
        assert_eq!(out, vec![((1, 3), 10), ((0, 12), 8)]);
    }
}
