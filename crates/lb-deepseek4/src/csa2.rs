//! DeepSeek-V4.1-Flash Compressed Sparse Attention 2 (CSA2) context & KV indexing.
//!
//! Covers sliding-window attention (`128` tokens), Lightning Indexer Top-512 selection
//! (`index_dim = 128`), and 4-layer shared global KV ownership (`{2:2, 8:2, 14:2, 20:1}`)
//! up to `16384` tokens.

use anyhow::{bail, ensure, Result};
use half::f16;

/// Sliding window attention width.
pub const SWA_WINDOW: usize = 128;
/// Lightning indexer top-k compressed KV blocks.
pub const INDEX_TOP_K: usize = 512;
/// Global KV sources: `(source layer, sharing factor)`.
pub const GLOBAL_KV_SOURCES: [(usize, usize); 4] = [(2, 2), (8, 2), (14, 2), (20, 1)];
/// Maximum supported context length for CSA2.
pub const CSA2_MAX_CTX: usize = 16384;

/// Per-layer plan describing KV ownership and RoPE configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Csa2LayerPlan {
    pub layer: usize,
    pub kv_source_layer: usize,
    pub is_kv_owner: bool,
    pub rope_theta: f32,
}

impl Csa2LayerPlan {
    /// Build the default 40-layer plan.
    ///
    /// Layers map to their nearest global KV source layer (`2, 8, 14, 20`).
    /// `is_kv_owner` is true exactly for `[2, 8, 14, 20]`.
    pub fn build_default_40() -> Vec<Csa2LayerPlan> {
        let owners = [2usize, 8, 14, 20];
        let mut plans = Vec::with_capacity(40);
        for layer in 0..40usize {
            let is_kv_owner = owners.contains(&layer);
            let kv_source_layer = if is_kv_owner {
                layer
            } else {
                let mut best = layer;
                let mut best_dist = usize::MAX;
                for &owner in &owners {
                    let dist = layer.abs_diff(owner);
                    if dist < best_dist {
                        best_dist = dist;
                        best = owner;
                    }
                }
                best
            };
            let rope_theta = if layer <= 1 { 1e4 } else { 160_000.0 };
            plans.push(Csa2LayerPlan {
                layer,
                kv_source_layer,
                is_kv_owner,
                rope_theta,
            });
        }
        plans
    }
}

/// Lightning indexer selecting SWA window plus top-k older positions.
#[derive(Debug, Clone)]
pub struct LightningIndexer {
    pub index_dim: usize,
    pub top_k: usize,
    pub swa_window: usize,
}

impl Default for LightningIndexer {
    fn default() -> Self {
        Self {
            index_dim: 128,
            top_k: INDEX_TOP_K,
            swa_window: SWA_WINDOW,
        }
    }
}

impl LightningIndexer {
    /// Select visible KV positions for a query at `query_pos`.
    ///
    /// Always includes `[query_pos.saturating_sub(swa_window - 1) ..= query_pos]`.
    /// For older positions `< swa_start`, selects up to `top_k` highest-scoring positions
    /// from `indexer_scores`, returned sorted ascending and deduplicated.
    pub fn select_positions(&self, query_pos: usize, indexer_scores: &[f32]) -> Vec<usize> {
        let swa_start = query_pos.saturating_sub(self.swa_window.saturating_sub(1));
        let mut older: Vec<(usize, f32)> = (0..swa_start)
            .filter_map(|p| indexer_scores.get(p).copied().map(|s| (p, s)))
            .collect();
        if older.len() > self.top_k {
            older.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            older.truncate(self.top_k);
        }
        let mut out: Vec<usize> = older.into_iter().map(|(p, _)| p).collect();
        out.extend(swa_start..=query_pos);
        out.sort_unstable();
        out.dedup();
        out
    }
}

/// CSA2 compressed KV cache storing owner-layer `f16` rows and SWA ring buffers up to `16384`.
pub struct Csa2KvCache {
    pub plan: Vec<Csa2LayerPlan>,
    pub kv_dim: usize,
    pub max_ctx: usize,
    pub owner_kv: Vec<Vec<f16>>,
    pub swa_ring: Vec<Vec<f16>>,
}

impl Csa2KvCache {
    pub fn new(n_layers: usize, kv_dim: usize, max_ctx: usize) -> Result<Self> {
        ensure!(
            (1..=CSA2_MAX_CTX).contains(&max_ctx),
            "max_ctx {max_ctx} out of range 1..={CSA2_MAX_CTX}"
        );
        let mut plan = Csa2LayerPlan::build_default_40();
        plan.truncate(n_layers);
        let owner_kv = plan
            .iter()
            .map(|p| {
                if p.is_kv_owner {
                    vec![f16::ZERO; max_ctx * kv_dim]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let swa_ring = (0..n_layers)
            .map(|_| vec![f16::ZERO; SWA_WINDOW * kv_dim])
            .collect();
        Ok(Self {
            plan,
            kv_dim,
            max_ctx,
            owner_kv,
            swa_ring,
        })
    }

    pub fn push_kv(&mut self, layer: usize, pos: usize, kv_row: &[f32]) -> Result<()> {
        if layer >= self.plan.len() {
            bail!("layer {layer} >= {}", self.plan.len());
        }
        if pos >= self.max_ctx {
            bail!("pos {pos} >= max_ctx {}", self.max_ctx);
        }
        if kv_row.len() != self.kv_dim {
            bail!("kv_row len {} != kv_dim {}", kv_row.len(), self.kv_dim);
        }
        let ring_slot = (pos % SWA_WINDOW) * self.kv_dim;
        for (i, &v) in kv_row.iter().enumerate() {
            let h = f16::from_f32(v);
            self.swa_ring[layer][ring_slot + i] = h;
            if self.plan[layer].is_kv_owner {
                self.owner_kv[layer][pos * self.kv_dim + i] = h;
            }
        }
        Ok(())
    }

    pub fn memory_bytes(&self) -> usize {
        let owner: usize = self.owner_kv.iter().map(|v| v.len() * 2).sum();
        let swa: usize = self.swa_ring.iter().map(|v| v.len() * 2).sum();
        owner + swa
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_default_40_has_4_owners() {
        let plan = Csa2LayerPlan::build_default_40();
        assert_eq!(plan.len(), 40);
        let owners: Vec<usize> = plan
            .iter()
            .filter(|p| p.is_kv_owner)
            .map(|p| p.layer)
            .collect();
        assert_eq!(owners, vec![2, 8, 14, 20]);
        assert_eq!(plan[0].rope_theta, 1e4);
        assert_eq!(plan[2].rope_theta, 160_000.0);
    }

    #[test]
    fn lightning_indexer_selects_swa_plus_top_512() {
        let idx = LightningIndexer::default();
        let scores: Vec<f32> = (0..1001).map(|i| i as f32).collect();
        let pos = idx.select_positions(1000, &scores);
        // swa_start = 1000 - 127 = 873..=1000 (128 positions) + top 512 older = 640
        assert_eq!(pos.len(), 512 + 128);
        assert_eq!(*pos.last().unwrap(), 1000);
        assert!(pos.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn csa2_kv_cache_validates_and_pushes() {
        assert!(Csa2KvCache::new(40, 512, CSA2_MAX_CTX + 1).is_err());
        let mut cache = Csa2KvCache::new(40, 512, CSA2_MAX_CTX).unwrap();
        let row = vec![1.0f32; 512];
        cache.push_kv(2, 100, &row).unwrap();
        assert!(cache.memory_bytes() > 0);
    }
}
