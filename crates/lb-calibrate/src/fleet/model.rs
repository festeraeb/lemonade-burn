//! Model description. Built from GGUF shards (tensor shapes and types via lb-gguf, never
//! reading tensor data) or from JSON for synthetic tests.

use anyhow::{bail, Context, Result};
use lb_gguf::{Gguf, GgmlType};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct ModelDesc {
    pub name: String,
    pub arch: String,
    pub n_layer: usize,
    /// Leading layers without routed experts.
    pub n_dense_lead: usize,
    /// Routed experts per MoE layer; 0 = dense model.
    pub n_expert: usize,
    pub top_k: usize,
    /// Mean bytes of one routed expert (gate+up+down) as stored.
    pub expert_bytes: u64,
    /// Mean non-expert bytes per layer (attention/conv, norms, shared experts, dense FFN).
    pub dense_layer_bytes: u64,
    /// Embedding + output head bytes (kept in host RAM: the engine runs the head on the CPU).
    pub head_bytes: u64,
    pub total_bytes: u64,
    /// Element counts, for re-pricing the model in other quants.
    pub params_dense: u64,
    pub params_expert: u64,
    pub largest_tensor_bytes: u64,
    /// Hidden width (activation payload for helper round trips); null if unknown.
    #[serde(default)]
    pub hidden: Option<usize>,
    /// KV bytes per token summed over layers (f16 K and V); null when the arch's KV layout is
    /// not the plain one (MLA etc.): the per-card reserve then has to cover it.
    #[serde(default)]
    pub kv_bytes_per_token: Option<u64>,
    /// Tensor types present with their byte share, e.g. {"IQ1_S": 2.1e11}.
    #[serde(default)]
    pub type_bytes: BTreeMap<String, u64>,
    #[serde(default)]
    pub files: Vec<String>,
    /// Real bytes of ONE routed expert per layer (0 = no routed experts there): quants with mixed types give the
    /// layers different expert sizes, which the mean in `expert_bytes` hides.
    #[serde(default)]
    pub layer_expert_bytes: Vec<u64>,
    /// Real non-expert bytes per layer.
    #[serde(default)]
    pub layer_dense_bytes: Vec<u64>,
    /// Per-layer input / n-gram tables: row lookups by token, read through the file mapping, never on the card.
    #[serde(default)]
    pub table_bytes: u64,
    /// The token embedding (row lookups, host RAM); part of `head_bytes`.
    #[serde(default)]
    pub token_embd_bytes: u64,
    /// No separate output matrix: the head reads the token embedding.
    #[serde(default)]
    pub tied_head: bool,
    /// K+V per attention pass of a token: `(bytes per position at f16, positions kept)`, 0 = the whole context.
    /// Knows layers without attention, sliding windows and looped layers, which `kv_bytes_per_token` does not.
    #[serde(default)]
    pub kv_layers: Vec<(u64, usize)>,
    /// Trailing draft (MTP / nextn) layers, not needed to answer.
    #[serde(default)]
    pub n_draft_layer: usize,
    /// Looped models: `(start, end, count)`; layers start..end run `count` times per token.
    #[serde(default)]
    pub layer_loop: Option<(usize, usize, usize)>,
}

impl ModelDesc {
    pub fn moe_layers(&self) -> usize {
        if self.n_expert == 0 {
            0
        } else {
            self.n_layer - self.n_dense_lead
        }
    }
    pub fn expert_total_bytes(&self) -> u64 {
        self.expert_bytes * (self.n_expert * self.moe_layers()) as u64
    }
    pub fn dense_total_bytes(&self) -> u64 {
        self.dense_layer_bytes * self.n_layer as u64
    }
    pub fn kv_bytes(&self, ctx: usize) -> u64 {
        if self.kv_layers.is_empty() {
            return self.kv_bytes_per_token.unwrap_or(0) * ctx as u64;
        }
        self.kv_layers.iter().map(|&(b, keep)| b * if keep == 0 { ctx } else { keep.min(ctx) } as u64).sum()
    }
    /// Layers that answer a token (without draft layers).
    pub fn n_answer_layer(&self) -> usize {
        self.n_layer - self.n_draft_layer
    }
    /// Bytes of one routed expert of physical layer `l` (0 for a layer without routed experts).
    pub fn expert_bytes_at(&self, l: usize) -> u64 {
        match self.layer_expert_bytes.get(l) {
            Some(&b) => b,
            None if self.n_expert > 0 && l >= self.n_dense_lead && l < self.n_layer => self.expert_bytes,
            None => 0,
        }
    }
    /// Expert bytes per answering layer: what a placement chooses from.
    pub fn expert_sizes(&self) -> Vec<usize> {
        (0..self.n_answer_layer()).map(|l| self.expert_bytes_at(l) as usize).collect()
    }
    /// Non-expert bytes the card must hold: the answering layers, the output matrix and the small end tensors.
    pub fn dense_card_bytes(&self) -> u64 {
        let layers = match self.layer_dense_bytes.len() {
            0 => self.dense_layer_bytes * self.n_answer_layer() as u64,
            _ => self.layer_dense_bytes[..self.n_answer_layer()].iter().sum(),
        };
        let embd = if self.tied_head { 0 } else { self.token_embd_bytes };
        layers + self.head_bytes - self.table_bytes - embd
    }
    /// Physical layer of a routing slot (a looped model routes in more slots than it has layers).
    pub fn phys(&self, slot: usize) -> usize {
        match self.layer_loop {
            Some((a, b, _)) if slot >= self.n_layer && b > a => a + (slot - self.n_layer) % (b - a),
            _ => slot,
        }
    }
    /// Routing slots per token.
    pub fn n_slots(&self) -> usize {
        self.n_answer_layer() + self.layer_loop.map_or(0, |(a, b, c)| (b - a) * c.saturating_sub(1))
    }
    pub fn load_json(p: &Path) -> Result<Self> {
        serde_json::from_str(&std::fs::read_to_string(p).with_context(|| p.display().to_string())?).context("model json")
    }
}

/// (name, values per block, bytes per block) for a ggml type id. Block sizes are those of
/// ggml-common.h (not measured here); types lb-gguf already knows go through its table.
fn type_info(ty: GgmlType) -> Option<(String, usize, usize)> {
    if let Some((b, s)) = ty.block() {
        return Some((ty.name(), b, s));
    }
    let GgmlType::Other(id) = ty else { return None };
    let (n, b, s) = match id {
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        15 => ("Q8_K", 256, 292),
        16 => ("IQ2_XXS", 256, 66),
        17 => ("IQ2_XS", 256, 74),
        18 => ("IQ3_XXS", 256, 98),
        19 => ("IQ1_S", 256, 50),
        20 => ("IQ4_NL", 32, 18),
        21 => ("IQ3_S", 256, 110),
        22 => ("IQ2_S", 256, 82),
        23 => ("IQ4_XS", 256, 136),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        29 => ("IQ1_M", 256, 56),
        30 => ("BF16", 1, 2),
        _ => return None,
    };
    Some((n.to_string(), b, s))
}

/// `name-00001-of-00006.gguf` -> all six shard paths; any other path -> itself.
pub fn expand_shards(p: &Path) -> Result<Vec<PathBuf>> {
    let fname = p.file_name().and_then(|f| f.to_str()).unwrap_or("");
    if let Some(i) = fname.rfind("-of-") {
        let total = &fname[i + 4..fname.len() - ".gguf".len().min(fname.len())];
        if let (Ok(n), true) = (total.parse::<usize>(), i >= 6) {
            let stem = &fname[..i - 6];
            let width = total.len();
            let mut out = Vec::new();
            for k in 1..=n {
                let q = p.with_file_name(format!("{stem}-{:0w$}-of-{total}.gguf", k, w = width));
                if !q.exists() {
                    bail!("shard {} missing", q.display());
                }
                out.push(q);
            }
            return Ok(out);
        }
    }
    Ok(vec![p.to_path_buf()])
}

/// Read shapes only from the given file (and its sibling shards).
pub fn from_gguf(path: &Path) -> Result<ModelDesc> {
    let files = expand_shards(path)?;
    let mut meta_g: Option<Gguf> = None;
    let (mut total, mut largest) = (0u64, 0u64);
    let mut type_bytes: BTreeMap<String, u64> = BTreeMap::new();
    // per layer: expert bytes, dense bytes, expert tensors seen
    let mut exp_bytes: BTreeMap<usize, u64> = BTreeMap::new();
    let mut dense_bytes: BTreeMap<usize, u64> = BTreeMap::new();
    let (mut head, mut p_dense, mut p_exp) = (0u64, 0u64, 0u64);
    let (mut table_bytes, mut token_embd_bytes, mut has_output) = (0u64, 0u64, false);
    let mut n_expert_t = 0usize;
    for f in &files {
        let g = Gguf::open(f).with_context(|| f.display().to_string())?;
        for t in &g.tensors {
            let Some((tn, blk, bs)) = type_info(t.ty) else { bail!("{}: unknown tensor type", t.name) };
            let elems = t.n_elems() as u64;
            let bytes = elems / blk as u64 * bs as u64;
            total += bytes;
            largest = largest.max(bytes);
            *type_bytes.entry(tn).or_default() += bytes;
            let layer = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|n| n.parse::<usize>().ok());
            match layer {
                Some(l) if t.name.contains("_exps.") => {
                    *exp_bytes.entry(l).or_default() += bytes;
                    p_exp += elems;
                    n_expert_t = n_expert_t.max(*t.dims.last().unwrap_or(&0));
                }
                Some(l) => {
                    *dense_bytes.entry(l).or_default() += bytes;
                    p_dense += elems;
                }
                None => {
                    // `head_bytes` keeps its old meaning (everything outside the layers); the parts are listed beside it
                    match t.name.as_str() {
                        "token_embd.weight" => token_embd_bytes += bytes,
                        "output.weight" => has_output = true,
                        n if n.starts_with("per_layer_token_embd") || n.contains("ngram") || n.contains("ple_table") => table_bytes += bytes,
                        _ => {}
                    }
                    head += bytes;
                    p_dense += elems;
                }
            }
        }
        if g.meta.contains_key("general.architecture") {
            meta_g = Some(g);
        }
    }
    let g = meta_g.context("no shard carries the metadata")?;
    let arch = g.meta_str("general.architecture").context("general.architecture")?.to_string();
    let k = |key: &str| g.meta_u64(&format!("{arch}.{key}"));
    let n_layer = k("block_count").context("block_count")? as usize;
    let n_expert = k("expert_count").map(|v| v as usize).unwrap_or(n_expert_t);
    let top_k = k("expert_used_count").unwrap_or(0) as usize;
    let moe_layers: Vec<usize> = exp_bytes.keys().copied().collect();
    let n_dense_lead = if moe_layers.is_empty() { n_layer } else { n_layer - moe_layers.len() };
    let expert_bytes = if moe_layers.is_empty() || n_expert == 0 {
        0
    } else {
        exp_bytes.values().sum::<u64>() / (moe_layers.len() * n_expert) as u64
    };
    let dense_layer_bytes = dense_bytes.values().sum::<u64>() / n_layer.max(1) as u64;
    // KV: plain layout only (head_count_kv x head_dim, f16 K and V) over attention layers.
    let hidden = k("embedding_length").map(|v| v as usize);
    let kv_bytes_per_token = if g.meta.contains_key(&format!("{arch}.attention.kv_lora_rank")) {
        None
    } else {
        let heads = k("attention.head_count");
        let kvh: Option<Vec<u64>> = g.meta_u64_array(&format!("{arch}.attention.head_count_kv")).or_else(|| k("attention.head_count_kv").map(|v| vec![v; n_layer]));
        let hd = k("attention.key_length").or_else(|| match (hidden, heads) {
            (Some(h), Some(n)) if n > 0 => Some(h as u64 / n),
            _ => None,
        });
        match (kvh, hd) {
            (Some(v), Some(hd)) => Some(v.iter().sum::<u64>() * hd * 2 * 2),
            _ => None,
        }
    };
    let name = g.meta_str("general.name").map(|s| s.to_string()).unwrap_or_else(|| path.file_stem().and_then(|s| s.to_str()).unwrap_or("model").to_string());
    let layer_expert_bytes = (0..n_layer).map(|l| exp_bytes.get(&l).copied().unwrap_or(0) / n_expert.max(1) as u64).collect();
    let layer_dense_bytes = (0..n_layer).map(|l| dense_bytes.get(&l).copied().unwrap_or(0)).collect();
    let layer_loop = match (k("loop.start"), k("loop.end"), k("loop.count")) {
        (Some(a), Some(b), Some(c)) if b > a && b as usize <= n_layer => Some((a as usize, b as usize, c as usize)),
        _ => None,
    };
    let n_draft_layer = k("nextn_predict_layers").unwrap_or(0) as usize;
    let a = |key: &str| format!("{arch}.attention.{key}");
    let per_layer = |key: &str| -> Option<Vec<u64>> { g.meta_u64_array(&a(key)).or_else(|| g.meta_u64(&a(key)).map(|v| vec![v; n_layer])) };
    let kv_layers = match (per_layer("head_count_kv"), k("attention.key_length").or(hidden.zip(k("attention.head_count")).map(|(h, n)| h as u64 / n.max(1)))) {
        (Some(heads), Some(kl)) => {
            let vl = k("attention.value_length").unwrap_or(kl);
            let (ks, vs) = (k("attention.key_length_swa").unwrap_or(kl), k("attention.value_length_swa").unwrap_or(vl));
            let every = k("full_attention_interval").unwrap_or(1).max(1) as usize;
            let window = k("attention.sliding_window").unwrap_or(0) as usize;
            let slides = |l: usize| match g.meta.get(&a("sliding_window_pattern")).and_then(|v| v.as_array()).and_then(|v| v.get(l)) {
                Some(lb_gguf::MetaValue::Bool(b)) => *b,
                Some(v) => v.as_u64() == Some(1),
                None => false,
            };
            let one = |l: usize| {
                let sw = slides(l) && window > 0;
                let (kl, vl) = if sw { (ks, vs) } else { (kl, vl) };
                ((l + 1) % every == 0).then(|| (heads.get(l).copied().unwrap_or(0) * (kl + vl) * 2, if sw { window } else { 0 }))
            };
            let loops = layer_loop.map_or(Vec::new(), |(a, b, c): (usize, usize, usize)| (1..c).flat_map(|_| a..b).collect());
            (0..n_layer - n_draft_layer).chain(loops).filter_map(one).filter(|x| x.0 > 0).collect()
        }
        _ => Vec::new(),
    };
    Ok(ModelDesc {
        kv_layers,
        layer_expert_bytes,
        layer_dense_bytes,
        table_bytes,
        token_embd_bytes,
        tied_head: !has_output,
        n_draft_layer,
        layer_loop,
        name,
        arch,
        n_layer,
        n_dense_lead,
        n_expert,
        top_k,
        expert_bytes,
        dense_layer_bytes,
        head_bytes: head,
        total_bytes: total,
        params_dense: p_dense,
        params_expert: p_exp,
        largest_tensor_bytes: largest,
        hidden,
        kv_bytes_per_token,
        type_bytes,
        files: files.iter().map(|f| f.display().to_string()).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_names_expand() {
        let d = std::env::temp_dir().join(format!("lbtune-shards-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        for i in 1..=3 {
            std::fs::write(d.join(format!("M-0000{i}-of-00003.gguf")), b"x").unwrap();
        }
        let v = expand_shards(&d.join("M-00001-of-00003.gguf")).unwrap();
        assert_eq!(v.len(), 3);
        assert!(v[2].ends_with("M-00003-of-00003.gguf"));
        std::fs::remove_dir_all(&d).ok();
        assert_eq!(expand_shards(Path::new("/x/plain.gguf")).unwrap().len(), 1);
    }

    #[test]
    fn iq_block_sizes() {
        assert_eq!(type_info(GgmlType::Other(19)).unwrap().2, 50); // IQ1_S 256 values in 50 B = 1.5625 bpw
        assert_eq!(type_info(GgmlType::Q4_0).unwrap().2, 18);
        assert!(type_info(GgmlType::Other(9999)).is_none());
    }

    fn gstr(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }

    /// A tiny MoE GGUF: 3 layers (layer 0 dense), 4 experts, Q4_0 experts, F32 dense, F16 head.
    #[test]
    fn reads_shapes_from_a_synthetic_gguf() {
        let mut b: Vec<u8> = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        let tensors: Vec<(&str, Vec<u64>, u32)> = vec![
            ("token_embd.weight", vec![64, 10], 1),
            ("blk.0.attn_q.weight", vec![64, 64], 0),
            ("blk.1.attn_q.weight", vec![64, 64], 0),
            ("blk.1.ffn_gate_exps.weight", vec![64, 32, 4], 2),
            ("blk.2.attn_q.weight", vec![64, 64], 0),
            ("blk.2.ffn_gate_exps.weight", vec![64, 32, 4], 2),
        ];
        b.extend((tensors.len() as u64).to_le_bytes());
        let kvs: Vec<(&str, u32, u64)> = vec![("testmoe.block_count", 4, 3), ("testmoe.expert_count", 4, 4), ("testmoe.expert_used_count", 4, 2), ("testmoe.embedding_length", 4, 64), ("testmoe.attention.head_count", 4, 4), ("testmoe.attention.head_count_kv", 4, 2)];
        b.extend(((kvs.len() + 1) as u64).to_le_bytes());
        gstr(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        gstr(&mut b, "testmoe");
        for (k, t, v) in &kvs {
            gstr(&mut b, k);
            b.extend(t.to_le_bytes());
            b.extend((*v as u32).to_le_bytes());
        }
        let mut off = 0u64;
        let mut sizes = Vec::new();
        for (n, d, t) in &tensors {
            let el: u64 = d.iter().product();
            let bytes = match t { 0 => el * 4, 1 => el * 2, _ => el / 32 * 18 };
            gstr(&mut b, n);
            b.extend((d.len() as u32).to_le_bytes());
            for x in d { b.extend(x.to_le_bytes()); }
            b.extend(t.to_le_bytes());
            b.extend(off.to_le_bytes());
            off += bytes.div_ceil(32) * 32;
            sizes.push(bytes);
        }
        while b.len() % 32 != 0 { b.push(0); }
        b.extend(vec![0u8; off as usize]);
        let p = std::env::temp_dir().join(format!("lbtune-synth-{}.gguf", std::process::id()));
        std::fs::write(&p, &b).unwrap();
        let m = from_gguf(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!((m.n_layer, m.n_dense_lead, m.n_expert, m.top_k), (3, 1, 4, 2));
        assert_eq!(m.expert_bytes, 64 * 32 / 32 * 18); // one expert of the gate matrix: 2048 values in Q4_0
        assert_eq!(m.head_bytes, 64 * 10 * 2);
        assert_eq!(m.dense_layer_bytes, 64 * 64 * 4); // one F32 attn_q per layer
        assert_eq!(m.moe_layers(), 2);
        assert_eq!(m.hidden, Some(64));
        assert_eq!(m.kv_bytes_per_token, Some(3 * 2 * 16 * 2 * 2)); // 3 layers x kv_heads 2 x head_dim 16 x K,V x f16
        assert_eq!(m.total_bytes, sizes.iter().sum::<u64>());
    }
}
