//! EmbeddingGemma (GGUF architecture `gemma-embedding`) forward pass in Burn, on a GPU (CUDA or wgpu) or the CPU.
//!
//! A port of `xbox-node/embed-core/src/model.rs` (pure-Rust CPU reference, itself checked against llama.cpp at
//! cosine 0.9999 to 0.99999), step for step: token embedding (Q8_0, read on the host) scaled by sqrt(width); per
//! layer RMS norm -> attention (heads query heads sharing one key/value head, RMS norm on q and k, rotary positions
//! with element i paired with i + d/2, no causal mask, sliding window on 5 of every 6 layers with their own rotary
//! base) -> RMS norm -> residual -> RMS norm -> gated tanh-GELU MLP -> RMS norm -> residual; final RMS norm; mean over
//! tokens; unit length. Weights are dequantized to f32 once at load (the layers are ~100M values, ~0.4 GB).

use burn::tensor::activation::softmax;
use burn::tensor::{Bool, Device, Tensor, TensorData};
use lb_gguf::Gguf;
use std::path::Path;

struct Layer {
    attn_norm: Tensor<1>,
    q: Tensor<2>, // [in, out] (transposed once at load, so x.matmul(w))
    k: Tensor<2>,
    v: Tensor<2>,
    q_norm: Tensor<1>,
    k_norm: Tensor<1>,
    o: Tensor<2>,
    post_attn_norm: Tensor<1>,
    ffn_norm: Tensor<1>,
    gate: Tensor<2>,
    up: Tensor<2>,
    down: Tensor<2>,
    post_ffw_norm: Tensor<1>,
}

pub struct EmbedModel {
    pub dim: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub eps: f32,
    pub rope_base: f32,
    pub swa_rope_base: f32,
    pub swa_pattern: usize,
    pub window: usize,
    pub max_tokens: usize,
    pub vocab: usize,
    emb_q8: Vec<u8>,
    layers: Vec<Layer>,
    out_norm: Tensor<1>,
    pub device: Device,
}

fn t1(v: Vec<f32>, dev: &Device) -> Tensor<1> {
    let n = v.len();
    Tensor::<1>::from_data(TensorData::new(v, [n]), dev)
}

/// A GGUF weight stored out x in (row-major), uploaded as [in, out].
fn wt(g: &Gguf, name: &str, rows: usize, cols: usize, dev: &Device) -> Result<Tensor<2>, String> {
    let info = g.tensor(name).ok_or_else(|| format!("tensor {name} is missing"))?;
    let v = g.tensor_f32(info);
    if v.len() != rows * cols {
        return Err(format!("{name}: {} values, expected {rows} x {cols}", v.len()));
    }
    Ok(Tensor::<2>::from_data(TensorData::new(v, [rows, cols]), dev).transpose())
}

fn vec1(g: &Gguf, name: &str, n: usize, dev: &Device) -> Result<Tensor<1>, String> {
    let info = g.tensor(name).ok_or_else(|| format!("tensor {name} is missing"))?;
    let v = g.tensor_f32(info);
    if v.len() != n {
        return Err(format!("{name}: {} values, expected {n}", v.len()));
    }
    Ok(t1(v, dev))
}

/// x [rows, width] scaled per row to unit RMS, times g [width].
fn rms_norm<const D: usize>(x: Tensor<D>, g: &Tensor<1>, eps: f32) -> Tensor<D> {
    let ms = x.clone().powf_scalar(2.0).mean_dim(D - 1);
    let s = ms.add_scalar(eps).sqrt().recip();
    let gb: Tensor<D> = g.clone().unsqueeze();
    x.mul(s).mul(gb)
}

/// tanh-approximation GELU, the same constants as the reference.
fn gelu(x: Tensor<2>) -> Tensor<2> {
    let inner = x.clone().add(x.clone().powf_scalar(3.0).mul_scalar(0.044715)).mul_scalar(0.797_884_56);
    x.mul_scalar(0.5).mul(inner.tanh().add_scalar(1.0))
}

impl EmbedModel {
    pub fn load(path: &Path, device: &Device) -> Result<EmbedModel, String> {
        let g = Gguf::open(path).map_err(|e| format!("{}: {e:?}", path.display()))?;
        let arch = g.meta_str("general.architecture").unwrap_or("").to_string();
        if arch != "gemma-embedding" {
            return Err(format!("architecture {arch:?} is not supported (gemma-embedding only)"));
        }
        let u = |k: &str| g.meta_u64(&format!("{arch}.{k}")).ok_or_else(|| format!("metadata {arch}.{k} is missing"));
        let f = |k: &str| g.meta_f64(&format!("{arch}.{k}")).ok_or_else(|| format!("metadata {arch}.{k} is missing"));
        let (dim, heads, head_dim, ff, blocks) =
            (u("embedding_length")? as usize, u("attention.head_count")? as usize, u("attention.key_length")? as usize, u("feed_forward_length")? as usize, u("block_count")? as usize);
        if u("attention.head_count_kv")? != 1 || heads * head_dim != dim {
            return Err("only the one-key-head layout (heads x key_length = width) is supported".into());
        }
        if u("pooling_type")? != 1 {
            return Err("only mean pooling is supported".into());
        }
        let emb = g.tensor("token_embd.weight").ok_or("token_embd.weight is missing")?;
        let emb_q8 = g.tensor_bytes(emb).to_vec();
        let vocab = emb_q8.len() / (dim / 32 * 34);
        let mut layers = Vec::with_capacity(blocks);
        for i in 0..blocks {
            let n = |s: &str| format!("blk.{i}.{s}.weight");
            layers.push(Layer {
                attn_norm: vec1(&g, &n("attn_norm"), dim, device)?,
                q: wt(&g, &n("attn_q"), dim, dim, device)?,
                k: wt(&g, &n("attn_k"), head_dim, dim, device)?,
                v: wt(&g, &n("attn_v"), head_dim, dim, device)?,
                q_norm: vec1(&g, &n("attn_q_norm"), head_dim, device)?,
                k_norm: vec1(&g, &n("attn_k_norm"), head_dim, device)?,
                o: wt(&g, &n("attn_output"), dim, dim, device)?,
                post_attn_norm: vec1(&g, &n("post_attention_norm"), dim, device)?,
                ffn_norm: vec1(&g, &n("ffn_norm"), dim, device)?,
                gate: wt(&g, &n("ffn_gate"), ff, dim, device)?,
                up: wt(&g, &n("ffn_up"), ff, dim, device)?,
                down: wt(&g, &n("ffn_down"), dim, ff, device)?,
                post_ffw_norm: vec1(&g, &n("post_ffw_norm"), dim, device)?,
            });
        }
        Ok(EmbedModel {
            dim, heads, head_dim, ff,
            eps: f("attention.layer_norm_rms_epsilon")? as f32,
            rope_base: f("rope.freq_base")? as f32,
            swa_rope_base: 10_000.0,
            swa_pattern: 6,
            window: u("attention.sliding_window")? as usize,
            max_tokens: u("context_length")? as usize,
            vocab,
            emb_q8,
            layers,
            out_norm: vec1(&g, "output_norm.weight", dim, device)?,
            device: device.clone(),
        })
    }

    /// cos and sin tables [n, d/2] for one rotary base.
    fn rope_tables(&self, n: usize, base: f32) -> (Tensor<2>, Tensor<2>) {
        let h = self.head_dim / 2;
        let mut c = Vec::with_capacity(n * h);
        let mut s = Vec::with_capacity(n * h);
        for t in 0..n {
            for i in 0..h {
                let f = base.powf(-2.0 * i as f32 / self.head_dim as f32);
                let (sv, cv) = (t as f32 * f).sin_cos();
                c.push(cv);
                s.push(sv);
            }
        }
        (Tensor::<2>::from_data(TensorData::new(c, [n, h]), &self.device), Tensor::<2>::from_data(TensorData::new(s, [n, h]), &self.device))
    }

    /// x [n, heads, d]: element i with i + d/2, angle t * base^(-2i/d).
    fn rope(x: Tensor<3>, cos: &Tensor<2>, sin: &Tensor<2>) -> Tensor<3> {
        let [n, h, d] = x.dims();
        let half = d / 2;
        let a = x.clone().slice([0..n, 0..h, 0..half]);
        let b = x.slice([0..n, 0..h, half..d]);
        let c: Tensor<3> = cos.clone().reshape([n, 1, half]);
        let s: Tensor<3> = sin.clone().reshape([n, 1, half]);
        let ra = a.clone().mul(c.clone()).sub(b.clone().mul(s.clone()));
        let rb = a.mul(s).add(b.mul(c));
        Tensor::cat(vec![ra, rb], 2)
    }

    /// The unit-length embedding of one token sequence (special tokens included by the caller).
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let n = tokens.len();
        if n == 0 || n > self.max_tokens {
            return Err(format!("{n} tokens: the model takes 1 to {}", self.max_tokens));
        }
        let (d, hd, heads) = (self.dim, self.head_dim, self.heads);
        let row_bytes = d / 32 * 34;
        let mut x0 = vec![0f32; n * d];
        for (r, &t) in tokens.iter().enumerate() {
            if t as usize >= self.vocab {
                return Err(format!("token {t} is outside the vocabulary"));
            }
            let src = &self.emb_q8[t as usize * row_bytes..(t as usize + 1) * row_bytes];
            for (b, blk) in src.chunks_exact(34).enumerate() {
                lb_gguf::types::dequant_q8_0_block(blk, &mut x0[r * d + b * 32..r * d + b * 32 + 32]);
            }
        }
        let scale = (d as f32).sqrt();
        let mut x = Tensor::<2>::from_data(TensorData::new(x0, [n, d]), &self.device).mul_scalar(scale);
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let (gc, gs) = self.rope_tables(n, self.rope_base);
        let (lc, ls) = self.rope_tables(n, self.swa_rope_base);
        // positions farther apart than window/2 are hidden on the sliding-window layers
        let half = self.window / 2;
        let far: Vec<bool> = (0..n * n).map(|k| (k / n).abs_diff(k % n) > half).collect();
        let far = Tensor::<2, Bool>::from_data(TensorData::new(far, [n, n]), &self.device);
        let far3: Tensor<3, Bool> = far.unsqueeze();

        for (li, l) in self.layers.iter().enumerate() {
            let p = self.swa_pattern;
            let local = p > 0 && li % p < p - 1;
            let (cos, sin) = if local { (&lc, &ls) } else { (&gc, &gs) };
            let h = rms_norm(x.clone(), &l.attn_norm, self.eps);
            let q: Tensor<3> = h.clone().matmul(l.q.clone()).reshape([n, heads, hd]);
            let k: Tensor<3> = h.clone().matmul(l.k.clone()).reshape([n, 1, hd]);
            let v: Tensor<2> = h.matmul(l.v.clone());
            let q = Self::rope(rms_norm(q, &l.q_norm, self.eps), cos, sin).mul_scalar(attn_scale);
            let k = Self::rope(rms_norm(k, &l.k_norm, self.eps), cos, sin);
            // scores per head: [heads, n, n] = q [heads, n, hd] x k^T [1, hd, n]
            let qh = q.swap_dims(0, 1);
            let kt: Tensor<3> = k.reshape([1, n, hd]).swap_dims(1, 2);
            let mut sc = qh.matmul(kt);
            if local {
                sc = sc.mask_fill(far3.clone().expand([heads, n, n]), f32::NEG_INFINITY);
            }
            let pr = softmax(sc, 2);
            let vv: Tensor<3> = v.reshape([1, n, hd]);
            let att = pr.matmul(vv).swap_dims(0, 1).reshape([n, d]);
            let a = rms_norm(att.matmul(l.o.clone()), &l.post_attn_norm, self.eps);
            x = x.add(a);
            let h = rms_norm(x.clone(), &l.ffn_norm, self.eps);
            let gate = gelu(h.clone().matmul(l.gate.clone()));
            let up = h.matmul(l.up.clone());
            let m = rms_norm(gate.mul(up).matmul(l.down.clone()), &l.post_ffw_norm, self.eps);
            x = x.add(m);
        }
        let x = rms_norm(x, &self.out_norm, self.eps);
        let pooled = x.sum_dim(0);
        let norm = pooled.clone().powf_scalar(2.0).sum().sqrt();
        let out = pooled.div(norm.unsqueeze());
        out.into_data().to_vec::<f32>().map_err(|e| format!("read back: {e:?}"))
    }

    /// Unit-length embeddings of several token sequences at once. Sequences are padded to a multiple of `bucket`
    /// tokens (few distinct shapes, so the GPU kernels are compiled once per shape and reused). Padded positions are
    /// hidden as attention keys and left out of the mean; a padded position is never left with every key hidden
    /// (the window mask applies to real positions only), so no 0 x NaN can reach a real token.
    pub fn embed_batch(&self, seqs: &[Vec<u32>], bucket: usize) -> Result<Vec<Vec<f32>>, String> {
        let b = seqs.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        let longest = seqs.iter().map(|s| s.len()).max().unwrap_or(0);
        if seqs.iter().any(|s| s.is_empty()) || longest > self.max_tokens {
            return Err(format!("each sequence needs 1 to {} tokens", self.max_tokens));
        }
        let l = longest.div_ceil(bucket.max(1)) * bucket.max(1);
        let l = l.min(self.max_tokens.max(longest));
        let (d, hd, heads) = (self.dim, self.head_dim, self.heads);
        let row_bytes = d / 32 * 34;
        let mut x0 = vec![0f32; b * l * d];
        let mut valid = vec![0f32; b * l];
        for (bi, s) in seqs.iter().enumerate() {
            for (r, &t) in s.iter().enumerate() {
                if t as usize >= self.vocab {
                    return Err(format!("token {t} is outside the vocabulary"));
                }
                let src = &self.emb_q8[t as usize * row_bytes..(t as usize + 1) * row_bytes];
                let off = (bi * l + r) * d;
                for (k, blk) in src.chunks_exact(34).enumerate() {
                    lb_gguf::types::dequant_q8_0_block(blk, &mut x0[off + k * 32..off + k * 32 + 32]);
                }
                valid[bi * l + r] = 1.0;
            }
        }
        let half = self.window / 2;
        // masks [b, 1, l, l]: true = hidden. Global: padded keys. Local: also keys beyond the window, for real queries.
        let (mut mg, mut ml) = (vec![false; b * l * l], vec![false; b * l * l]);
        for (bi, s) in seqs.iter().enumerate() {
            let n = s.len();
            for i in 0..l {
                for j in 0..l {
                    let k = (bi * l + i) * l + j;
                    let pad_key = j >= n;
                    mg[k] = pad_key;
                    ml[k] = pad_key || (i < n && i.abs_diff(j) > half);
                }
            }
        }
        let mg = Tensor::<4, Bool>::from_data(TensorData::new(mg, [b, 1, l, l]), &self.device).expand([b, heads, l, l]);
        let ml = Tensor::<4, Bool>::from_data(TensorData::new(ml, [b, 1, l, l]), &self.device).expand([b, heads, l, l]);
        let mut x = Tensor::<2>::from_data(TensorData::new(x0, [b * l, d]), &self.device).mul_scalar((d as f32).sqrt());
        let attn_scale = 1.0 / (hd as f32).sqrt();
        let (gc, gs) = self.rope_tables(l, self.rope_base);
        let (lc, ls) = self.rope_tables(l, self.swa_rope_base);
        let rope4 = |x: Tensor<4>, c: &Tensor<2>, s: &Tensor<2>| -> Tensor<4> {
            let [bb, ll, hh, dd] = x.dims();
            let h2 = dd / 2;
            let a = x.clone().slice([0..bb, 0..ll, 0..hh, 0..h2]);
            let z = x.slice([0..bb, 0..ll, 0..hh, h2..dd]);
            let c: Tensor<4> = c.clone().reshape([1, ll, 1, h2]);
            let s: Tensor<4> = s.clone().reshape([1, ll, 1, h2]);
            let ra = a.clone().mul(c.clone()).sub(z.clone().mul(s.clone()));
            let rb = a.mul(s).add(z.mul(c));
            Tensor::cat(vec![ra, rb], 3)
        };
        for (li, ly) in self.layers.iter().enumerate() {
            let p = self.swa_pattern;
            let local = p > 0 && li % p < p - 1;
            let (cos, sin, mask) = if local { (&lc, &ls, &ml) } else { (&gc, &gs, &mg) };
            let h = rms_norm(x.clone(), &ly.attn_norm, self.eps);
            let q: Tensor<4> = h.clone().matmul(ly.q.clone()).reshape([b, l, heads, hd]);
            let k: Tensor<4> = h.clone().matmul(ly.k.clone()).reshape([b, l, 1, hd]);
            let v: Tensor<4> = h.matmul(ly.v.clone()).reshape([b, 1, l, hd]);
            let q = rope4(rms_norm(q, &ly.q_norm, self.eps), cos, sin).mul_scalar(attn_scale).swap_dims(1, 2); // [b, heads, l, hd]
            let k = rope4(rms_norm(k, &ly.k_norm, self.eps), cos, sin).swap_dims(1, 2).swap_dims(2, 3); // [b, 1, hd, l]
            let sc = q.matmul(k.expand([b, heads, hd, l])).mask_fill(mask.clone(), f32::NEG_INFINITY);
            let pr = softmax(sc, 3);
            let att = pr.matmul(v.expand([b, heads, l, hd])).swap_dims(1, 2).reshape([b * l, d]);
            x = x.add(rms_norm(att.matmul(ly.o.clone()), &ly.post_attn_norm, self.eps));
            let h = rms_norm(x.clone(), &ly.ffn_norm, self.eps);
            let gate = gelu(h.clone().matmul(ly.gate.clone()));
            let up = h.matmul(ly.up.clone());
            x = x.add(rms_norm(gate.mul(up).matmul(ly.down.clone()), &ly.post_ffw_norm, self.eps));
        }
        let x: Tensor<3> = rms_norm(x, &self.out_norm, self.eps).reshape([b, l, d]);
        let vm: Tensor<3> = Tensor::<2>::from_data(TensorData::new(valid, [b, l]), &self.device).reshape([b, l, 1]);
        let pooled: Tensor<2> = x.mul(vm).sum_dim(1).reshape([b, d]);
        let norm = pooled.clone().powf_scalar(2.0).sum_dim(1).sqrt();
        let out = pooled.div(norm);
        let flat = out.into_data().to_vec::<f32>().map_err(|e| format!("read back: {e:?}"))?;
        Ok(flat.chunks_exact(d).map(|c| c.to_vec()).collect())
    }
}
