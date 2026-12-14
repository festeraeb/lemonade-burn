//! A diffusion transformer (DiT-XL/2, the `diffusers` `DiTTransformer2DModel` layout) on Burn 0.22.
//!
//! In Burn 0.22 a tensor's device says which runtime it runs on, so the same code and the same
//! binary run on CUDA, Vulkan (wgpu), ROCm or the CPU, and one model can sit across cards of
//! different makers. Weights are kept as a standing copy in host memory ([`HostBlock`]); putting
//! a block on a card copies from that, and taking it off only drops the card's copy.
//!
//! The reference answer is PyTorch's (`ref/make_ref.py` in the work folder); `lb-dit --check`
//! compares against it.

use anyhow::{anyhow, Context, Result};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Device, Tensor, TensorData};
use std::collections::HashMap;

pub mod atlas;

/// Every tensor of a safetensors file as f32, by name.
pub struct Weights {
    pub map: HashMap<String, (Vec<usize>, Vec<f32>)>,
}

impl Weights {
    /// One or more safetensors files, comma separated (later files add names).
    pub fn open(paths: &str) -> Result<Self> {
        let mut map = HashMap::new();
        for path in paths.split(',') {
            let f = std::fs::File::open(path).with_context(|| format!("open {path}"))?;
            let mm = unsafe { memmap2::Mmap::map(&f)? };
            let st = safetensors::SafeTensors::deserialize(&mm)?;
            for (name, v) in st.tensors() {
                if v.dtype() != safetensors::Dtype::F32 {
                    continue;
                }
                let d: Vec<f32> = v.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                map.insert(name.to_string(), (v.shape().to_vec(), d));
            }
        }
        Ok(Self { map })
    }
    pub fn get(&self, name: &str) -> Result<&(Vec<usize>, Vec<f32>)> {
        self.map.get(name).ok_or_else(|| anyhow!("weights: no tensor named {name}"))
    }
}

/// A linear layer in host memory, weight already transposed to `[in, out]`.
#[derive(Clone)]
pub struct HostLin {
    pub n_in: usize,
    pub n_out: usize,
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl HostLin {
    fn load(ws: &Weights, prefix: &str) -> Result<Self> {
        let (ws_shape, w) = ws.get(&format!("{prefix}.weight"))?;
        let (_, b) = ws.get(&format!("{prefix}.bias"))?;
        let n_out = ws_shape[0];
        let n_in: usize = ws_shape[1..].iter().product();
        let mut t = vec![0f32; n_in * n_out];
        for o in 0..n_out {
            for i in 0..n_in {
                t[i * n_out + o] = w[o * n_in + i];
            }
        }
        Ok(Self { n_in, n_out, w: t, b: b.clone() })
    }
    pub fn bytes(&self) -> usize {
        (self.w.len() + self.b.len()) * 4
    }
    pub(crate) fn put(&self, dev: &Device) -> Lin {
        Lin {
            w: Tensor::<2>::from_data(TensorData::new(self.w.clone(), [self.n_in, self.n_out]), dev),
            b: Tensor::<1>::from_data(TensorData::new(self.b.clone(), [self.n_out]), dev),
        }
    }
}

/// A linear layer on a device.
pub struct Lin {
    w: Tensor<2>,
    b: Tensor<1>,
}

impl Lin {
    pub(crate) fn f2(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.w.clone()) + self.b.clone().unsqueeze::<2>()
    }
    pub(crate) fn f3(&self, x: Tensor<3>) -> Tensor<3> {
        x.matmul(self.w.clone().unsqueeze::<3>()) + self.b.clone().unsqueeze::<3>()
    }
}

/// The per-step condition, built on the host: sinusoidal time features and the class row.
pub struct Cond {
    /// `[batch, 256]`
    pub tfreq: Vec<f32>,
    pub labels: Vec<usize>,
    pub batch: usize,
}

impl Cond {
    pub fn new(timesteps: &[f32], labels: &[usize]) -> Self {
        // diffusers get_timestep_embedding(256, flip_sin_to_cos=True, downscale_freq_shift=1)
        let half = 128usize;
        let mut tfreq = Vec::with_capacity(timesteps.len() * 256);
        for &t in timesteps {
            let f: Vec<f32> = (0..half).map(|i| t * (-(10000f32.ln()) * i as f32 / (half as f32 - 1.0)).exp()).collect();
            tfreq.extend(f.iter().map(|a| a.cos()));
            tfreq.extend(f.iter().map(|a| a.sin()));
        }
        Self { tfreq, labels: labels.to_vec(), batch: timesteps.len() }
    }
}

/// The time and class embedder that each block (and the output layer) owns.
#[derive(Clone)]
pub struct HostEmb {
    t1: HostLin,
    t2: HostLin,
    table: Vec<f32>,
    dim: usize,
}

impl HostEmb {
    fn load(ws: &Weights, prefix: &str) -> Result<Self> {
        let (s, table) = ws.get(&format!("{prefix}.class_embedder.embedding_table.weight"))?;
        Ok(Self {
            t1: HostLin::load(ws, &format!("{prefix}.timestep_embedder.linear_1"))?,
            t2: HostLin::load(ws, &format!("{prefix}.timestep_embedder.linear_2"))?,
            table: table.clone(),
            dim: s[1],
        })
    }
    fn put(&self, dev: &Device) -> Emb {
        Emb { t1: self.t1.put(dev), t2: self.t2.put(dev), host: self.clone() }
    }
}

pub struct Emb {
    t1: Lin,
    t2: Lin,
    host: HostEmb,
}

impl Emb {
    /// `[batch, dim]`: time embedding plus the class row.
    fn fwd(&self, c: &Cond, dev: &Device) -> Tensor<2> {
        let d = self.host.dim;
        let tf = Tensor::<2>::from_data(TensorData::new(c.tfreq.clone(), [c.batch, 256]), dev);
        let mut rows = Vec::with_capacity(c.batch * d);
        for &l in &c.labels {
            rows.extend_from_slice(&self.host.table[l * d..(l + 1) * d]);
        }
        let y = Tensor::<2>::from_data(TensorData::new(rows, [c.batch, d]), dev);
        self.t2.f2(silu(self.t1.f2(tf))) + y
    }
}

/// One transformer block's weights in host memory: the standing copy.
#[derive(Clone)]
pub struct HostBlock {
    emb: HostEmb,
    ada: HostLin,
    q: HostLin,
    k: HostLin,
    v: HostLin,
    o: HostLin,
    f1: HostLin,
    f2: HostLin,
    pub heads: usize,
}

impl HostBlock {
    pub fn load(ws: &Weights, i: usize, heads: usize) -> Result<Self> {
        let p = format!("transformer_blocks.{i}");
        Ok(Self {
            emb: HostEmb::load(ws, &format!("{p}.norm1.emb"))?,
            ada: HostLin::load(ws, &format!("{p}.norm1.linear"))?,
            q: HostLin::load(ws, &format!("{p}.attn1.to_q"))?,
            k: HostLin::load(ws, &format!("{p}.attn1.to_k"))?,
            v: HostLin::load(ws, &format!("{p}.attn1.to_v"))?,
            o: HostLin::load(ws, &format!("{p}.attn1.to_out.0"))?,
            f1: HostLin::load(ws, &format!("{p}.ff.net.0.proj"))?,
            f2: HostLin::load(ws, &format!("{p}.ff.net.2"))?,
            heads,
        })
    }
    /// Bytes this block takes on a card (the class table stays on the host).
    pub fn bytes(&self) -> usize {
        [&self.emb.t1, &self.emb.t2, &self.ada, &self.q, &self.k, &self.v, &self.o, &self.f1, &self.f2].iter().map(|l| l.bytes()).sum()
    }
    /// Copy the block onto a device. Dropping the result frees the card's copy.
    pub fn put(&self, dev: &Device) -> Block {
        Block {
            emb: self.emb.put(dev),
            ada: self.ada.put(dev),
            q: self.q.put(dev),
            k: self.k.put(dev),
            v: self.v.put(dev),
            o: self.o.put(dev),
            f1: self.f1.put(dev),
            f2: self.f2.put(dev),
            heads: self.heads,
            dev: dev.clone(),
        }
    }
}

pub struct Block {
    emb: Emb,
    ada: Lin,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    f1: Lin,
    f2: Lin,
    heads: usize,
    pub dev: Device,
}

pub(crate) fn layer_norm(x: Tensor<3>, eps: f32) -> Tensor<3> {
    let mean = x.clone().mean_dim(2);
    let c = x - mean;
    let var = (c.clone() * c.clone()).mean_dim(2);
    c / (var + eps).sqrt()
}

pub(crate) fn gelu_tanh(x: Tensor<3>) -> Tensor<3> {
    // 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))
    let x3 = x.clone() * x.clone() * x.clone();
    let inner = (x.clone() + x3 * 0.044715) * 0.797_884_56;
    x * (inner.tanh() + 1.0) * 0.5
}

/// Columns `[k*d, (k+1)*d)` of `[batch, n*d]`, as `[batch, 1, d]`.
pub(crate) fn part(e: &Tensor<2>, k: usize, d: usize) -> Tensor<3> {
    let b = e.dims()[0];
    e.clone().slice([0..b, k * d..(k + 1) * d]).unsqueeze_dim::<3>(1)
}

impl Block {
    /// `h` is `[batch, tokens, dim]` and may arrive from another device.
    pub fn fwd(&self, h: Tensor<3>, c: &Cond) -> Tensor<3> {
        let h = hop(h, &self.dev);
        let [b, n, d] = h.dims();
        let e = self.ada.f2(silu(self.emb.fwd(c, &self.dev)));
        let (shift_msa, scale_msa, gate_msa) = (part(&e, 0, d), part(&e, 1, d), part(&e, 2, d));
        let (shift_mlp, scale_mlp, gate_mlp) = (part(&e, 3, d), part(&e, 4, d), part(&e, 5, d));

        let x = layer_norm(h.clone(), 1e-6) * (scale_msa + 1.0) + shift_msa;
        let (hd, dh) = (self.heads, d / self.heads);
        let split = |t: Tensor<3>| t.reshape([b, n, hd, dh]).swap_dims(1, 2);
        let (q, k, v) = (split(self.q.f3(x.clone())), split(self.k.f3(x.clone())), split(self.v.f3(x)));
        let att = softmax(q.matmul(k.swap_dims(2, 3)) * (1.0 / (dh as f32).sqrt()), 3);
        let a = att.matmul(v).swap_dims(1, 2).reshape([b, n, d]);
        let h = h + gate_msa * self.o.f3(a);

        let x = layer_norm(h.clone(), 1e-5) * (scale_mlp + 1.0) + shift_mlp;
        h + gate_mlp * self.f2.f3(gelu_tanh(self.f1.f3(x)))
    }
}

/// Everything that is not a block: patch embedding in, projection out. Small; lives on one device.
pub struct Ends {
    patch: Lin,
    pos: Tensor<3>,
    emb: Emb,
    p1: Lin,
    p2: Lin,
    pub dev: Device,
    pub dim: usize,
    pub patch_size: usize,
    pub out_ch: usize,
}

impl Ends {
    pub fn load(ws: &Weights, dev: &Device) -> Result<Self> {
        let patch = HostLin::load(ws, "pos_embed.proj")?;
        let (ps, pos) = ws.get("pos_embed.pos_embed")?;
        let p2 = HostLin::load(ws, "proj_out_2")?;
        let dim = patch.n_out;
        let (wshape, _) = ws.get("pos_embed.proj.weight")?;
        let patch_size = wshape[2];
        Ok(Self {
            pos: Tensor::<3>::from_data(TensorData::new(pos.clone(), [ps[0], ps[1], ps[2]]), dev),
            emb: HostEmb::load(ws, "transformer_blocks.0.norm1.emb")?.put(dev),
            p1: HostLin::load(ws, "proj_out_1")?.put(dev),
            out_ch: p2.n_out / (patch_size * patch_size),
            p2: p2.put(dev),
            patch: patch.put(dev),
            dev: dev.clone(),
            dim,
            patch_size,
        })
    }

    /// Latent `[batch, ch, h, w]` to tokens `[batch, (h/p)(w/p), dim]`.
    pub fn tokens(&self, x: Tensor<4>) -> Tensor<3> {
        let [b, c, h, w] = x.dims();
        let p = self.patch_size;
        let (gh, gw) = (h / p, w / p);
        let t = hop(x, &self.dev).reshape([b, c, gh, p, gw, p]).permute([0, 2, 4, 1, 3, 5]).reshape([b, gh * gw, c * p * p]);
        self.patch.f3(t) + self.pos.clone()
    }

    /// Tokens back to `[batch, out_ch, h, w]`.
    pub fn finish(&self, h: Tensor<3>, c: &Cond) -> Tensor<4> {
        let h = hop(h, &self.dev);
        let [b, n, d] = h.dims();
        let e = self.p1.f2(silu(self.emb.fwd(c, &self.dev)));
        let (shift, scale) = (part(&e, 0, d), part(&e, 1, d));
        let y = self.p2.f3(layer_norm(h, 1e-6) * (scale + 1.0) + shift);
        let g = (n as f64).sqrt() as usize;
        let (p, oc) = (self.patch_size, self.out_ch);
        // "nhwpqc->nchpwq"
        y.reshape([b, g, g, p, p, oc]).permute([0, 5, 1, 3, 2, 4]).reshape([b, oc, g * p, g * p])
    }
}

/// `cuda:0`, `vulkan:1`, `rocm:0`, `cpu`: the runtime is part of the device.
pub fn device(spec: &str) -> Result<Device> {
    let (kind, idx) = match spec.split_once(':') {
        Some((k, i)) => (k, i.parse::<usize>().with_context(|| format!("device index in {spec}"))?),
        None => (spec, 0),
    };
    let _ = idx;
    match kind {
        #[cfg(feature = "cuda")]
        "cuda" => Ok(Device::cuda(idx)),
        #[cfg(feature = "rocm")]
        "rocm" => Ok(Device::rocm(idx)),
        #[cfg(feature = "vulkan")]
        "vulkan" => Ok(Device::vulkan(burn::tensor::DeviceKind::DiscreteGpu(idx))),
        #[cfg(feature = "cpu")]
        "cpu" => Ok(Device::flex()),
        other => Err(anyhow!("device kind '{other}' is not built into this binary (kinds: cuda, rocm, vulkan, cpu; see Cargo features)")),
    }
}

/// Move a tensor to `dev`. A tensor already there is returned as it is.
///
/// The default route is through host memory (read back, upload). It works between any two
/// devices, of any runtime. `LB_HOP=direct` uses Burn's own `to_device` instead: on
/// cubecl-cuda 0.11.2 that is NCCL send/recv between two CUDA cards, and on t440 (two P100s,
/// 2026-12-12) it never returned: the receiving side stayed in NCCL's socket accept.
pub fn hop<const D: usize>(t: Tensor<D>, dev: &Device) -> Tensor<D> {
    if t.device() == *dev {
        return t;
    }
    if std::env::var("LB_HOP").as_deref() == Ok("direct") {
        return t.to_device(dev);
    }
    Tensor::<D>::from_data(t.into_data(), dev)
}

pub fn to_vec<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.into_data().to_vec::<f32>().map_err(|e| anyhow!("read back: {e:?}"))
}
