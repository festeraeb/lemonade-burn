//! The block stack of NVIDIA Atlas's latent DiT (`SInterpolantLatentDiT.blocks`, earth2studio 1.0):
//! adaLN-Zero blocks with one fused `qkv` projection and a shared time embedding `c`.
//!
//! Only the blocks are here: they hold nearly all of the 2.5B parameters. The patch embedders,
//! the time embedder and the final layer stay with the caller for now. Weights are read block by
//! block straight from the memory-mapped file, so host memory holds one copy (the standing copy).
use crate::{gelu_tanh, hop, layer_norm, part, HostLin, Lin};
use anyhow::{anyhow, Result};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::{Device, Tensor};

/// A safetensors file, memory-mapped; tensors are converted one at a time.
pub struct Mapped {
    mm: memmap2::Mmap,
}

impl Mapped {
    pub fn open(path: &str) -> Result<Self> {
        let f = std::fs::File::open(path)?;
        Ok(Self { mm: unsafe { memmap2::Mmap::map(&f)? } })
    }
    pub fn tensor(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let st = safetensors::SafeTensors::deserialize(&self.mm)?;
        let v = st.tensor(name).map_err(|_| anyhow!("no tensor named {name}"))?;
        if v.dtype() != safetensors::Dtype::F32 {
            return Err(anyhow!("{name} is not f32"));
        }
        Ok((v.shape().to_vec(), v.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()))
    }
    /// A linear layer, weight transposed to `[in, out]` while it is read.
    pub fn lin(&self, prefix: &str) -> Result<HostLin> {
        let st = safetensors::SafeTensors::deserialize(&self.mm)?;
        let w = st.tensor(&format!("{prefix}.weight")).map_err(|_| anyhow!("no tensor named {prefix}.weight"))?;
        let (n_out, n_in) = (w.shape()[0], w.shape()[1]);
        let d = w.data();
        let mut t = vec![0f32; n_in * n_out];
        for o in 0..n_out {
            let row = &d[o * n_in * 4..(o + 1) * n_in * 4];
            for (i, b) in row.chunks_exact(4).enumerate() {
                t[i * n_out + o] = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        let (_, b) = self.tensor(&format!("{prefix}.bias"))?;
        Ok(HostLin { n_in, n_out, w: t, b })
    }
}

/// One block's weights in host memory.
pub struct HostAtlasBlock {
    ada: HostLin,
    qkv: HostLin,
    proj: HostLin,
    fc1: HostLin,
    fc2: HostLin,
    pub heads: usize,
}

impl HostAtlasBlock {
    pub fn load(m: &Mapped, i: usize, heads: usize) -> Result<Self> {
        let p = format!("blocks.{i}");
        Ok(Self {
            ada: m.lin(&format!("{p}.adaLN_modulation.1"))?,
            qkv: m.lin(&format!("{p}.attn.qkv"))?,
            proj: m.lin(&format!("{p}.attn.proj"))?,
            fc1: m.lin(&format!("{p}.mlp.fc1"))?,
            fc2: m.lin(&format!("{p}.mlp.fc2"))?,
            heads,
        })
    }
    pub fn bytes(&self) -> usize {
        self.ada.bytes() + self.qkv.bytes() + self.proj.bytes() + self.fc1.bytes() + self.fc2.bytes()
    }
    pub fn put(&self, dev: &Device) -> AtlasBlock {
        AtlasBlock {
            ada: self.ada.put(dev),
            qkv: self.qkv.put(dev),
            proj: self.proj.put(dev),
            fc1: self.fc1.put(dev),
            fc2: self.fc2.put(dev),
            heads: self.heads,
            dev: dev.clone(),
        }
    }
}

pub struct AtlasBlock {
    ada: Lin,
    qkv: Lin,
    proj: Lin,
    fc1: Lin,
    fc2: Lin,
    heads: usize,
    pub dev: Device,
}

impl AtlasBlock {
    /// `h` is `[batch, tokens, dim]`, `c` is the time embedding `[batch, dim]`; both may arrive
    /// from another device.
    pub fn fwd(&self, h: Tensor<3>, c: &Tensor<2>) -> Tensor<3> {
        let h = hop(h, &self.dev);
        let c = hop(c.clone(), &self.dev);
        let [b, n, d] = h.dims();
        let e = self.ada.f2(silu(c));
        let (shift_msa, scale_msa, gate_msa) = (part(&e, 0, d), part(&e, 1, d), part(&e, 2, d));
        let (shift_mlp, scale_mlp, gate_mlp) = (part(&e, 3, d), part(&e, 4, d), part(&e, 5, d));

        let x = layer_norm(h.clone(), 1e-6) * (scale_msa + 1.0) + shift_msa;
        let (hd, dh) = (self.heads, d / self.heads);
        // qkv is one projection to 3*dim, laid out [q | k | v], each split into heads
        let qkv = self.qkv.f3(x).reshape([b, n, 3, hd, dh]);
        let scale = 1.0 / (dh as f32).sqrt();
        // The attention table is heads x tokens x tokens floats. Atlas has about ten thousand tokens,
        // so all heads at once is several GB (PyTorch asked for 5.78 GB here and ran out on a P100).
        // Above LB_ATTN_MB (default 1024) the heads are done one at a time.
        let budget = std::env::var("LB_ATTN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1024) * 1024 * 1024;
        let a = if b * hd * n * n * 4 <= budget {
            let pick = |j: usize| qkv.clone().slice([0..b, 0..n, j..j + 1, 0..hd, 0..dh]).reshape([b, n, hd, dh]).swap_dims(1, 2);
            let (q, k, v) = (pick(0), pick(1), pick(2));
            let att = softmax(q.matmul(k.swap_dims(2, 3)) * scale, 3);
            att.matmul(v).swap_dims(1, 2).reshape([b, n, d])
        } else {
            let one = |j: usize, hh: usize| qkv.clone().slice([0..b, 0..n, j..j + 1, hh..hh + 1, 0..dh]).reshape([b, n, dh]);
            let outs: Vec<Tensor<3>> = (0..hd)
                .map(|hh| {
                    let att = softmax(one(0, hh).matmul(one(1, hh).swap_dims(1, 2)) * scale, 2);
                    att.matmul(one(2, hh))
                })
                .collect();
            Tensor::cat(outs, 2)
        };
        let h = h + gate_msa * self.proj.f3(a);

        let x = layer_norm(h.clone(), 1e-6) * (scale_mlp + 1.0) + shift_mlp;
        h + gate_mlp * self.fc2.f3(gelu_tanh(self.fc1.f3(x)))
    }
}
