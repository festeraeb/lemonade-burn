//! The picture part of a GGUF `mmproj` file in Burn: two forms of it.
//!
//! `qwen3vl_merger` (what llama.cpp builds in `tools/mtmd/models/qwen3vl.cpp`): patches of 16 x 16 pixels, in groups of 2 x 2 that become one
//! token at the end; the learned position table stretched over the picture (bilinear, corners on corners); blocks of layer norm, attention of
//! every patch to every patch with a rotation by row and column, layer norm, GELU feed-forward; a last norm; the four patches of a group side
//! by side through two layers into the width of the language model.
//!
//! `pixtral` (`tools/mtmd/models/pixtral.cpp`; NemoChonk-Nano): patches of 14 x 14, no position table, a norm before the first block; RMS norms
//! and no biases; the rotation counts its row and column frequencies in turn; a gated SiLU feed-forward; at the end an RMS norm, the four patches
//! of a group value by value beside each other through a merging matrix, then two layers. The file also has the vector of the token that ends
//! a row of the picture: a picture of `ny` rows has `ny - 1` of them among its cells ([`Form::cells`]).
//!
//! The computing is in f32; the weights stay in the file's half precision on the card and are widened a block at a time. The GELU is the tanh
//! form everywhere, also between the last two layers, as in llama.cpp (the Hugging Face code has the erf form at that one place).

use crate::pic::{Prepared, SizeRule};
use burn::tensor::activation::{sigmoid, softmax};
use burn::tensor::{DType, Device, FloatDType, Tensor, TensorData};
use lb_gguf::reader::Gguf;
use lb_gguf::types::GgmlType;
use rayon::prelude::*;
use std::path::Path;

/// Knobs of a tower.
#[derive(Clone, Debug)]
pub struct TowerOpts {
    /// Keep the weights on the device between pictures. Without it every block comes from the (memory-mapped) file when it is needed and
    /// leaves the device again: a picture takes longer and the card is given back.
    pub keep: bool,
    /// Room for the attention scores of one step, in bytes; the patches ask in portions that fit.
    pub score_bytes: usize,
    pub min_pixels: Option<usize>,
    pub max_pixels: Option<usize>,
    /// Compute in double precision: a yardstick for the rounding of the usual f32 (and of others' f32), processors only.
    pub double: bool,
    /// Round the pixels to half precision before the patch layer, as llama.cpp's `ggml_conv_2d` does: only for comparing with it.
    pub half_pixels: bool,
}

impl Default for TowerOpts {
    fn default() -> Self {
        Self { keep: true, score_bytes: 256 << 20, min_pixels: None, max_pixels: None, double: false, half_pixels: false }
    }
}

/// A weight `[out][in]` as the file has it.
struct Mat(Tensor<2>);

type Lin = (Mat, Option<Tensor<1>>);
type Norm = (Tensor<1>, Option<Tensor<1>>);

struct Block {
    ln1: Norm,
    /// query, key and value in one matrix, or one each
    qkv: Vec<Lin>,
    out: Lin,
    ln2: Norm,
    gate: Option<Lin>,
    up: Lin,
    down: Lin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Qwen3Vl,
    Pixtral,
}

impl Form {
    /// The cells of the language model a picture of `nx` x `ny` tokens takes: with the ends of its rows, where the form has them.
    pub fn cells(self, nx: usize, ny: usize) -> usize {
        nx * ny + if self == Form::Pixtral { ny - 1 } else { 0 }
    }
}

pub struct Tower {
    g: Gguf,
    dev: Device,
    opts: TowerOpts,
    pub form: Form,
    /// width, heads, blocks, patch side, output width
    pub width: usize,
    pub heads: usize,
    pub n_blocks: usize,
    pub patch: usize,
    pub out_dim: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
    /// the learned positions, `[side][side][width]` (none: empty)
    pos: Vec<f32>,
    side: usize,
    rule: SizeRule,
    kept: Option<Vec<Block>>,
}

const MERGE: usize = 2;

fn gelu(x: Tensor<2>) -> Tensor<2> {
    let dev = x.device();
    if dev == Device::flex() && x.dtype() == DType::F32 {
        // Burn's processor backend takes `tanh` on one thread
        let shape = x.dims();
        let mut v = x.into_data().try_to_vec::<f32>().expect("f32 values");
        v.par_chunks_mut(4096).for_each(|c| c.iter_mut().for_each(|x| *x = 0.5 * *x * (1.0 + (0.797_884_56 * *x * (1.0 + 0.044715 * *x * *x)).tanh())));
        return Tensor::from_data(TensorData::new(v, shape), &dev);
    }
    let inner = (x.clone().mul(x.clone()).mul_scalar(0.044715).add_scalar(1.0)).mul(x.clone()).mul_scalar(0.797_884_56);
    x.mul_scalar(0.5).mul(inner.tanh().add_scalar(1.0))
}

/// `out[b, i, r] = sum_c x[b, i, c] w[b, r, c]`; on a card with our own kernel (`LB_VISION_GEMM=burn`: with Burn's).
fn products(x: Tensor<3>, w: Tensor<3>) -> Tensor<3> {
    #[cfg(feature = "card")]
    if x.device() != Device::flex() && x.dtype() == DType::F32 && std::env::var("LB_VISION_GEMM").as_deref() != Ok("burn") {
        return crate::card::row_products(x, w);
    }
    let to: FloatDType = x.dtype().into();
    x.matmul(w.cast(to).swap_dims(1, 2))
}

fn linear(x: Tensor<2>, (w, b): &Lin) -> Tensor<2> {
    let y: Tensor<2> = products(x.unsqueeze(), w.0.clone().unsqueeze()).squeeze_dim(0);
    match b {
        Some(b) => y.add(b.clone().unsqueeze()),
        None => y,
    }
}

impl Tower {
    /// Reads the file's header and checks that it is a tower this code computes. `dev` is where it runs.
    pub fn open(path: &Path, dev: Device, opts: TowerOpts) -> Result<Tower, String> {
        let g = Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let bad = |m: String| format!("{}: {m}", path.display());
        if g.meta_str("general.architecture") != Some("clip") {
            return Err(bad("not a picture part (architecture clip is expected)".into()));
        }
        let proj = g.meta_str("clip.vision.projector_type").or(g.meta_str("clip.projector_type")).unwrap_or("").to_string();
        let form = match proj.as_str() {
            "qwen3vl_merger" => Form::Qwen3Vl,
            "pixtral" => Form::Pixtral,
            _ => return Err(bad(format!("projector {proj:?} is not supported (qwen3vl_merger and pixtral are)"))),
        };
        let u = |k: &str| g.meta_u64(&format!("clip.vision.{k}")).map(|v| v as usize).ok_or_else(|| bad(format!("clip.vision.{k} is missing")));
        let (width, heads, n_blocks, patch) = (u("embedding_length")?, u("attention.head_count")?, u("block_count")?, u("patch_size")?);
        let eps = g.meta_f64("clip.vision.attention.layer_norm_epsilon").ok_or_else(|| bad("the layer norm's epsilon is missing".into()))? as f32;
        if u("spatial_merge_size").unwrap_or(MERGE) != MERGE {
            return Err(bad("only a merge of 2 x 2 patches is supported".into()));
        }
        let deep = g.meta.get("clip.vision.is_deepstack_layers").and_then(|v| v.as_array().map(|a| a.iter().any(|v| v.as_u64() == Some(1) || format!("{v:?}").contains("true"))));
        if deep == Some(true) || g.tensors.iter().any(|t| t.name.contains("deepstack")) {
            return Err(bad("towers with deepstack layers are not supported".into()));
        }
        let three = |k: &str| -> Result<[f32; 3], String> {
            let a = g.meta.get(&format!("clip.vision.{k}")).and_then(|v| v.as_array().map(|a| a.iter().filter_map(|v| v.as_f64()).map(|v| v as f32).collect::<Vec<_>>()));
            a.and_then(|a| a.try_into().ok()).ok_or_else(|| bad(format!("clip.vision.{k} is missing")))
        };
        let (mean, std) = (three("image_mean")?, three("image_std")?);
        let dims = |n: &str| g.tensor(n).map(|t| t.dims.clone()).ok_or_else(|| bad(format!("tensor {n} is missing")));
        if width % heads != 0 || (width / heads) % 4 != 0 {
            return Err(bad(format!("unexpected shapes: width {width}, heads {heads}")));
        }
        let patches: &[&str] = if form == Form::Qwen3Vl { &["v.patch_embd.weight", "v.patch_embd.weight.1"] } else { &["v.patch_embd.weight"] };
        for n in patches {
            if dims(n)? != [patch, patch, 3, width] {
                return Err(bad(format!("{n}: unexpected shape")));
            }
        }
        let out = dims("mm.2.weight")?;
        let (mut pos, mut side) = (Vec::new(), 0);
        let f = patch * MERGE;
        let lim = |k: &str, d: usize| g.meta_u64(&format!("clip.vision.{k}")).map(|v| v as usize).unwrap_or(d);
        // llama.cpp's limits for both: at most 46 x 46 tokens
        let (mut least, mut longest) = (8 * f * f, None);
        match form {
            Form::Qwen3Vl => {
                let pd = dims("v.position_embd.weight")?;
                side = (pd[1] as f64).sqrt() as usize;
                if pd[0] != width || side * side != pd[1] {
                    return Err(bad(format!("unexpected shape of the positions: {pd:?}")));
                }
                if dims("mm.0.weight")? != [4 * width, 4 * width] || out[0] != 4 * width {
                    return Err(bad("unexpected shape of the last two layers".into()));
                }
                pos = g.tensor_f32(g.tensor("v.position_embd.weight").unwrap());
            }
            Form::Pixtral => {
                if g.meta_str("clip.vision.image_resize_algo") != Some("bicubic_opencv") {
                    return Err(bad("a pixtral picture part is read with OpenCV's resampling only (clip.vision.image_resize_algo)".into()));
                }
                if dims("mm.patch_merger.weight")? != [4 * width, width] || dims("mm.1.weight")? != [width, out[0]] || dims("v.token_embd.img_break")?.iter().product::<usize>() != out[1] {
                    return Err(bad("unexpected shape of the last layers".into()));
                }
                for n in ["v.pre_ln.weight", "mm.input_norm.weight"] {
                    dims(n)?;
                }
                // llama.cpp has no smallest size here. A picture needs four cells to have a name (`lb_pics`), so tiny ones are enlarged to that
                (least, longest) = (4 * f * f, Some(u("preproc_image_size")?));
            }
        }
        let rule = SizeRule {
            factor: f,
            min_pixels: opts.min_pixels.unwrap_or(lim("image_min_pixels", least)),
            max_pixels: opts.max_pixels.unwrap_or(lim("image_max_pixels", 46 * 46 * f * f)),
            longest,
        };
        if rule.min_pixels > rule.max_pixels || rule.max_pixels < f * f {
            return Err(bad(format!("picture sizes from {} to {} pixels make no sense", rule.min_pixels, rule.max_pixels)));
        }
        let mut t = Tower { form, out_dim: out[1], g, dev, opts, width, heads, n_blocks, patch, eps, mean, std, pos, side, rule, kept: None };
        // every tensor is looked up once, so a wrong file fails here and not at the first picture
        for i in 0..n_blocks {
            let (names, parts): (&[&str], &[&str]) = match form {
                Form::Qwen3Vl => (&["ln1", "ln2", "attn_qkv", "attn_out", "ffn_up", "ffn_down"], &["weight", "bias"]),
                Form::Pixtral => (&["ln1", "ln2", "attn_q", "attn_k", "attn_v", "attn_out", "ffn_gate", "ffn_up", "ffn_down"], &["weight"]),
            };
            for n in names {
                for p in parts {
                    let n = format!("v.blk.{i}.{n}.{p}");
                    t.g.tensor(&n).ok_or_else(|| format!("{}: tensor {n} is missing", path.display()))?;
                }
            }
        }
        if t.opts.keep {
            t.kept = Some((0..n_blocks).map(|i| t.block(i)).collect());
            t.dev.sync().map_err(|e| format!("the picture part does not fit on its device: {e:?}"))?;
        }
        Ok(t)
    }

    pub fn rule(&self) -> SizeRule {
        self.rule
    }

    /// The bytes of the block weights as they are kept.
    pub fn weight_bytes(&self) -> usize {
        self.g.tensors.iter().filter(|t| t.name.starts_with("v.blk.")).filter_map(|t| t.n_bytes()).sum()
    }

    /// Device memory the work on a picture of the largest size takes beside kept weights. Measured on a Quadro P1000 (2026-12-29): 0.45 GB for
    /// a picture of 300 tokens, 1.6 GB for one of 2072.
    pub fn work_bytes(&self) -> usize {
        self.rule.max_pixels / (self.rule.factor * self.rule.factor) * 650_000 + 300_000_000
    }

    pub fn device(&self) -> &Device {
        &self.dev
    }

    fn dt(&self) -> DType {
        if self.opts.double { DType::F64 } else { DType::F32 }
    }

    fn mat(&self, name: &str) -> Mat {
        self.mat_rows(name, None)
    }

    /// `order`: row `r` of the matrix is row `order[r]` of the file's.
    fn mat_rows(&self, name: &str, order: Option<&[usize]>) -> Mat {
        let t = self.g.tensor(name).unwrap_or_else(|| panic!("tensor {name} is missing"));
        let shape = [t.dims[1], t.dims[0]];
        // the processors compute in f32 at once; a card gets half precision and widens it there
        let cpu = self.dev == Device::flex();
        if t.ty == GgmlType::F16 && !cpu {
            let bytes = self.g.tensor_bytes(t);
            // whole rows as they lie in the file (little end first, like every machine this runs on): value by value this was most of the time
            // a block took to load
            let (n, row) = (t.dims[1], t.dims[0]);
            assert!(cfg!(target_endian = "little") && bytes.len() == 2 * n * row, "{name}: {} bytes", bytes.len());
            let mut v = vec![half::f16::ZERO; n * row];
            v.par_chunks_mut(row).enumerate().with_min_len(64).for_each(|(r, to)| {
                let from = &bytes[2 * row * order.map_or(r, |o| o[r])..][..2 * row];
                // SAFETY: `to` has `row` values of two bytes, `from` as many bytes, and every pair of bytes is a value
                unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.as_mut_ptr().cast::<u8>(), 2 * row) };
            });
            Mat(Tensor::from_data(TensorData::new(v, shape), (&self.dev, DType::F16)))
        } else {
            let v = self.g.tensor_f32(t);
            let v = match order {
                Some(o) => o.iter().flat_map(|&r| &v[r * t.dims[0]..][..t.dims[0]]).copied().collect(),
                None => v,
            };
            Mat(Tensor::from_data(TensorData::new(v, shape), (&self.dev, self.dt())))
        }
    }
    fn vec(&self, name: &str) -> Tensor<1> {
        let t = self.g.tensor(name).unwrap_or_else(|| panic!("tensor {name} is missing"));
        let v = self.g.tensor_f32(t);
        let n = v.len();
        Tensor::from_data(TensorData::new(v, [n]), (&self.dev, self.dt()))
    }
    fn bias(&self, n: &str) -> Option<Tensor<1>> {
        let n = format!("{n}.bias");
        self.g.tensor(&n).is_some().then(|| self.vec(&n))
    }
    fn pair(&self, n: &str) -> Norm {
        (self.vec(&format!("{n}.weight")), self.bias(n))
    }
    fn lin(&self, n: &str) -> Lin {
        (self.mat(&format!("{n}.weight")), self.bias(n))
    }
    fn block(&self, i: usize) -> Block {
        let n = |s: &str| format!("v.blk.{i}.{s}");
        let qkv = match self.form {
            Form::Qwen3Vl => vec![self.lin(&n("attn_qkv"))],
            Form::Pixtral => {
                // the file has the two values of a rotated pair side by side; here the second is half a head behind the first (the products of
                // query and key do not know the order)
                let (hd, w) = (self.width / self.heads, self.width);
                let o: Vec<usize> = (0..w).map(|r| r / hd * hd + r % hd % (hd / 2) * 2 + r % hd / (hd / 2)).collect();
                let turned = |s: &str| (self.mat_rows(&format!("{}.weight", n(s)), Some(&o)), None);
                vec![turned("attn_q"), turned("attn_k"), self.lin(&n("attn_v"))]
            }
        };
        let gate = (self.form == Form::Pixtral).then(|| self.lin(&n("ffn_gate")));
        Block { ln1: self.pair(&n("ln1")), qkv, out: self.lin(&n("attn_out")), ln2: self.pair(&n("ln2")), gate, up: self.lin(&n("ffn_up")), down: self.lin(&n("ffn_down")) }
    }

    /// Layer norm, or RMS norm in the form that has it.
    fn norm(&self, x: Tensor<2>, (w, b): &Norm) -> Tensor<2> {
        let x = if self.form == Form::Qwen3Vl { x.clone().sub(x.mean_dim(1)) } else { x };
        let var = x.clone().mul(x.clone()).mean_dim(1);
        let y = x.div(var.add_scalar(self.eps).sqrt()).mul(w.clone().unsqueeze());
        match b {
            Some(b) => y.add(b.clone().unsqueeze()),
            None => y,
        }
    }

    /// (row, column) of every patch in the order the tower takes them: group by group, in a group along its two rows.
    fn order(&self, px: usize, py: usize) -> Vec<(usize, usize)> {
        let mut o = Vec::with_capacity(px * py);
        for gy in 0..py / MERGE {
            for gx in 0..px / MERGE {
                for dy in 0..MERGE {
                    for dx in 0..MERGE {
                        o.push((gy * MERGE + dy, gx * MERGE + dx));
                    }
                }
            }
        }
        o
    }

    /// The pixels as the patch layer takes them, `[patches][3 * patch * patch]`, colour by colour.
    fn patches(&self, p: &Prepared, order: &[(usize, usize)]) -> Vec<f32> {
        let s = self.patch;
        let mut v = vec![0f32; order.len() * 3 * s * s];
        for (o, &(row, col)) in v.chunks_exact_mut(3 * s * s).zip(order) {
            for c in 0..3 {
                for y in 0..s {
                    for x in 0..s {
                        let v = self.normalize(p.pixels.at(((row * s + y) * p.w + col * s + x) * 3 + c), c);
                        o[(c * s + y) * s + x] = if self.opts.half_pixels { half::f16::from_f32(v).to_f32() } else { v };
                    }
                }
            }
        }
        v
    }

    /// The value of a pixel (0 to 1) for the tower.
    pub fn normalize(&self, v: f32, c: usize) -> f32 {
        (v - self.mean[c]) / self.std[c]
    }

    /// The learned positions stretched over `px` x `py` patches.
    fn positions(&self, px: usize, py: usize, order: &[(usize, usize)]) -> Vec<f32> {
        let (n, w) = (self.side, self.width);
        let axis = |i: usize, out: usize| {
            let sf = if out > 1 && n > 1 { (out - 1) as f32 / (n - 1) as f32 } else { out as f32 / n as f32 };
            let x = i as f32 / sf;
            let a = (x.floor() as usize).min(n - 1);
            (a, (a + 1).min(n - 1), (x - a as f32).clamp(0.0, 1.0))
        };
        let mut v = vec![0f32; order.len() * w];
        for (o, &(row, col)) in v.chunks_exact_mut(w).zip(order) {
            let at = |y: usize, x: usize| &self.pos[(y * n + x) * w..][..w];
            if px == n && py == n {
                o.copy_from_slice(at(row, col));
                continue;
            }
            let ((y0, y1, dy), (x0, x1, dx)) = (axis(row, py), axis(col, px));
            let (a, b, c, d) = (at(y0, x0), at(y0, x1), at(y1, x0), at(y1, x1));
            for i in 0..w {
                o[i] = a[i] * (1.0 - dx) * (1.0 - dy) + b[i] * dx * (1.0 - dy) + c[i] * (1.0 - dx) * dy + d[i] * dx * dy;
            }
        }
        v
    }

    /// Runs a picture: `[cells][out_dim]` ([`Form::cells`]), token rows from the top, in a row from the left, the ends of the rows between them.
    pub fn embed(&self, p: &Prepared) -> Result<Vec<f32>, String> {
        self.embed_traced(p, None)
    }

    /// [`Tower::embed`] that also hands out the values between the steps, by llama.cpp's names for them.
    pub fn embed_traced(&self, p: &Prepared, mut trace: Option<&mut dyn FnMut(&str, Vec<f32>)>) -> Result<Vec<f32>, String> {
        let (px, py) = (p.w / self.patch, p.h / self.patch);
        if px * self.patch != p.w || py * self.patch != p.h || px % MERGE != 0 || py % MERGE != 0 || px * py == 0 {
            return Err(format!("a picture of {} x {} was not prepared for this tower", p.w, p.h));
        }
        let d = &self.dev;
        let (n, w, h) = (px * py, self.width, self.heads);
        let hd = w / h;
        let up2 = |v: Vec<f32>, a: usize, b: usize| Tensor::<2>::from_data(TensorData::new(v, [a, b]), (d, self.dt()));
        let order = self.order(px, py);
        // (llama.cpp has pixtral's patches row by row through the picture)
        let by_rows = self.form == Form::Pixtral;
        let mut see = |name: &str, x: &Tensor<2>| {
            if let Some(t) = trace.as_mut() {
                let v = x.clone().cast(FloatDType::F32).into_data().try_to_vec::<f32>().expect("f32");
                let mut out = v.clone();
                for (row, &(y, x)) in v.chunks_exact(w).zip(&order).filter(|_| by_rows) {
                    out[(y * px + x) * w..][..w].copy_from_slice(row);
                }
                t(name, out);
            }
        };

        let mut pw = self.g.tensor_f32(self.g.tensor("v.patch_embd.weight").unwrap());
        if self.form == Form::Qwen3Vl {
            // both halves of the patch layer see the same picture
            for (a, b) in pw.iter_mut().zip(self.g.tensor_f32(self.g.tensor("v.patch_embd.weight.1").unwrap())) {
                *a += b;
            }
        }
        let pdim = 3 * self.patch * self.patch;
        let mut x = up2(self.patches(p, &order), n, pdim).matmul(up2(pw, w, pdim).transpose());
        match self.form {
            Form::Qwen3Vl => {
                x = x.add(self.vec("v.patch_embd.bias").unsqueeze()).add(up2(self.positions(px, py, &order), n, w));
                see("inp_pos_emb", &x);
            }
            Form::Pixtral => {
                x = self.norm(x, &self.pair("v.pre_ln"));
                see("pre_ln", &x);
            }
        }

        // the rotation: value i goes with i + hd / 2; the first half of the pairs turns with the row, the second with the column
        let q = hd / 4;
        let ts = 10000f32.powf(-2.0 / (hd / 2) as f32);
        // pixtral: the rows have the even frequencies of a head, the columns the odd ones
        let first = [1.0, if self.form == Form::Pixtral { 10000f32.powf(-2.0 / hd as f32) } else { 1.0 }];
        let (mut cos, mut sin) = (Vec::with_capacity(n * 2 * q), Vec::with_capacity(n * 2 * q));
        for &(row, col) in &order {
            for (at, first) in [row, col].into_iter().zip(first) {
                let mut th = at as f32 * first;
                for _ in 0..q {
                    cos.push(th.cos());
                    sin.push(th.sin());
                    th *= ts;
                }
            }
        }
        let (cos, sin): (Tensor<3>, Tensor<3>) = (up2(cos, n, 2 * q).unsqueeze(), up2(sin, n, 2 * q).unsqueeze());
        let turn = |x: Tensor<3>| {
            let (a, b) = (x.clone().slice([0..h, 0..n, 0..2 * q]), x.slice([0..h, 0..n, 2 * q..hd]));
            let ra = a.clone().mul(cos.clone()).sub(b.clone().mul(sin.clone()));
            Tensor::cat(vec![ra, a.mul(sin.clone()).add(b.mul(cos.clone()))], 2)
        };
        let scale = 1.0 / (hd as f32).sqrt();
        // (whole tiles of the card's kernel where there is room)
        let step = (self.opts.score_bytes / (h * n * 4)).clamp(1, n);
        let step = if step > 64 { step / 64 * 64 } else { step };

        // LB_VISION_TIMES=1: every step waited for and added up (slower as a whole)
        let timed = std::env::var("LB_VISION_TIMES").is_ok_and(|v| v == "1");
        let mut times: Vec<(&str, f64)> = Vec::new();
        let mut last = std::time::Instant::now();
        let mut mark = |name: &'static str| {
            if timed {
                let _ = d.sync();
                let t = std::mem::replace(&mut last, std::time::Instant::now()).elapsed().as_secs_f64();
                match times.iter_mut().find(|x| x.0 == name) {
                    Some(x) => x.1 += t,
                    None => times.push((name, t)),
                }
            }
        };
        mark("before");
        for i in 0..self.n_blocks {
            let fresh;
            let b = match &self.kept {
                Some(k) => &k[i],
                None => {
                    fresh = self.block(i);
                    &fresh
                }
            };
            mark("weights");
            let cur = self.norm(x.clone(), &b.ln1);
            mark("norm");
            let one = (b.qkv.len() == 1).then(|| linear(cur.clone(), &b.qkv[0]));
            let part = |k: usize| -> Tensor<3> {
                let y = match &one {
                    Some(qkv) => qkv.clone().slice([0..n, k * w..(k + 1) * w]),
                    None => linear(cur.clone(), &b.qkv[k]),
                };
                y.reshape([n, h, hd]).swap_dims(0, 1)
            };
            let (q, k, v) = (turn(part(0)).mul_scalar(scale), turn(part(1)), part(2));
            mark("q k v and turn");
            // the values, a row for each number of a head, in memory in that order (`cat` writes them so)
            let v = v.swap_dims(1, 2);
            let v = Tensor::cat(vec![v.clone().slice([0..h, 0..hd / 2, 0..n]), v.slice([0..h, hd / 2..hd, 0..n])], 1);
            let mut rows = Vec::new();
            let mut at = 0;
            while at < n {
                let to = (at + step).min(n);
                let s = products(q.clone().slice([0..h, at..to, 0..hd]), k.clone());
                mark("scores");
                let s = softmax(s, 2);
                mark("softmax");
                rows.push(products(s, v.clone()));
                mark("sums");
                at = to;
            }
            let a = Tensor::cat(rows, 1).swap_dims(0, 1).reshape([n, w]);
            mark("join");
            let a = linear(a, &b.out);
            mark("out");
            see(&format!("attn_out-{i}"), &a);
            x = x.add(a);
            let cur = self.norm(x.clone(), &b.ln2);
            mark("norm");
            let f = match &b.gate {
                Some(g) => {
                    let g = linear(cur.clone(), g);
                    linear(g.clone().mul(sigmoid(g)).mul(linear(cur, &b.up)), &b.down)
                }
                None => linear(gelu(linear(cur, &b.up)), &b.down),
            };
            mark("feed-forward");
            see(&format!("ffn_out-{i}"), &f);
            x = x.add(f);
            see(&format!("layer_out-{i}"), &x);
            if self.kept.is_none() {
                // the block's room is taken again by the next one only when its work is through
                d.sync().map_err(|e| format!("the picture part failed: {e:?}"))?;
            }
        }
        if timed {
            eprintln!("lb-vision: {}", times.iter().map(|(n, t)| format!("{n} {t:.2} s")).collect::<Vec<_>>().join(", "));
        }
        let x = match self.form {
            Form::Qwen3Vl => linear(self.norm(x, &self.pair("v.post_ln")).reshape([n / 4, 4 * w]), &self.lin("mm.0")),
            Form::Pixtral => {
                // value by value the four patches of a group, along its two rows
                let x: Tensor<3> = self.norm(x, &self.pair("mm.input_norm")).reshape([n / 4, 4, w]);
                linear(linear(x.swap_dims(1, 2).reshape([n / 4, 4 * w]), &self.lin("mm.patch_merger")), &self.lin("mm.1"))
            }
        };
        let x = linear(gelu(x), &self.lin("mm.2")).cast(FloatDType::F32);
        let mut out = x.into_data().try_to_vec::<f32>().map_err(|e| format!("the picture part failed: {e:?}"))?;
        if self.form == Form::Pixtral {
            let (end, row) = (self.g.tensor_f32(self.g.tensor("v.token_embd.img_break").unwrap()), px / MERGE * self.out_dim);
            out = out.chunks(row).enumerate().flat_map(|(i, r)| if i > 0 { &end[..] } else { &[] }.iter().chain(r)).copied().collect();
        }
        if out.len() != self.form.cells(px / MERGE, py / MERGE) * self.out_dim || out.iter().any(|v| !v.is_finite()) {
            return Err("the picture part gave numbers that are not finite".into());
        }
        Ok(out)
    }

    /// Gives memory the device holds in reserve back to the driver.
    pub fn release(&self) {
        self.dev.memory_cleanup();
    }
}
