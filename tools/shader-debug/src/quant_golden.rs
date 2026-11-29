//! Quant golden suite: judge every engine decoder (CPU or GPU, WGSL or SPIR-V)
//! against ggml's own formulas on REAL blocks pulled from a GGUF.
//!
//! Why this exists: the 2026-05 Q6_K bug survived because the "reference" was
//! a port that shared the engine's mistake (DEBUG_LOG.md, "circular
//! validation"). Here the reference is a line-for-line transliteration of
//! `dequantize_row_*` in llama.cpp `ggml/src/ggml-quants.c`, kept apart from
//! the engine code, and the same golden data and tolerances are applied to
//! whatever backend is plugged in (`DecodeBackend`).
//!
//! Adding a quant type: add a `GgmlType` variant (id, block bytes, block
//! elements), a `ref_*` decoder transliterated from ggml-quants.c, a match arm
//! in `reference_decode`, and (optional) a GPU kernel entry in
//! `default_gpu_kernels`. Nothing else changes.

#![allow(non_camel_case_types)] // upstream keeps ggml spellings (Q4_K, Q6_K)

use std::path::Path;

// ───────────────────────────── types ──────────────────────────────

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    Q4_0,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    Iq4Nl,
    Iq4Xs,
    Nvfp4,
}

impl GgmlType {
    pub const ALL: [GgmlType; 8] = [
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
        GgmlType::Nvfp4,
    ];
    /// ggml `enum ggml_type` value (ggml.h).
    pub fn id(self) -> u32 {
        match self {
            GgmlType::Q4_0 => 2,
            GgmlType::Q8_0 => 8,
            GgmlType::Q4_K => 12,
            GgmlType::Q5_K => 13,
            GgmlType::Q6_K => 14,
            GgmlType::Iq4Nl => 20,
            GgmlType::Iq4Xs => 23,
            GgmlType::Nvfp4 => 40,
        }
    }
    pub fn from_id(id: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.id() == id)
    }
    pub fn name(self) -> &'static str {
        match self {
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::Q4_K => "Q4_K",
            GgmlType::Q5_K => "Q5_K",
            GgmlType::Q6_K => "Q6_K",
            GgmlType::Iq4Nl => "IQ4_NL",
            GgmlType::Iq4Xs => "IQ4_XS",
            GgmlType::Nvfp4 => "NVFP4",
        }
    }
    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|t| t.name().eq_ignore_ascii_case(s))
    }
    /// Bytes per block (ggml-common.h `sizeof(block_*)`).
    pub fn block_bytes(self) -> usize {
        match self {
            GgmlType::Q4_0 => 18,
            GgmlType::Q8_0 => 34,
            GgmlType::Q4_K => 144,
            GgmlType::Q5_K => 176,
            GgmlType::Q6_K => 210,
            GgmlType::Iq4Nl => 18,
            GgmlType::Iq4Xs => 136,
            GgmlType::Nvfp4 => 36,
        }
    }
    /// Elements per block.
    pub fn block_elems(self) -> usize {
        match self {
            GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Iq4Nl => 32,
            GgmlType::Nvfp4 => 64,
            _ => 256,
        }
    }
    /// Size of the sub-block that shares one scale, for mismatch reports.
    pub fn sub_block(self) -> usize {
        match self {
            GgmlType::Q6_K => 16,
            GgmlType::Nvfp4 => 16,
            _ => 32,
        }
    }
}

// ──────────────────── ggml reference decoders ─────────────────────
// Each is a transliteration of ggml-quants.c `dequantize_row_*` for ONE block.

fn f16(b: &[u8], o: usize) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([b[o], b[o + 1]])).to_f32()
}

/// ggml-common.h `kvalues_iq4nl`.
pub const KVALUES_IQ4NL: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// ggml-quants.c `get_scale_min_k4`.
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

fn ref_q4_0(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for j in 0..16 {
        y[j] = ((b[2 + j] & 0x0F) as i32 - 8) as f32 * d;
        y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
    }
}

fn ref_q8_0(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for j in 0..32 {
        y[j] = (b[2 + j] as i8) as f32 * d;
    }
}

/// block_nvfp4: d[4] (UE4M3, one per 16 values), qs[32] (E2M1 nibbles). ggml-quants.c dequantize_row_nvfp4.
const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (exp, man) = (((x >> 3) & 0xF) as i32, (x & 0x7) as f32);
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}
fn ref_nvfp4(b: &[u8], y: &mut [f32]) {
    for s in 0..4 {
        let d = ue4m3_to_f32(b[s]);
        for j in 0..8 {
            let q = b[4 + s * 8 + j];
            y[s * 16 + j] = KVALUES_FP4[(q & 0x0F) as usize] as f32 * d;
            y[s * 16 + j + 8] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
        }
    }
}

/// block_q4_K: d, dmin, scales[12], qs[128].
fn ref_q4_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (f16(b, 0), f16(b, 2));
    let sc = &b[4..16];
    let mut q = 16usize;
    let (mut is, mut yo) = (0usize, 0usize);
    for _j in (0..256).step_by(64) {
        let (s1, m1) = get_scale_min_k4(is, sc);
        let (s2, m2) = get_scale_min_k4(is + 1, sc);
        let (d1, m1) = (d * s1 as f32, min * m1 as f32);
        let (d2, m2) = (d * s2 as f32, min * m2 as f32);
        for l in 0..32 {
            y[yo + l] = d1 * (b[q + l] & 0xF) as f32 - m1;
        }
        for l in 0..32 {
            y[yo + 32 + l] = d2 * (b[q + l] >> 4) as f32 - m2;
        }
        q += 32;
        is += 2;
        yo += 64;
    }
}

/// block_q5_K: d, dmin, scales[12], qh[32], qs[128].
fn ref_q5_k(b: &[u8], y: &mut [f32]) {
    let (d, min) = (f16(b, 0), f16(b, 2));
    let sc = &b[4..16];
    let qh = &b[16..48];
    let mut ql = 48usize;
    let (mut is, mut yo) = (0usize, 0usize);
    let (mut u1, mut u2) = (1u8, 2u8);
    for _j in (0..256).step_by(64) {
        let (s1, m1) = get_scale_min_k4(is, sc);
        let (s2, m2) = get_scale_min_k4(is + 1, sc);
        let (d1, m1) = (d * s1 as f32, min * m1 as f32);
        let (d2, m2) = (d * s2 as f32, min * m2 as f32);
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16 } else { 0 };
            y[yo + l] = d1 * ((b[ql + l] & 0xF) as i32 + hi) as f32 - m1;
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16 } else { 0 };
            y[yo + 32 + l] = d2 * ((b[ql + l] >> 4) as i32 + hi) as f32 - m2;
        }
        ql += 32;
        is += 2;
        yo += 64;
        u1 <<= 2;
        u2 <<= 2;
    }
}

/// block_q6_K: ql[128], qh[64], scales[16] (int8), d.
fn ref_q6_k(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 208);
    let (mut ql, mut qh, mut sc, mut yo) = (0usize, 128usize, 192usize, 0usize);
    for _n in (0..256).step_by(128) {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((b[ql + l] & 0xF) as i32 | (((b[qh + l] >> 0) & 3) as i32) << 4) - 32;
            let q2 = ((b[ql + l + 32] & 0xF) as i32 | (((b[qh + l] >> 2) & 3) as i32) << 4) - 32;
            let q3 = ((b[ql + l] >> 4) as i32 | (((b[qh + l] >> 4) & 3) as i32) << 4) - 32;
            let q4 = ((b[ql + l + 32] >> 4) as i32 | (((b[qh + l] >> 6) & 3) as i32) << 4) - 32;
            let s = |i: usize| b[sc + i] as i8 as f32;
            y[yo + l] = d * s(is) * q1 as f32;
            y[yo + l + 32] = d * s(is + 2) * q2 as f32;
            y[yo + l + 64] = d * s(is + 4) * q3 as f32;
            y[yo + l + 96] = d * s(is + 6) * q4 as f32;
        }
        yo += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

/// block_iq4_nl: d, qs[16].
fn ref_iq4_nl(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(b[2 + j] & 0xF) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(b[2 + j] >> 4) as usize] as f32;
    }
}

/// block_iq4_xs: d, scales_h (u16), scales_l[4], qs[128].
fn ref_iq4_xs(b: &[u8], y: &mut [f32]) {
    let d = f16(b, 0);
    let scales_h = u16::from_le_bytes([b[2], b[3]]);
    let scales_l = &b[4..8];
    let mut qs = 8usize;
    for ib in 0..8usize {
        let ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((scales_h >> (2 * ib)) & 3) as i32) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            y[ib * 32 + j] = dl * KVALUES_IQ4NL[(b[qs + j] & 0xF) as usize] as f32;
            y[ib * 32 + j + 16] = dl * KVALUES_IQ4NL[(b[qs + j] >> 4) as usize] as f32;
        }
        qs += 16;
    }
}

/// Decode `raw` (whole blocks of type `t`) with the ggml reference.
pub fn reference_decode(t: GgmlType, raw: &[u8]) -> Vec<f32> {
    let (bb, be) = (t.block_bytes(), t.block_elems());
    let n = raw.len() / bb;
    let mut y = vec![0.0f32; n * be];
    for i in 0..n {
        let b = &raw[i * bb..(i + 1) * bb];
        let o = &mut y[i * be..(i + 1) * be];
        match t {
            GgmlType::Q4_0 => ref_q4_0(b, o),
            GgmlType::Q8_0 => ref_q8_0(b, o),
            GgmlType::Q4_K => ref_q4_k(b, o),
            GgmlType::Q5_K => ref_q5_k(b, o),
            GgmlType::Q6_K => ref_q6_k(b, o),
            GgmlType::Iq4Nl => ref_iq4_nl(b, o),
            GgmlType::Iq4Xs => ref_iq4_xs(b, o),
            GgmlType::Nvfp4 => ref_nvfp4(b, o),
        }
    }
    y
}

// ───────────────────────────── backends ─────────────────────────────

/// Anything that turns raw GGUF blocks into f32: an engine CPU decoder, a WGSL
/// kernel, a SPIR-V kernel, (later) a CUDA kernel. `Ok(None)` = this backend
/// has no decoder for the type (reported as SKIP, never as PASS).
pub trait DecodeBackend {
    fn name(&self) -> String;
    fn decode(&self, t: GgmlType, raw: &[u8]) -> Result<Option<Vec<f32>>, String>;
}

/// lemonade-burn's CPU decoder: `lb_gguf::GgmlType::dequant_row`, the decoder every
/// lemonade-burn engine (lb-qwen35, lb-mimo2, lb-deepseek4, lb-inkling2) uses for weights.
pub struct LbGgufCpu;
impl DecodeBackend for LbGgufCpu {
    fn name(&self) -> String {
        "lb-gguf".into()
    }
    fn decode(&self, t: GgmlType, raw: &[u8]) -> Result<Option<Vec<f32>>, String> {
        let lt = lb_gguf::GgmlType::from_id(t.id());
        if lt.block().is_none() {
            return Ok(None);
        }
        let mut out = vec![0f32; raw.len() / t.block_bytes() * t.block_elems()];
        lt.dequant_row(raw, &mut out);
        Ok(Some(out))
    }
}

// GPU backends (WGSL / SPIR-V via wgpu + naga) are not ported yet: see upstream/quant_golden.rs
// (`UniformMode` .. `WgpuDecodeBackend`). They go behind the `gpu` feature when a GPU decoder needs judging.

// ───────────────────────────── comparison ─────────────────────────────

#[derive(Debug, Clone)]
pub struct Mismatch {
    pub block: usize,
    pub sub_block: usize,
    pub index_in_sub_block: usize,
    pub got: f32,
    pub want: f32,
}

#[derive(Debug, Clone)]
pub struct GoldenReport {
    pub tensor: String,
    pub ty: GgmlType,
    pub backend: String,
    pub n_blocks: usize,
    pub max_abs: f32,
    pub max_rel: f32,
    pub n_bad: usize,
    pub first_bad: Option<Mismatch>,
    pub verdict: Verdict,
    /// Which positions within a block are wrong: counts per (sub-block) slot.
    pub bad_by_sub_block: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Pass,
    Fail,
    Skip(String),
    Error(String),
}

#[derive(Debug, Clone, Copy)]
pub struct Tolerance {
    /// |got - want| <= abs + rel * |want|
    pub abs: f32,
    pub rel: f32,
}
impl Default for Tolerance {
    /// Decoders do one or two f32 multiplies on exact small integers and an f16
    /// scale, so a correct decoder lands within a few ulp. f16-output kernels
    /// need `rel` near 1e-3.
    fn default() -> Self {
        Tolerance { abs: 1e-6, rel: 1e-5 }
    }
}

pub fn compare(tensor: &str, t: GgmlType, backend: &str, got: &[f32], want: &[f32], tol: Tolerance) -> GoldenReport {
    let be = t.block_elems();
    let sb = t.sub_block();
    let mut r = GoldenReport {
        tensor: tensor.into(),
        ty: t,
        backend: backend.into(),
        n_blocks: want.len() / be,
        max_abs: 0.0,
        max_rel: 0.0,
        n_bad: 0,
        first_bad: None,
        verdict: Verdict::Pass,
        bad_by_sub_block: vec![0; be / sb],
    };
    if got.len() < want.len() {
        r.verdict = Verdict::Error(format!("backend returned {} values, expected {}", got.len(), want.len()));
        return r;
    }
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let a = if g.is_nan() != w.is_nan() { f32::INFINITY } else if g.is_nan() { 0.0 } else { (g - w).abs() };
        let rel = a / w.abs().max(1e-30);
        r.max_abs = r.max_abs.max(a);
        if w != 0.0 {
            r.max_rel = r.max_rel.max(rel);
        }
        if !(a <= tol.abs + tol.rel * w.abs()) {
            r.n_bad += 1;
            let ib = i % be;
            r.bad_by_sub_block[ib / sb] += 1;
            if r.first_bad.is_none() {
                r.first_bad = Some(Mismatch { block: i / be, sub_block: ib / sb, index_in_sub_block: ib % sb, got: g, want: w });
            }
        }
    }
    if r.n_bad > 0 {
        r.verdict = Verdict::Fail;
    }
    r
}

impl std::fmt::Display for GoldenReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let v = match &self.verdict {
            Verdict::Pass => "PASS".to_string(),
            Verdict::Fail => "FAIL".to_string(),
            Verdict::Skip(s) => format!("SKIP ({s})"),
            Verdict::Error(e) => format!("ERROR ({e})"),
        };
        write!(
            f,
            "{v:5} {:7} {:40} {:44} blocks={:5} max_abs={:.3e} max_rel={:.3e} bad={}",
            self.ty.name(),
            self.tensor,
            self.backend,
            self.n_blocks,
            self.max_abs,
            self.max_rel,
            self.n_bad
        )?;
        if let Some(m) = &self.first_bad {
            write!(
                f,
                "\n      first mismatch: block {} sub-block {} index {} got {:.6e} want {:.6e}; bad per sub-block {:?}",
                m.block, m.sub_block, m.index_in_sub_block, m.got, m.want, self.bad_by_sub_block
            )?;
        }
        Ok(())
    }
}

// ───────────────────────────── GGUF sampling ─────────────────────────────

/// Pull up to `n_blocks` whole blocks from a tensor: half from the start, half
/// spread evenly over the rest (so late rows, e.g. high vocab ids, are covered).
pub fn sample_blocks(bytes: &[u8], t: GgmlType, n_blocks: usize) -> Vec<u8> {
    let bb = t.block_bytes();
    let total = bytes.len() / bb;
    let n = n_blocks.min(total);
    let head = n / 2;
    let mut out = Vec::with_capacity(n * bb);
    out.extend_from_slice(&bytes[..head * bb]);
    let rest = n - head;
    for i in 0..rest {
        let blk = head + (i * (total - head)) / rest.max(1);
        out.extend_from_slice(&bytes[blk * bb..(blk + 1) * bb]);
    }
    out
}

/// Run every backend on every requested tensor of a GGUF. Tensors whose type is
/// not in `GgmlType::ALL` are skipped. With `tensors` empty, one tensor per
/// supported type found in the file is picked (the largest).
pub fn run_suite(
    gguf: &Path,
    tensors: &[String],
    n_blocks: usize,
    backends: &[Box<dyn DecodeBackend>],
    tol_for: &dyn Fn(&str, GgmlType) -> Tolerance,
) -> Result<Vec<GoldenReport>, String> {
    let w = lb_gguf::GgufSet::open(gguf).map_err(|e| format!("open {}: {e}", gguf.display()))?;
    // ggml type id of an lb-gguf type (lb-gguf keeps the enum, not the id).
    let id_of = |t: lb_gguf::GgmlType| (0u32..64).find(|&i| lb_gguf::GgmlType::from_id(i) == t).unwrap_or(u32::MAX);
    let infos: Vec<&lb_gguf::TensorInfo> = w.shards.iter().flat_map(|s| s.tensors.iter()).collect();
    let mut names: Vec<String> = tensors.to_vec();
    if names.is_empty() {
        let mut best: std::collections::HashMap<u32, (usize, String)> = Default::default();
        for r in &infos {
            let (id, size) = (id_of(r.ty), r.n_bytes().unwrap_or(0));
            if GgmlType::from_id(id).is_some() && best.get(&id).map_or(true, |(s, _)| size > *s) {
                best.insert(id, (size, r.name.clone()));
            }
        }
        names = best.into_values().map(|(_, n)| n).collect();
        names.sort();
        let mut missing: Vec<String> = infos.iter().filter(|r| GgmlType::from_id(id_of(r.ty)).is_none()).map(|r| r.ty.name()).collect();
        missing.sort();
        missing.dedup();
        for m in missing {
            println!("SKIP  {m}: no reference decoder yet (add a ref_* port of ggml's dequantize_row_*)");
        }
    }
    let mut reports = vec![];
    for name in names {
        let region = w.tensor(&name).ok_or_else(|| format!("no tensor {name}"))?;
        let id = id_of(region.ty);
        let Some(t) = GgmlType::from_id(id) else {
            println!("skip {name}: ggml type {id} ({}) has no reference decoder yet", region.ty.name());
            continue;
        };
        let bytes = w.tensor_bytes(&name).ok_or_else(|| format!("{name}: no bytes"))?;
        let raw = sample_blocks(bytes, t, n_blocks);
        let want = reference_decode(t, &raw);
        for b in backends {
            let rep = match b.decode(t, &raw) {
                Ok(Some(got)) => compare(&name, t, &b.name(), &got, &want, tol_for(&b.name(), t)),
                Ok(None) => GoldenReport {
                    tensor: name.clone(),
                    ty: t,
                    backend: b.name(),
                    n_blocks: raw.len() / t.block_bytes(),
                    max_abs: 0.0,
                    max_rel: 0.0,
                    n_bad: 0,
                    first_bad: None,
                    verdict: Verdict::Skip("no decoder for this type".into()),
                    bad_by_sub_block: vec![],
                },
                Err(e) => GoldenReport {
                    tensor: name.clone(),
                    ty: t,
                    backend: b.name(),
                    n_blocks: 0,
                    max_abs: 0.0,
                    max_rel: 0.0,
                    n_bad: 0,
                    first_bad: None,
                    verdict: Verdict::Error(e),
                    bad_by_sub_block: vec![],
                },
            };
            reports.push(rep);
        }
    }
    Ok(reports)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-checked values for one synthetic block per type, so the reference
    /// itself is pinned (a reference bug would otherwise pass every backend).
    #[test]
    fn q8_0_reference_uses_block_scale() {
        let mut b = vec![0u8; 34];
        b[0..2].copy_from_slice(&half::f16::from_f32(0.5).to_bits().to_le_bytes());
        b[2] = 4;
        b[3] = (-6i8) as u8;
        let y = reference_decode(GgmlType::Q8_0, &b);
        assert_eq!(&y[..2], &[2.0, -3.0]);
    }

    #[test]
    fn nvfp4_reference_one_block() {
        let mut b = vec![0u8; 36];
        b[0] = 0x38; // exp 7, man 0 -> 1.0 * 0.5 = 0.5
        b[1] = 0x40; // exp 8, man 0 -> 2.0 * 0.5 = 1.0
        b[4] = 0x72; // sub 0, j 0: low nibble 2 -> 2*0.5 = 1.0 at y[0]; high nibble 7 -> 12*0.5 = 6.0 at y[8]
        b[12] = 0x0D; // sub 1, j 0: low nibble 13 -> -6*1.0 = -6.0 at y[16]; high 0 -> 0.0 at y[24]
        let y = reference_decode(GgmlType::Nvfp4, &b);
        assert_eq!(y.len(), 64);
        assert_eq!((y[0], y[8], y[16], y[24]), (1.0, 6.0, -6.0, 0.0));
        assert!(y[32..].iter().all(|&v| v == 0.0)); // sub-blocks 2, 3 have scale 0
    }

    #[test]
    fn q6_k_reference_orders_quarters_like_ggml() {
        let mut b = vec![0u8; 210];
        b[208..210].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        for s in 192..208 {
            b[s] = 1;
        }
        b[0] = 0x21; // ql[0]: low nibble -> y[0], high nibble -> y[64]
        b[128] = 0b11_10_01_00; // qh[0]: bits for y[0], y[32], y[64], y[96]
        let y = reference_decode(GgmlType::Q6_K, &b);
        assert_eq!(y[0], (1 | (0 << 4)) as f32 - 32.0);
        assert_eq!(y[32], (0 | (1 << 4)) as f32 - 32.0);
        assert_eq!(y[64], (2 | (2 << 4)) as f32 - 32.0);
        assert_eq!(y[96], (0 | (3 << 4)) as f32 - 32.0);
    }

    #[test]
    fn iq4_xs_reference_scale_and_codebook() {
        let mut b = vec![0u8; 136];
        b[0..2].copy_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
        // sub-block 0: ls = low nibble of scales_l[0] (=1) | (scales_h bits 0..1 = 2) << 4 = 33 -> dl = 1
        b[2] = 2;
        b[4] = 1;
        b[8] = 0xF0; // qs[0]: y[0] = kv[0] = -127, y[16] = kv[15] = 113
        let y = reference_decode(GgmlType::Iq4Xs, &b);
        assert_eq!(y[0], -127.0);
        assert_eq!(y[16], 113.0);
    }
}
