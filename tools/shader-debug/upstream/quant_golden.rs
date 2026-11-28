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

use std::path::{Path, PathBuf};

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
}

impl GgmlType {
    pub const ALL: [GgmlType; 7] = [
        GgmlType::Q4_0,
        GgmlType::Q8_0,
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Iq4Nl,
        GgmlType::Iq4Xs,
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
        }
    }
    /// Elements per block.
    pub fn block_elems(self) -> usize {
        match self {
            GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Iq4Nl => 32,
            _ => 256,
        }
    }
    /// Size of the sub-block that shares one scale, for mismatch reports.
    pub fn sub_block(self) -> usize {
        match self {
            GgmlType::Q6_K => 16,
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

/// `bridge::dequantize_tensor` — the decoder the Gemma-4 runner uses at load.
pub struct EngineBridgeCpu;
impl DecodeBackend for EngineBridgeCpu {
    fn name(&self) -> String {
        "engine-cpu:bridge::dequantize_tensor".into()
    }
    fn decode(&self, t: GgmlType, raw: &[u8]) -> Result<Option<Vec<f32>>, String> {
        let n = raw.len() / t.block_bytes() * t.block_elems();
        Ok(Some(crate::bridge::dequantize_tensor(raw, t.id(), n)))
    }
}

/// `tensor_loader_safe` — the other CPU decoder in the tree.
pub struct EngineSafeLoaderCpu;
impl DecodeBackend for EngineSafeLoaderCpu {
    fn name(&self) -> String {
        "engine-cpu:tensor_loader_safe".into()
    }
    fn decode(&self, t: GgmlType, raw: &[u8]) -> Result<Option<Vec<f32>>, String> {
        let n = raw.len() / t.block_bytes() * t.block_elems();
        Ok(crate::tensor_loader_safe::dequantize_for_golden(raw, n, t.id()))
    }
}

/// How a GPU decode kernel's uniform and output look. All kernels bind
/// (0) raw blocks as array<u32>, (1) output, (2) a 16-byte uniform, and run one
/// invocation per output element with workgroup_size 256.
#[derive(Clone, Debug)]
pub enum UniformMode {
    /// uniform.x = number of blocks
    Blocks,
    /// uniform.x = number of elements
    Elements,
}
#[derive(Clone, Debug, PartialEq)]
pub enum OutputMode {
    F32,
    F16,
}

#[derive(Clone, Debug)]
pub struct GpuKernel {
    pub ty: GgmlType,
    /// WGSL source file. The SPIR-V backend compiles it with naga unless
    /// `spirv_override` is set.
    pub wgsl: PathBuf,
    /// A prebuilt .spv (glslc, the SPIR-V builder, ...) with the same interface.
    pub spirv_override: Option<PathBuf>,
    pub entry: String,
    pub uniform: UniformMode,
    pub output: OutputMode,
}

/// The engine's standalone GPU decode kernels.
pub fn default_gpu_kernels(shader_dir: &Path) -> Vec<GpuKernel> {
    let k = |ty, file: &str, uniform, output| GpuKernel {
        ty,
        wgsl: shader_dir.join(file),
        spirv_override: None,
        entry: "main".into(),
        uniform,
        output,
    };
    vec![
        k(GgmlType::Q6_K, "dequant_q6k.wgsl", UniformMode::Blocks, OutputMode::F32),
        k(GgmlType::Q4_K, "dequant_q4km.wgsl", UniformMode::Blocks, OutputMode::F32),
        // dequant_iq4xs.wgsl is not registered: it is an unused prototype (24-byte
        // blocks, normalised codebook, `requires f16`) that no engine path loads.
        // The engine decodes IQ4_XS inside matvec_iq4xs*.wgsl.
    ]
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShaderLang {
    Wgsl,
    SpirV,
}

/// Compile WGSL to SPIR-V words with naga, validating on the way.
pub fn wgsl_to_spirv(src: &str) -> Result<Vec<u32>, String> {
    let module = naga::front::wgsl::parse_str(src).map_err(|e| format!("WGSL parse: {e}"))?;
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("naga validation: {e:?}"))?;
    naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
        .map_err(|e| format!("SPIR-V out: {e}"))
}

/// Parse and validate SPIR-V with naga (the same front end wgpu uses).
pub fn validate_spirv(words: &[u32]) -> Result<(), String> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = naga::front::spv::parse_u8_slice(&bytes, &naga::front::spv::Options::default())
        .map_err(|e| format!("SPIR-V parse: {e}"))?;
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("naga validation: {e:?}"))
}

pub fn read_spv(path: &Path) -> Result<Vec<u32>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() % 4 != 0 {
        return Err(format!("{}: not a whole number of SPIR-V words", path.display()));
    }
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Runs decode kernels through wgpu on whatever Vulkan adapter is selected
/// (set VK_ICD_FILENAMES to pick lavapipe, RADV or NVIDIA).
pub struct WgpuDecodeBackend {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_name: String,
    lang: ShaderLang,
    kernels: Vec<GpuKernel>,
}

impl WgpuDecodeBackend {
    pub fn new(lang: ShaderLang, kernels: Vec<GpuKernel>) -> Result<Self, String> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
            .ok_or("no Vulkan adapter (set VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json for lavapipe)")?;
        let al = adapter.limits();
        let need_f16 = kernels.iter().any(|k| k.output == OutputMode::F16);
        let mut features = wgpu::Features::empty();
        if need_f16 && adapter.features().contains(wgpu::Features::SHADER_F16) {
            features |= wgpu::Features::SHADER_F16;
        }
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: al.max_storage_buffer_binding_size,
            max_buffer_size: al.max_buffer_size,
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor { label: Some("quant_golden"), required_features: features, required_limits: limits, memory_hints: Default::default() },
            None,
        ))
        .map_err(|e| format!("request_device: {e}"))?;
        Ok(Self { device, queue, adapter_name: adapter.get_info().name, lang, kernels })
    }

    fn module(&self, k: &GpuKernel) -> Result<wgpu::ShaderModule, String> {
        let src = std::fs::read_to_string(&k.wgsl).map_err(|e| format!("{}: {e}", k.wgsl.display()))?;
        let source = match self.lang {
            ShaderLang::Wgsl => wgpu::ShaderSource::Wgsl(src.into()),
            ShaderLang::SpirV => {
                let words = match &k.spirv_override {
                    Some(p) => read_spv(p)?,
                    None => wgsl_to_spirv(&src)?,
                };
                validate_spirv(&words)?;
                wgpu::ShaderSource::SpirV(words.into())
            }
        };
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let m = self.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(k.ty.name()), source });
        if let Some(e) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(format!("shader module: {e}"));
        }
        Ok(m)
    }
}

impl DecodeBackend for WgpuDecodeBackend {
    fn name(&self) -> String {
        format!("gpu:{:?} on {}", self.lang, self.adapter_name)
    }

    fn decode(&self, t: GgmlType, raw: &[u8]) -> Result<Option<Vec<f32>>, String> {
        use wgpu::util::DeviceExt;
        let Some(k) = self.kernels.iter().find(|k| k.ty == t) else { return Ok(None) };
        let module = self.module(k)?;
        let n_blocks = raw.len() / t.block_bytes();
        let n = n_blocks * t.block_elems();
        let esz = if k.output == OutputMode::F16 { 2 } else { 4 };
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipe = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(t.name()),
            layout: None,
            module: &module,
            entry_point: Some(&k.entry),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut padded = raw.to_vec();
        padded.resize((raw.len() + 3) / 4 * 4 + 4, 0);
        let raw_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: &padded, usage: wgpu::BufferUsages::STORAGE });
        let out_bytes = ((n * esz + 3) / 4 * 4) as u64;
        let out = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: out_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let u0 = match k.uniform {
            UniformMode::Blocks => n_blocks as u32,
            UniformMode::Elements => n as u32,
        };
        let uni = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(&[u0, 0u32, 0, 0]), usage: wgpu::BufferUsages::UNIFORM });
        let read = self.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: out_bytes, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: raw_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: uni.as_entire_binding() },
            ],
        });
        if let Some(e) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(format!("pipeline/bind group (interface mismatch?): {e}"));
        }
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut p = enc.begin_compute_pass(&Default::default());
            p.set_pipeline(&pipe);
            p.set_bind_group(0, Some(&bg), &[]);
            p.dispatch_workgroups(((n + 255) / 256) as u32, 1, 1);
        }
        enc.copy_buffer_to_buffer(&out, 0, &read, 0, out_bytes);
        self.queue.submit(Some(enc.finish()));
        read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::Maintain::Wait);
        let bytes = read.slice(..).get_mapped_range().to_vec();
        let v = match k.output {
            OutputMode::F32 => bytemuck::cast_slice::<u8, f32>(&bytes)[..n].to_vec(),
            OutputMode::F16 => bytemuck::cast_slice::<u8, u16>(&bytes)[..n].iter().map(|&h| half::f16::from_bits(h).to_f32()).collect(),
        };
        Ok(Some(v))
    }
}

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
    let w = crate::loader::load(gguf, &crate::hardware::audit_system()).map_err(|e| format!("load {}: {e}", gguf.display()))?;
    let mut names: Vec<String> = tensors.to_vec();
    if names.is_empty() {
        let mut best: std::collections::HashMap<u32, (usize, String)> = Default::default();
        for (name, r) in &w.tensors {
            if GgmlType::from_id(r.quant_type).is_some() && best.get(&r.quant_type).map_or(true, |(s, _)| r.size > *s) {
                best.insert(r.quant_type, (r.size, name.clone()));
            }
        }
        names = best.into_values().map(|(_, n)| n).collect();
        names.sort();
    }
    let mut reports = vec![];
    for name in names {
        let region = w.tensors.get(&name).ok_or_else(|| format!("no tensor {name}"))?;
        let Some(t) = GgmlType::from_id(region.quant_type) else {
            println!("skip {name}: ggml type {} has no reference decoder yet", region.quant_type);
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
