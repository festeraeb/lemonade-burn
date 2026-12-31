//! Resident Q4_0 matrices and expert FFNs on one device (wgpu, or CUDA with the `cuda` feature).
//!
//! `Gpu` owns the compute client for the device chosen by `LB_CUDA_DEVICE` or `LB_WGPU_DEVICE`. A `GpuQ4Mat`
//! is a Q4_0 matrix uploaded once; `GpuExpert` is one SwiGLU expert (gate, up, down)
//! whose `ffn` runs three matvec launches and one `silu(g) * u` launch with the
//! intermediates staying on the device. Launches are asynchronous: `GpuExpert::launch`
//! returns the output handle and `Gpu::read_all` fetches a batch of outputs in one sync,
//! so a layer's resident experts cost one round trip, not one per expert.

use crate::{conv_decode_kernel, cube_count, matvec_dims, q4_0_gate_up_silu_kernel, q4_0_gate_up_silu_rows_kernel, q4_0_matvec_kernel, q4_0_matvec_rows_kernel, q4_0_repack_kernel, stream_fence_kernel, q4_0_routed_gate_up_silu_kernel, q4_0_routed_matvec_kernel, q6_k_matvec_kernel, repack_q4_0, repack_q6_k, QuantMat, REPACK_CUBE, THREADS};
use cubecl::bytes::Bytes;
use cubecl::client::Client;
use cubecl::prelude::*;
use cubecl::server::Handle;
use lb_ternary_gpu::pick_device;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Mutex;

/// Launch the prefill GEMM on `$gpu` with the kernel its card takes: the tensor-core form when
/// [`Gpu::tensor_cores`] (its input `$x` of `$n` f32 values converted to f16 first), else the f32
/// tiles. Every other argument is the same for both.
macro_rules! gemm_launch {
    ($gpu:expr, $count:expr, $dim:expr, $gq:expr, $gs:expr, $uq:expr, $us:expr, ($x:expr, $n:expr), $($arg:expr),+ $(,)?) => {
        if $gpu.tensor_cores {
            let xh = $gpu.to_f16(&$x, $n);
            crate::gemm::q4_0_gemm_tc_kernel::launch(&$gpu.client, $count, $dim, $gq, $gs, $uq, $us, BufferArg::from_raw_parts(xh, $n), $($arg),+, crate::gemm::tc_stage2())
        } else if $gpu.fp16_pipe {
            let xh = $gpu.to_f16(&$x, $n);
            crate::gemm::q4_0_gemm_h2_kernel::launch(&$gpu.client, $count, $dim, $gq, $gs, $uq, $us, BufferArg::from_raw_parts(xh, $n), $($arg),+, crate::gemm::h2_fold())
        } else if crate::gemm::gemm_v4() {
            crate::gemm::q4_0_gemm_v4_kernel::launch(&$gpu.client, $count, CubeDim::new_1d(128), $gq, $gs, $uq, $us, BufferArg::from_raw_parts($x.clone(), $n / 4), $($arg),+)
        } else {
            crate::gemm::q4_0_gemm_kernel::launch(&$gpu.client, $count, $dim, $gq, $gs, $uq, $us, BufferArg::from_raw_parts($x.clone(), $n), $($arg),+)
        }
    };
}

/// Most free buffers to keep per size. Decode reuses a handful of sizes, so this only caps
/// pathological growth (a long prefill with many distinct `m`).
/// Spare buffers too small for the batch that has begun may hold this much together before they go back to the card.
const OUTGROWN: usize = 128 << 20;
/// With less than this left on the card beside a new scratch buffer, the spare ones go back first.
const NEARLY_FULL: usize = 192 << 20;
const POOL_PER_SIZE: usize = 1024; // a recorded verify pass holds a whole stage of same-size temporaries (17 layers x several)

/// See [`Gpu::set_places`].
struct Places {
    args: Handle,
    len: usize,
    eps: f32,
    theta_scale: f32,
}

pub struct Gpu {
    pub client: Client,
    pub name: String,
    /// Largest prefill chunk (rows) this card's family is known to run safely (Vega 10: 128); `None` = no known limit.
    /// From the card profile's `LB_PREFILL_MAX_ROWS` (env overrides).
    pub max_batch_rows: Option<usize>,
    /// The card's tuning knobs: the matching profile (`lb-card-profile`, JSON per family) with env vars on top. Read a knob with [`Gpu::knob`].
    pub profile: lb_card_profile::Resolved,
    /// sysfs facts about the card (wgpu adapters with a PCI bus), read at open
    pub card: Option<lb_ternary_gpu::card_facts::CardFacts>,
    /// Units per cube for the matvec kernels (`LB_Q4_CUBE` overrides).
    pub cube_dim: usize,
    /// Reduce with `plane_sum` (device has subgroup ops); otherwise one output per cube.
    pub use_plane: bool,
    /// Plane (warp/wave) size range the driver reports.
    pub plane_size: (u32, u32),
    /// f16 tensor cores (cmma 16x16x16, f32 accumulate) reported by the runtime and planes of
    /// 32: the prefill GEMM takes `q4_0_gemm_tc_kernel` (`gemm.rs`). `LB_NO_TC=1` forces the f32
    /// GEMM on such a card (the A/B switch).
    pub tensor_cores: bool,
    /// fp16 multiplies at twice the fp32 rate and there are no tensor cores (sm_60, the P100): the
    /// prefill GEMM can take `q4_0_gemm_h2_kernel`. Opt-in (`LB_H2=1`): on the full model it failed the
    /// accuracy gate at fold 32 and is no faster than the f32 tiles at fold 8 (docs/PREFILL_SPLIT.md).
    pub fp16_pipe: bool,
    /// Recycled scratch buffers, keyed by byte size.
    free: Mutex<crate::spare::Spare<Handle>>,
    /// Scratch handed out since the last sync. Reusing one before the GPU has run would
    /// corrupt it, so these only return to `free` after `read_all` has synchronised.
    in_flight: Mutex<Vec<(usize, Handle)>>,
    /// Page-locked staging buffers the repack writes into directly (cuda runtime only; see
    /// `pinned.rs` for the measurement behind it). `None` on wgpu or with `LB_NO_PINNED=1`.
    #[cfg(feature = "cuda")]
    pinned: Option<crate::pinned::PinnedPool>,
    /// CUDA device index (driver order) when the cuda runtime is open; what the host-side
    /// driver calls (page-locking) need.
    #[cfg(feature = "cuda")]
    cuda_index: Option<usize>,
    /// Page-locked file mappings (`register_mapping`): a slice inside one is handed to the
    /// driver as it is, no host copy, and repacked on the device.
    #[cfg(feature = "cuda")]
    registered: Mutex<Vec<std::sync::Arc<crate::registered::HostRegistration>>>,
    /// File mappings the caller keeps alive (`register_mapping`, wgpu runtime): a slice inside one goes to
    /// the device write as a borrowed view, no host copy (see `borrowed.rs`).
    #[cfg(not(feature = "cuda"))]
    borrowed: Mutex<Vec<crate::borrowed::Mapping>>,
    /// Repack on the host even when the bytes are registered (`LB_HOST_REPACK=1`, or
    /// `set_host_repack`): the A/B switch for the device repack.
    host_repack: AtomicBool,
    /// Serve a miss's three matrices with three device calls instead of twelve
    /// (`upload_expert_batched`); `LB_NO_BATCH_MISS=1` or `set_batch_miss(false)` is the A/B
    /// switch back to one `create`, two `empty`s and a repack launch per matrix.
    batch_miss: AtomicBool,
    /// Small constant buffers (`dims`, kernel counts) keyed by their words. Every matrix of a
    /// shape shares one, so a miss uploads no tiny buffers (three per expert before).
    consts: Mutex<HashMap<Vec<u32>, Handle>>,
    /// Rotary places of a sequence with pictures: see [`Gpu::set_places`].
    places: Mutex<Option<Places>>,
    /// Output rows per plane for the Q4_0 kernels (D2): 4 (default since the 2026-11-07 P100
    /// measurement) or 8 = `q4_0_*_rows_kernel`, 1 = the one-row kernels. `LB_Q4_ROWS`; live
    /// through `set_q4_rows` for A/Bs.
    q4_rows: AtomicUsize,
    /// Stage the activation row in shared memory in the rows kernels (`LB_Q4_XSHARED=1`).
    q4_xshared: AtomicBool,
    /// ... only for matrices up to this many columns (`LB_Q4_XSHARED_MAX_COLS`, default 4096:
    /// 16 KB of shared memory; the 11776-wide dense down would take 46 KB of the 48).
    pub xshared_max_cols: usize,
    /// X7a: the math the Q4_0 rows kernels run in (`Q4_MATH_*`), per launch, live. Chosen at
    /// open by [`Q4Math::pick`] from the probed card and `LB_Q4_MATH`; `set_q4_math` switches it.
    q4_math: AtomicU32,
    /// Read prompts with half-precision products (`iqgemm_half`): `LB_Q4_HALF_READ=1`, or live through [`Gpu::set_half_read`].
    half_read: AtomicBool,
    /// What stays f32 all the same (`iqgemm_half::takes`): `LB_Q4_HALF_SKIP`.
    pub half_skip: u32,
    /// The f16 activations of those launches, one buffer that grows.
    half_buf: Mutex<Option<(usize, Handle)>>,
    /// CUDA compute capability `(major, minor)` of the card, when the cuda runtime is open.
    pub compute_capability: Option<(u32, u32)>,
    /// Diagnostic launch trace (`trace.rs`), off unless a caller starts it.
    pub trace: crate::trace::Trace,
    /// K-quant (qwen35) kernel choices, read once at open through the card profile (env on top). See [`KqTune`].
    pub kq: KqTune,
}

/// Kernel variants of the K-quant decode path (`kquant.rs`, used by lb-qwen35), each a named knob (env > card profile > default). The
/// defaults are what the engine ran before the P100 tuning of 2026-11-21 unless a variant measured faster on the P100 and not slower on the
/// RTX 2060 with token-identical output (docs/P100_KERNEL_TUNING.md).
#[derive(Clone, Debug)]
pub struct KqTune {
    /// `LB_QW_Q6_LG`: Q6_K matrices with fewer than 32 half blocks a row (2048 columns: output head, `attn_q`) run lane groups so no lane of
    /// the plane idles (`q6_k_native_rows_lg_kernel`); bit-identical to the rows4 kernel.
    pub q6_lg: bool,
    /// `LB_QW_ATTN_SPLIT`: the one-token attention (`qw_attention`, hd 256) as three launches over many cubes (scores per position, softmax per
    /// head, output per head x dim chunk x chain) instead of one cube per query head; bit-identical to the wide kernel.
    pub attn_split: bool,
    /// `LB_QW_ATTN_CUBES`: 256-unit cubes of the split scores kernel (rounded up to a multiple of the KV heads).
    pub attn_cubes: usize,
    /// `LB_QW_GU_R`: rows (of gate and of up) a plane takes in the routed gate+up Q5_K kernel (default 2).
    pub gu_r: usize,
    /// `LB_QW_DN_R`: rows a lane group takes in the routed down kernels (Q5_K / Q6_K), sharing its activation loads (default 1). Each row's
    /// arithmetic does not depend on it, so any value gives the same bits.
    pub dn_r: usize,
    /// `LB_QW_SH_FUSE`: the qwen35 shared expert's gate, up and SiLU product in one launch when both are Q8_0 (`GpuQ8Mat::gate_up_silu`);
    /// bit-identical.
    pub sh_fuse: bool,
    /// `LB_Q4_HEAD_NATIVE`: the qwen4 one-token path computes a Q5_K output head with the native-layout Q5_K kernel instead of the generic
    /// matvec of `iq.rs`. Both read the file's bytes, so it is one copy on the card. P100: 2880 -> 1033 us (docs/QWEN4.md round 17). Same
    /// products added in another order, so not the same bits.
    pub q4_head_native: bool,
}

impl KqTune {
    pub fn from_profile(p: &lb_card_profile::Resolved) -> Self {
        let on = |name: &str, default: bool| p.var(name).map(|v| { let v = v.trim(); !(v.is_empty() || v == "0" || v == "off") }).unwrap_or(default);
        KqTune {
            q6_lg: on("LB_QW_Q6_LG", false),
            attn_split: on("LB_QW_ATTN_SPLIT", false),
            attn_cubes: p.parse("LB_QW_ATTN_CUBES").unwrap_or(112),
            gu_r: p.parse::<usize>("LB_QW_GU_R").filter(|r| matches!(r, 1 | 2 | 4)).unwrap_or(2),
            dn_r: p.parse::<usize>("LB_QW_DN_R").filter(|r| matches!(r, 1 | 2 | 4 | 8)).unwrap_or(1),
            sh_fuse: on("LB_QW_SH_FUSE", false),
            q4_head_native: on("LB_Q4_HEAD_NATIVE", false),
        }
    }
}

/// Widest row the I8 math stages: 80 bytes of shared memory per 32 columns. The 11776-wide dense
/// down (29.5 KB, restaged by every cube) ran 1.8x SLOWER than f32 in rows_bench, so it stays f32.
pub const I8_MAX_COLS: usize = 4096;

/// `LB_Q4_ROWS`: 4 (default), 8, or 1 for the one-row kernels; anything else is the default.
/// Measured 2026-11-07 (docs/WORK_LOG.md): 1.29x end to end in the device decode on a P100,
/// 1.16x / 1.31x on the GTX 1070's distinct-expert stream (wgpu / cuda).
fn q4_rows_from(v: Option<String>) -> usize {
    match v.and_then(|v| v.trim().parse::<usize>().ok()) {
        Some(r @ (1 | 4 | 8)) => r,
        _ => 4,
    }
}

/// The device to open. `LB_CUDA_DEVICE=N` opens CUDA device N through the cubecl-cuda runtime,
/// counting in the driver's order (nvidia-smi's, not wgpu's `discrete:N` order); it needs the
/// `cuda` feature and is checked first so a CUDA run cannot silently fall through to wgpu.
/// Otherwise `LB_WGPU_DEVICE` picks a wgpu adapter (see `lb_ternary_gpu::pick_device`).
pub fn pick_cube_device() -> Result<cubecl::Device, String> {
    if let Ok(spec) = std::env::var("LB_CUDA_DEVICE") {
        let n: usize = spec.trim().parse().map_err(|_| format!("LB_CUDA_DEVICE {spec:?}: index must be a number"))?;
        return cubecl::Device::cuda(n).map_err(|e| format!("CUDA device {n}: {e} (build lb-q4-gpu with --features cuda; libcuda + libnvrtc on the library path)"));
    }
    #[cfg(feature = "hip")]
    if let Ok(spec) = std::env::var("LB_HIP_DEVICE") {
        let n: usize = spec.trim().parse().map_err(|_| format!("LB_HIP_DEVICE {spec:?}: index must be a number"))?;
        return cubecl::Device::rocm(n).map_err(|e| format!("HIP device {n}: {e} (libamdhip64 and libhiprtc on the library path?)"));
    }
    Ok(cubecl::Device::Wgpu(pick_device()?))
}

/// X7a: how a Q4_0 rows kernel does its arithmetic (see the notes at `Q4_MATH_F32` in lib.rs).
/// The weights on the device are the same whatever the math, so this is a launch-time choice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Q4Math {
    /// Reference: int-to-float dequant, f32 FMA.
    F32,
    /// F32 with the dequant done by a mantissa bit trick; bit-identical to F32.
    F32Magic,
    /// half2 dequant + `__hfma2` per block, f32 across blocks (Pascal sm_60: fast fp16, no dp4a).
    F16,
    /// int8 activations + `dp4a` on the nibbles (sm_61+ / Turing: dp4a; fp16 is slow on sm_61).
    Dp4a,
    /// K1: int8 activations quantised once per cube into shared memory, exact packed-integer
    /// products (no dp4a, no fp16; see the K1 notes in lib.rs). `LB_DD_I8=1` or `LB_Q4_MATH=i8`.
    I8,
}

impl Q4Math {
    pub const ALL: [Q4Math; 5] = [Q4Math::F32, Q4Math::F32Magic, Q4Math::F16, Q4Math::Dp4a, Q4Math::I8];

    pub fn code(self) -> u32 {
        match self {
            Q4Math::F32 => crate::Q4_MATH_F32,
            Q4Math::F32Magic => crate::Q4_MATH_F32M,
            Q4Math::F16 => crate::Q4_MATH_F16,
            Q4Math::Dp4a => crate::Q4_MATH_DP4A,
            Q4Math::I8 => crate::Q4_MATH_I8,
        }
    }

    pub fn from_code(c: u32) -> Self {
        match c {
            crate::Q4_MATH_F32M => Q4Math::F32Magic,
            crate::Q4_MATH_F16 => Q4Math::F16,
            crate::Q4_MATH_DP4A => Q4Math::Dp4a,
            crate::Q4_MATH_I8 => Q4Math::I8,
            _ => Q4Math::F32,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Q4Math::F32 => "f32",
            Q4Math::F32Magic => "f32m",
            Q4Math::F16 => "f16",
            Q4Math::Dp4a => "dp4a",
            Q4Math::I8 => "i8",
        }
    }

    /// `f32`, `f32m`, `f16`, `dp4a`; `None` for anything else (including `auto`).
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "f32" => Some(Q4Math::F32),
            "f32m" | "magic" => Some(Q4Math::F32Magic),
            "f16" | "half" => Some(Q4Math::F16),
            "dp4a" | "int8" => Some(Q4Math::Dp4a),
            "i8" | "q8" => Some(Q4Math::I8),
            _ => None,
        }
    }

    /// Whether the path gives the same f32 bits as the reference (the greedy sha must hold).
    pub fn exact(self) -> bool {
        matches!(self, Q4Math::F32 | Q4Math::F32Magic)
    }

    /// The card's fast math from its compute capability: sm_60 (P100) has 2x-rate fp16 and no
    /// dp4a -> F16; sm_61 (1070, P106, P40) has dp4a and 1/64-rate fp16 -> Dp4a; sm_62 (Jetson
    /// TX2) fast fp16, no dp4a -> F16; sm_70+ (Turing, Ampere, ...) dp4a -> Dp4a. Unknown (wgpu,
    /// no capability) -> F32.
    pub fn for_card(cc: Option<(u32, u32)>) -> Self {
        match cc {
            Some((6, 0)) | Some((6, 2)) => Q4Math::F16,
            Some((6, _)) => Q4Math::Dp4a,
            Some((m, _)) if m >= 7 => Q4Math::Dp4a,
            _ => Q4Math::F32,
        }
    }

    /// `LB_Q4_MATH`: unset or `f32` -> the reference (the default: every published sha was made
    /// with it); `auto` -> [`Q4Math::for_card`]; or `f32m`, `f16`, `dp4a` by name.
    pub fn pick(cc: Option<(u32, u32)>) -> Self {
        Self::pick_from(cc, std::env::var("LB_Q4_MATH").ok())
    }

    /// [`Q4Math::pick`] with the setting given (env or card profile). `LB_DD_I8` (env) still forces the int8 path.
    pub fn pick_from(cc: Option<(u32, u32)>, setting: Option<String>) -> Self {
        if std::env::var("LB_DD_I8").is_ok_and(|v| !v.is_empty() && v != "0") {
            return Q4Math::I8;
        }
        match setting {
            Some(v) if v.trim().eq_ignore_ascii_case("auto") => Self::for_card(cc),
            Some(v) => Self::parse(&v).unwrap_or_else(|| {
                eprintln!("lb-q4-gpu: LB_Q4_MATH={v:?} not understood (f32|f32m|f16|dp4a|i8|auto), using f32");
                Q4Math::F32
            }),
            None => Q4Math::F32,
        }
    }
}

/// Name of CUDA device `index` (driver order), from the driver.
#[cfg(feature = "cuda")]
pub fn cuda_device_name(index: usize) -> Option<String> {
    use cudarc::driver::result;
    result::init().ok()?;
    result::device::get_name(result::device::get(index as i32).ok()?).ok()
}

/// Compute capability of CUDA device `index` (driver order), from the driver.
#[cfg(feature = "cuda")]
fn cuda_compute_capability(index: usize) -> Option<(u32, u32)> {
    use cudarc::driver::{result, sys::CUdevice_attribute::*};
    // SAFETY: plain read-only driver queries on a valid device ordinal.
    unsafe {
        result::init().ok()?;
        let dev = result::device::get(index as i32).ok()?;
        let major = result::device::get_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR).ok()?;
        let minor = result::device::get_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR).ok()?;
        Some((major as u32, minor as u32))
    }
}

/// The card key and sysfs facts of the wgpu adapter `spec` names (`default` and unmatched specs give an unnamed key).
fn wgpu_card(spec: &str) -> (lb_card_profile::CardKey, Option<lb_ternary_gpu::card_facts::CardFacts>) {
    match lb_ternary_gpu::card_for_spec(spec) {
        Some((row, facts)) => {
            let key = lb_card_profile::CardKey { label: if row.bus.is_empty() { spec.to_string() } else { row.bus.clone() }, name: row.name.clone(), cuda_cc: None, pci: facts.as_ref().map(|f| (f.vendor, f.device)) };
            (key, facts)
        }
        None => (lb_card_profile::CardKey { label: spec.to_string(), name: "wgpu default adapter".into(), ..Default::default() }, None),
    }
}

/// Free bytes and size of the card at PCI address `bus`, out of the amdgpu driver's `mem_info_vram_*`. No such file (another maker, no
/// address known): `None`.
fn sysfs_memory(devices: &std::path::Path, bus: &str) -> Option<(usize, usize)> {
    if bus.is_empty() || bus.contains('/') {
        return None;
    }
    let read = |f: &str| std::fs::read_to_string(devices.join(bus).join(f)).ok()?.trim().parse::<usize>().ok();
    let (total, used) = (read("mem_info_vram_total")?, read("mem_info_vram_used")?);
    Some((total.saturating_sub(used), total))
}

#[cfg(test)]
mod sysfs_tests {
    #[test]
    fn a_card_is_asked_by_its_address_and_an_unknown_one_says_nothing() {
        let d = std::env::temp_dir().join(format!("sysfs-{}", std::process::id()));
        std::fs::create_dir_all(d.join("0000:b1:00.0")).unwrap();
        std::fs::write(d.join("0000:b1:00.0/mem_info_vram_total"), "12868124672\n").unwrap();
        std::fs::write(d.join("0000:b1:00.0/mem_info_vram_used"), "16527360\n").unwrap();
        assert_eq!(super::sysfs_memory(&d, "0000:b1:00.0"), Some((12_851_597_312, 12_868_124_672)));
        assert_eq!(super::sysfs_memory(&d, "0000:3d:00.0"), None);
        assert_eq!(super::sysfs_memory(&d, ""), None);
        assert_eq!(super::sysfs_memory(&d, "../0000:b1:00.0"), None);
        std::fs::remove_dir_all(&d).unwrap();
    }
}

/// f16 products at twice the f32 rate: sm_60 (P100), sm_62, and sm_70 up. The other Pascal cards (sm_61) run them at 1/64.
pub(crate) fn fast_half(cc: Option<(u32, u32)>) -> bool {
    cc.is_some_and(|c| c >= (6, 0) && c != (6, 1))
}

/// The first `bytes` bytes of what `h` covers: a read brings back all of its handle, so one row out of a buffer for 64 (the logits, 64 MB) took
/// 6 ms of a 23 ms pass. Rounded up to whole words; a handle already shorter stays as it is.
pub fn first_bytes(h: Handle, bytes: usize) -> Handle {
    let (have, want) = (h.size_in_used(), bytes.next_multiple_of(4) as u64);
    if have > want { h.offset_end(have - want) } else { h }
}

impl Gpu {
    /// The value of a card-profile knob for this card: the environment variable of that name, else the matched profile's value, else `None`
    /// (the caller's code default applies). Only knobs marked profile-capable in `lb_card_profile::KNOBS` come from a profile.
    pub fn knob(&self, name: &str) -> Option<String> {
        self.profile.var(name)
    }

    /// Open the device named by `LB_CUDA_DEVICE` or `LB_WGPU_DEVICE` (see `pick_cube_device`).
    pub fn open() -> Result<Self, String> {
        let dev = pick_cube_device()?;
        let hint = std::env::var("LB_CUDA_DEVICE").is_err().then(|| wgpu_card(&std::env::var("LB_WGPU_DEVICE").unwrap_or_default()));
        Self::open_device(dev, hint)
    }

    /// Open CUDA device `index` (driver order inside `CUDA_VISIBLE_DEVICES`), whatever
    /// `LB_CUDA_DEVICE` says: a second card in the same process (work-to-weights, in-box
    /// expert cards).
    #[cfg(feature = "cuda")]
    pub fn open_cuda(index: usize) -> Result<Self, String> {
        let dev = cubecl::Device::cuda(index).map_err(|e| format!("CUDA device {index}: {e}"))?;
        Self::open_device(dev, None)
    }

    /// Open HIP device `index` (ROCm's order inside `ROCR_VISIBLE_DEVICES`). `pci`: the card's address when the caller knows it
    /// (`0000:da:00.0`), so that the card's profile and facts are found as for the Vulkan runtime.
    #[cfg(feature = "hip")]
    pub fn open_hip(index: usize, pci: Option<&str>) -> Result<Self, String> {
        let dev = cubecl::Device::rocm(index).map_err(|e| format!("HIP device {index}: {e}"))?;
        Self::open_device(dev, pci.map(|p| wgpu_card(&format!("bus:{p}"))))
    }

    /// Open a wgpu adapter by spec (`discrete:N`, `name:<text>`, `bus:<pci id>`; see
    /// `lb_ternary_gpu::pick_device_spec`) whatever `LB_WGPU_DEVICE` says: a further card in the
    /// same process (in-box expert cards, a prefill card) on the Vulkan runtime.
    pub fn open_wgpu(spec: &str) -> Result<Self, String> {
        let dev = cubecl::Device::Wgpu(lb_ternary_gpu::pick_device_spec(spec)?);
        Self::open_device(dev, Some(wgpu_card(spec)))
    }

    /// `hint`: for a wgpu adapter, its key (name, PCI id) and sysfs facts; a CUDA card is keyed here from the driver (compute capability, name).
    fn open_device(dev: cubecl::Device, hint: Option<(lb_card_profile::CardKey, Option<lb_ternary_gpu::card_facts::CardFacts>)>) -> Result<Self, String> {
        let client = std::panic::catch_unwind(|| dev.client()).map_err(|_| format!("{dev:?}: no client (adapter missing, or its runtime failed to initialise)"))?;
        let props = client.properties();
        #[cfg(feature = "cuda")]
        let compute_capability = match &dev {
            cubecl::Device::Cuda(d) => cuda_compute_capability(d.index),
            _ => None,
        };
        #[cfg(not(feature = "cuda"))]
        let compute_capability: Option<(u32, u32)> = None;
        let (mut key, card) = match hint {
            Some((k, f)) => (k, f),
            None => (lb_card_profile::CardKey { label: format!("{dev:?}"), name: format!("{dev:?}"), ..Default::default() }, None),
        };
        #[cfg(feature = "cuda")]
        if let cubecl::Device::Cuda(d) = &dev {
            key.label = format!("cuda:{}", d.index);
            key.name = cuda_device_name(d.index).unwrap_or_else(|| key.name.clone());
        }
        key.cuda_cc = compute_capability;
        if let Some(f) = &card {
            eprintln!("lb-q4-gpu: {} {}", key.name, f.summary());
        }
        let profile = lb_card_profile::resolve(&key);
        let max_batch_rows = profile.parse::<usize>("LB_PREFILL_MAX_ROWS").filter(|r| *r > 0);
        let (mut pmin, mut pmax) = (props.hardware.plane_size_min, props.hardware.plane_size_max);
        let has_ops = props.features.plane.contains(cubecl::ir::features::Plane::Ops);
        // a range of widths (RDNA: 32 to 64): count what the kernels really get; `LB_PLANE_PROBE=0` keeps the reported range
        if has_ops && pmin != pmax && std::env::var("LB_PLANE_PROBE").map(|v| v != "0").unwrap_or(true) {
            match crate::plane_probe::measure(&client) {
                Ok(w) => {
                    eprintln!("lb-q4-gpu: planes of {pmin} to {pmax} reported, {w} measured");
                    (pmin, pmax) = (w, w);
                }
                Err(e) => eprintln!("lb-q4-gpu: planes of {pmin} to {pmax} reported, not narrowed: {e}"),
            }
        }
        let use_plane = has_ops && pmax > 0 && std::env::var("LB_NO_PLANE").is_err();
        // Default: two planes per cube, from the plane size the driver reports (wave32 NVIDIA/RDNA:
        // 64 units, wave64 Polaris/GCN: 128). Measured flat from 32 to 256 on a P100 (see
        // the commit message), so this only needs to be a whole number of planes.
        let mut cube_dim = profile.var("LB_Q4_CUBE").and_then(|v| v.parse().ok()).unwrap_or(if use_plane { 2 * pmax as usize } else { THREADS });
        if use_plane {
            // a whole number of planes, or `PLANE_DIM`-sized groups would straddle the cube
            let p = pmax as usize;
            cube_dim = cube_dim.div_ceil(p).max(1) * p;
        }
        let cube_dim = cube_dim.clamp(1, 256).next_power_of_two().min(256);
        #[cfg(feature = "cuda")]
        let pinned = match (&dev, std::env::var("LB_NO_PINNED").is_err()) {
            (cubecl::Device::Cuda(d), true) => match crate::pinned::PinnedPool::open(d.index) {
                Ok(p) => Some(p),
                Err(e) => {
                    eprintln!("lb-q4-gpu: pinned staging pool unavailable, uploads stay pageable: {e}");
                    None
                }
            },
            _ => None,
        };
        let half_read = fast_half(compute_capability) && profile.var("LB_Q4_HALF_READ").is_some_and(|v| !v.is_empty() && v != "0");
        let half_skip = profile.var("LB_Q4_HALF_SKIP").and_then(|v| v.parse().ok()).unwrap_or(0);
        let q4_math = Q4Math::pick_from(compute_capability, profile.var("LB_Q4_MATH"));
        let tensor_cores = {
            use cubecl::ir::{ElemType, FloatKind};
            let f16 = ElemType::Float(FloatKind::F16);
            let want = cubecl::ir::features::MmaConfig { a_type: f16, b_type: f16, cd_type: ElemType::Float(FloatKind::F32), m: 16, n: 16, k: 16 };
            props.features.matmul.cmma.contains(&want) && pmax == 32 && pmin == 32 && profile.var("LB_NO_TC").map(|v| v.is_empty() || v == "0").unwrap_or(true)
        };
        let profile_rows = profile.var("LB_Q4_ROWS");
        let fp16_pipe = !tensor_cores && compute_capability == Some((6, 0)) && profile.var("LB_H2").is_some_and(|v| !v.is_empty() && v != "0");
        let kq = KqTune::from_profile(&profile);
        Ok(Self {
            fp16_pipe,
            tensor_cores,
            client,
            name: format!("{dev:?}"),
            max_batch_rows,
            profile,
            card,
            cube_dim,
            use_plane,
            plane_size: (pmin, pmax),
            free: Mutex::new(Default::default()),
            in_flight: Mutex::new(Vec::new()),
            #[cfg(feature = "cuda")]
            pinned,
            #[cfg(feature = "cuda")]
            cuda_index: match &dev {
                cubecl::Device::Cuda(d) => Some(d.index),
                _ => None,
            },
            #[cfg(feature = "cuda")]
            registered: Mutex::new(Vec::new()),
            #[cfg(not(feature = "cuda"))]
            borrowed: Mutex::new(Vec::new()),
            host_repack: AtomicBool::new(std::env::var_os("LB_HOST_REPACK").is_some()),
            batch_miss: AtomicBool::new(std::env::var_os("LB_NO_BATCH_MISS").is_none()),
            consts: Mutex::new(HashMap::new()),
            places: Mutex::new(None),
            q4_rows: AtomicUsize::new(q4_rows_from(profile_rows)),
            q4_xshared: AtomicBool::new(std::env::var("LB_Q4_XSHARED").map(|v| v == "1").unwrap_or(false)),
            xshared_max_cols: std::env::var("LB_Q4_XSHARED_MAX_COLS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096),
            q4_math: AtomicU32::new(q4_math.code()),
            half_read: AtomicBool::new(half_read),
            half_skip,
            half_buf: Mutex::new(None),
            compute_capability,
            trace: Default::default(),
            kq,
        })
    }

    /// Whether prompts are read with half-precision products.
    pub fn half_read(&self) -> bool {
        self.half_read.load(Ordering::Relaxed)
    }

    /// Switch it, live. Stays off on a card whose f16 is slower than its f32; returns what is set.
    pub fn set_half_read(&self, on: bool) -> bool {
        let on = on && fast_half(self.compute_capability);
        self.half_read.store(on, Ordering::Relaxed);
        on
    }

    /// The f16 activation buffer, at least `bytes` long. Launches run in order on one queue, so all of them share it.
    pub(crate) fn half_buf(&self, bytes: usize) -> Handle {
        let mut b = self.half_buf.lock().expect("half buffer");
        match &*b {
            Some((n, h)) if *n >= bytes => h.clone(),
            _ => {
                let h = self.alloc(bytes);
                *b = Some((bytes, h.clone()));
                h
            }
        }
    }

    /// The math code the Q4_0 rows kernels are launched with (`Q4_MATH_*`; see [`Q4Math`]).
    /// Only the rows kernels (`LB_Q4_ROWS` 4 or 8, plane ops) have the variants; the one-row
    /// kernels are always f32.
    pub fn q4_math(&self) -> u32 {
        self.q4_math.load(Ordering::Relaxed)
    }

    /// The math as an enum.
    pub fn q4_math_kind(&self) -> Q4Math {
        Q4Math::from_code(self.q4_math())
    }

    /// Switch the Q4_0 rows kernels' math, live (the next launch uses it; queued work is not
    /// affected). The device bytes are the same for every math, so nothing is re-uploaded.
    pub fn set_q4_math(&self, m: Q4Math) {
        self.q4_math.store(m.code(), Ordering::Relaxed);
    }

    /// Rows per plane the Q4_0 kernels use (1 = the one-row kernels).
    pub fn q4_rows(&self) -> usize {
        self.q4_rows.load(Ordering::Relaxed)
    }

    /// Switch the Q4_0 kernels' rows per plane: 4 or 8 take the rows kernels, anything else the
    /// one-row ones. Live (an A/B in one process); a kernel already queued is unaffected.
    pub fn set_q4_rows(&self, r: usize) {
        self.q4_rows.store(if r == 4 || r == 8 { r } else { 1 }, Ordering::Relaxed);
    }

    pub fn q4_xshared(&self) -> bool {
        self.q4_xshared.load(Ordering::Relaxed)
    }

    pub fn set_q4_xshared(&self, on: bool) {
        self.q4_xshared.store(on, Ordering::Relaxed);
    }

    /// Rows per plane for a matrix of `rows` rows, or `None` for the one-row kernel (knob at 1,
    /// no plane ops, or rows not a multiple).
    fn rows_for(&self, rows: usize) -> Option<usize> {
        let r = self.q4_rows();
        (self.use_plane && (r == 4 || r == 8) && rows % r == 0).then_some(r)
    }

    /// The math code to launch a rows kernel with. `I8` stages the activation row per cube, so it
    /// needs every group of a cube to read one input row (`uniform`: one input row, or a routed
    /// launch whose rows-per-slot fill whole cubes) and a row that fits (`I8_MAX_COLS`); any other
    /// launch (prefill chunks, odd shapes) runs the f32 reference instead.
    fn math_for(&self, uniform: bool, cols: usize) -> u32 {
        let m = self.q4_math();
        if m == crate::Q4_MATH_I8 && !(uniform && cols % 32 == 0 && cols <= I8_MAX_COLS) {
            return crate::Q4_MATH_F32;
        }
        m
    }

    /// `(xshared, xlen)` kernel arguments for a launch with `math`: the I8 math stages `cols / 32`
    /// quantised blocks, the others the f32 row when `xsh`.
    fn x_stage(math: u32, xsh: bool, cols: usize) -> (bool, usize) {
        if math == crate::Q4_MATH_I8 {
            (false, cols / 32)
        } else {
            (xsh, if xsh { cols / 4 } else { 1 })
        }
    }

    /// Whether the rows kernel stages `x` in shared memory: one input row, narrow enough.
    fn xshared_for(&self, n_x_rows: usize, cols: usize) -> bool {
        self.q4_xshared() && n_x_rows == 1 && cols <= self.xshared_max_cols
    }

    /// Whether a miss's three matrices go up as one batch (see `batch_miss`).
    pub fn batch_miss(&self) -> bool {
        self.batch_miss.load(Ordering::Relaxed)
    }

    /// Switch the batched miss path on or off (A/B switch; live).
    pub fn set_batch_miss(&self, on: bool) {
        self.batch_miss.store(on, Ordering::Relaxed);
    }

    /// Whether registered bytes are repacked on the host (see `host_repack`).
    pub fn host_repack(&self) -> bool {
        self.host_repack.load(Ordering::Relaxed)
    }

    /// Three Q4_0 matrices of one expert in **three** device calls: one `create_tensors` DMAs
    /// the three raw slices out of the page-locked mapping into one allocation, one
    /// `empty_tensors` reserves the packed words of all three, and one repack launch covers the
    /// lot (three launches if the allocator did not place the raw slices back to back). Each
    /// matrix then owns an offset view of the shared `qs`/`sc` buffers, which the kernels read
    /// exactly as they read a buffer of their own.
    ///
    /// Why: a miss paid twelve calls (`create`, two `empty`s and a launch per matrix), and the
    /// three `create`s alone measured 0.59 ms for 5.3 MB on c2 where the bus time is 0.47 ms
    /// (`docs/WORK_LOG.md`, 2026-11-03). `None` when the fast path does not apply (not all
    /// registered, odd or unequal block counts, host repack or batching switched off): the
    /// caller takes the per-matrix path.
    #[cfg(feature = "cuda")]
    fn upload_expert_batched(&self, mats: [&QuantMat<'_>; 3]) -> Option<[GpuQ4Mat; 3]> {
        use cubecl::server::MemoryLayoutDescriptor;
        if !self.batch_miss() || self.host_repack() {
            return None;
        }
        let nb = mats[0].rows * (mats[0].cols / 32);
        if nb == 0 || nb % 2 != 0 {
            return None;
        }
        for m in mats {
            if m.ty != lb_gguf::GgmlType::Q4_0 || m.cols % 32 != 0 || m.rows * (m.cols / 32) != nb {
                return None;
            }
        }
        let raw_len = nb * 18;
        let mut descs = Vec::with_capacity(3);
        for m in mats {
            let raw = self.registered_slice(&m.bytes[..raw_len])?;
            descs.push((MemoryLayoutDescriptor::contiguous([raw_len].into(), 1), raw));
        }
        let (n_qs, n_sc) = (nb * 4, nb / 2);
        // one submission, one allocation, three DMAs
        let raws = self.client.create_tensors(descs);
        // one submission, one allocation, for the six packed outputs
        let outs = self.client.empty_tensors(vec![
            MemoryLayoutDescriptor::contiguous([3 * n_qs * 4].into(), 1),
            MemoryLayoutDescriptor::contiguous([3 * n_sc * 4].into(), 1),
        ]);
        let (qs_all, sc_all) = (outs[0].memory.clone(), outs[1].memory.clone());
        let n = self.const_u32(&[(3 * n_sc) as u32]);
        let off = |h: &Handle| h.offset_start.unwrap_or(0);
        let back_to_back = (1..3).all(|i| off(&raws[i].memory) == off(&raws[0].memory) + (i * raw_len) as u64);
        if back_to_back {
            // one view over the three raw slices: start at the first, end where the last ends
            let mut span = raws[0].memory.clone();
            span.offset_end = raws[2].memory.offset_end;
            unsafe {
                q4_0_repack_kernel::launch(
                    &self.client,
                    cube_count(3 * n_sc, REPACK_CUBE),
                    CubeDim::new_1d(REPACK_CUBE as u32),
                    BufferArg::from_raw_parts(span, 3 * raw_len / 4),
                    BufferArg::from_raw_parts(qs_all.clone(), 3 * n_qs),
                    BufferArg::from_raw_parts(sc_all.clone(), 3 * n_sc),
                    BufferArg::from_raw_parts(n, 1),
                );
            }
        } else {
            let n1 = self.const_u32(&[n_sc as u32]);
            for i in 0..3 {
                let qs_i = qs_all.clone().offset_start((i * n_qs * 4) as u64).offset_end(((2 - i) * n_qs * 4) as u64);
                let sc_i = sc_all.clone().offset_start((i * n_sc * 4) as u64).offset_end(((2 - i) * n_sc * 4) as u64);
                unsafe {
                    q4_0_repack_kernel::launch(
                        &self.client,
                        cube_count(n_sc, REPACK_CUBE),
                        CubeDim::new_1d(REPACK_CUBE as u32),
                        BufferArg::from_raw_parts(raws[i].memory.clone(), raw_len / 4),
                        BufferArg::from_raw_parts(qs_i, n_qs),
                        BufferArg::from_raw_parts(sc_i, n_sc),
                        BufferArg::from_raw_parts(n1.clone(), 1),
                    );
                }
            }
        }
        let mut out = Vec::with_capacity(3);
        for (i, m) in mats.iter().enumerate() {
            let qs = qs_all.clone().offset_start((i * n_qs * 4) as u64).offset_end(((2 - i) * n_qs * 4) as u64);
            let sc = sc_all.clone().offset_start((i * n_sc * 4) as u64).offset_end(((2 - i) * n_sc * 4) as u64);
            let dims = matvec_dims(m.rows, m.cols);
            out.push(GpuQ4Mat { rows: m.rows, cols: m.cols, row_bytes: m.row_bytes(), n_qs, n_sc, qs, sc, dims: self.const_u32(&dims) });
        }
        // `raws` drops here: the raw allocation is released once the stream is past the repack
        let (d, u, g) = (out.pop()?, out.pop()?, out.pop()?);
        Some([g, u, d])
    }

    /// X7b on the device: IQ4_XS bytes (`raw`, whole super-blocks, already on the device) ->
    /// Q4_0 words in the device layout, encoded like the host transcode (plain by default,
    /// the scale search with `LB_TRANSCODE_SEARCH=1`). Returns
    /// `((qs, n_qs), (sc, n_sc))` as `upload_q4_0` does. `n_super` super-blocks = 8 * n_super
    /// Q4_0 blocks.
    pub fn transcode_iq4_xs_on_device(&self, raw: &Handle, n_super: usize) -> ((Handle, usize), (Handle, usize)) {
        self.transcode_iq4_xs_on_device_with(raw, n_super, crate::transcode::search_enabled())
    }

    /// As [`Self::transcode_iq4_xs_on_device`], with the encoder chosen explicitly (`search`).
    pub fn transcode_iq4_xs_on_device_with(&self, raw: &Handle, n_super: usize, search: bool) -> ((Handle, usize), (Handle, usize)) {
        let n_blocks = 8 * n_super;
        let (n_qs, n_sc) = (n_blocks * 4, n_blocks / 2);
        let qs = self.alloc(n_qs * 4);
        let sc = self.alloc(n_sc * 4);
        let levels: Vec<f32> = lb_gguf::types::IQ4_LEVELS.iter().map(|&l| l as f32).collect();
        let lv = self.upload_f32(&levels);
        let n = self.const_u32(&[n_sc as u32]);
        unsafe {
            crate::iq4_xs_to_q4_0_kernel::launch(
                &self.client,
                cube_count(n_sc, crate::TRANSCODE_CUBE),
                CubeDim::new_1d(crate::TRANSCODE_CUBE as u32),
                BufferArg::from_raw_parts(raw.clone(), n_super * 34),
                BufferArg::from_raw_parts(lv, 16),
                BufferArg::from_raw_parts(qs.clone(), n_qs),
                BufferArg::from_raw_parts(sc.clone(), n_sc),
                BufferArg::from_raw_parts(n, 1),
                search,
            );
        }
        ((qs, n_qs), (sc, n_sc))
    }

    /// A device buffer holding exactly `words`, shared by every caller asking for the same
    /// words (kernel `dims` and counts). Never freed: there are a few dozen distinct ones.
    pub fn const_u32(&self, words: &[u32]) -> Handle {
        let mut c = self.consts.lock().expect("consts");
        if let Some(h) = c.get(words) {
            return h.clone();
        }
        let h = self.upload_u32(words.to_vec());
        c.insert(words.to_vec(), h.clone());
        h
    }

    /// The rotary places (time, row, column) of the cells `first ..`, for a sequence with pictures: until it is taken back with `None` every
    /// kernel that rotates starts pair `i` of cell `c` from part `i % 3` of that cell's place instead of from `c`. Without it (all text)
    /// the kernels are compiled as if this did not exist. `first` lies at or before the block of the first token's indexer key.
    pub fn set_places(&self, p: Option<(usize, &[[u32; 3]], f32, f32)>) {
        *self.places.lock().expect("places") = p.map(|(first, at, eps, theta_scale)| {
            let mut v = Vec::with_capacity(3 + at.len() * 3);
            v.extend([eps, theta_scale, first as f32]);
            v.extend(at.iter().flatten().map(|&x| x as f32));
            Places { len: v.len(), args: self.upload_u32(v.iter().map(|x| x.to_bits()).collect()), eps, theta_scale }
        });
    }

    /// The float arguments of a rotating kernel, their number, and whether they carry places.
    pub(crate) fn rope_args(&self, eps: f32, theta_scale: f32) -> (Handle, usize, bool) {
        if let Some(p) = &*self.places.lock().expect("places") {
            assert!(p.eps == eps && p.theta_scale == theta_scale, "places were set for another rotation");
            return (p.args.clone(), p.len, true);
        }
        (self.const_f32(&[eps, theta_scale]), 2, false)
    }

    /// Repack Q4_0 on the host even for registered bytes (A/B switch; see `host_repack`).
    pub fn set_host_repack(&self, on: bool) {
        self.host_repack.store(on, Ordering::Relaxed);
    }

    /// Page-lock a read-only file mapping with the driver (`cuMemHostRegister`, read-only), so
    /// that every later `upload_q4_0` of a slice inside it DMAs the raw bytes straight out of
    /// the page cache and repacks on the device: no host copy, no host repack. Returns the
    /// bytes locked. Measured on c2 GPU2 (P100, driver 580): 48 ms per GB to register, then
    /// 11.2 GB/s per 1.77 MB slice against 4.6-4.9 GB/s from the unregistered mapping.
    ///
    /// # Safety
    /// `map` must stay mapped and unchanged for as long as this `Gpu` lives: uploads keep a
    /// raw pointer into it and the driver reads from it asynchronously. A `memmap2::Mmap` the
    /// caller holds for the model's lifetime satisfies this.
    #[cfg(feature = "cuda")]
    pub unsafe fn register_mapping(&self, map: &[u8]) -> Result<usize, String> {
        let dev = self.cuda_index.ok_or("register_mapping: not a CUDA device")?;
        // SAFETY: forwarded to the caller's contract.
        let reg = unsafe { crate::registered::HostRegistration::shared(dev, map)? };
        let n = reg.len();
        self.registered.lock().expect("registered").push(reg);
        Ok(n)
    }

    /// wgpu runtime: remember `map` so expert writes borrow slices of it instead of copying them first.
    ///
    /// # Safety
    /// `map` must stay mapped, unmodified, for as long as this `Gpu` is used.
    #[cfg(not(feature = "cuda"))]
    pub unsafe fn register_mapping(&self, map: &[u8]) -> Result<usize, String> {
        if std::env::var_os("LB_NO_BORROW").is_some() {
            return Ok(0);
        }
        self.borrowed.lock().expect("borrowed").push(crate::borrowed::Mapping { start: map.as_ptr() as usize, len: map.len() });
        Ok(map.len())
    }

    /// `bytes` as borrowed `Bytes` when they lie inside a registered mapping.
    #[cfg(not(feature = "cuda"))]
    fn registered_slice(&self, bytes: &[u8]) -> Option<Bytes> {
        let regs = self.borrowed.lock().expect("borrowed");
        regs.iter().find(|r| r.contains(bytes)).map(|_| crate::borrowed::bytes_of(bytes))
    }

    /// Bytes page-locked by `register_mapping` so far (0 without the cuda runtime).
    pub fn registered_bytes(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.registered.lock().expect("registered").iter().map(|r| r.len()).sum()
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    /// `bytes` as driver-ready `Bytes` when they lie inside a registered mapping.
    #[cfg(feature = "cuda")]
    fn registered_slice(&self, bytes: &[u8]) -> Option<Bytes> {
        let regs = self.registered.lock().expect("registered");
        let reg = regs.iter().find(|r| r.contains(bytes))?;
        Some(crate::registered::RegisteredSlice::bytes(reg.clone(), bytes))
    }

    /// The registration holding `bytes`, for benches that build the raw `Bytes` themselves.
    #[cfg(feature = "cuda")]
    pub fn registration_of(&self, bytes: &[u8]) -> Option<std::sync::Arc<crate::registered::HostRegistration>> {
        self.registered.lock().expect("registered").iter().find(|r| r.contains(bytes)).cloned()
    }

    /// Whether `upload_q4_0` of these bytes would take the zero-copy device-repack path.
    pub fn is_registered(&self, bytes: &[u8]) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.registered.lock().expect("registered").iter().any(|r| r.contains(bytes))
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = bytes;
            false
        }
    }

    /// Outputs one cube produces with the current cube size and reduction.
    pub fn per_cube(&self) -> usize {
        if self.use_plane { self.cube_dim / (self.plane_size.1 as usize).max(1) } else { 1 }
    }

    pub fn upload_f32(&self, x: &[f32]) -> Handle {
        self.alloc_from(Bytes::from_elems(x.to_vec()))
    }

    /// Overwrite a device buffer with `x` in place (stream-ordered after what is queued).
    pub fn write_f32(&self, h: &Handle, x: &[f32]) {
        self.client.write(h, Bytes::from_elems(x.to_vec()));
    }

    /// Read one buffer as the runtime gives it (pinned memory on CUDA, no copy), then recycle this round's scratch: for [`Gpu::write_bytes`] on another card.
    pub fn read_bytes(&self, h: &Handle) -> Result<Bytes, String> {
        let b = self.client.read(vec![h.clone()]).map_err(|e| format!("GPU read failed: {e:?}"))?.remove(0);
        self.recycle();
        Ok(b)
    }

    pub fn write_bytes(&self, h: &Handle, b: Bytes) {
        self.client.write(h, b);
    }

    /// [`Gpu::write_f32`] taking the values by value: no second host copy.
    pub fn write_f32_owned(&self, h: &Handle, x: Vec<f32>) {
        self.client.write(h, Bytes::from_elems(x));
    }

    /// Put an owned, typed buffer on the device without copying it on the host first.
    ///
    /// `Client::create_from_slice` copies the blob **twice** before any backend sees it:
    /// `slice.to_vec()`, and then `Bytes::from_bytes_vec(data.to_vec())` inside
    /// `do_create_from_slices` on a vector it already owns (cubecl-runtime 0.11.3
    /// `client.rs`). Above the malloc mmap threshold each fresh allocation also page-faults,
    /// which is why our measured host-to-device rate got *worse* with blob size. `create`
    /// takes `Bytes` as it is, and `Bytes::from_elems` erases the element type of a `Vec`
    /// without touching the data, so a repacked `Vec<u32>` reaches the device uncopied.
    pub fn upload_u32(&self, v: Vec<u32>) -> Handle {
        self.alloc_from(Bytes::from_elems(v))
    }

    /// Whether uploads can be written straight into page-locked memory (`upload_u32_with`,
    /// `upload_q4_0`); false on wgpu, with `LB_NO_PINNED=1`, or when the pool failed to open.
    pub fn has_pinned(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.pinned.is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    /// Bytes the pinned pool has page-locked so far (0 without one). A pool at its cap hands
    /// out nothing and uploads silently take the pageable path, so a bench prints this.
    pub fn pinned_allocated(&self) -> usize {
        #[cfg(feature = "cuda")]
        {
            self.pinned.as_ref().map(|p| p.allocated()).unwrap_or(0)
        }
        #[cfg(not(feature = "cuda"))]
        {
            0
        }
    }

    /// A page-locked buffer for `n` words from the pool (cuda runtime), or `None`: lets a
    /// caller time the fill and the upload apart (`upload_pinned`). `upload_u32_with` is the
    /// one-call form.
    #[cfg(feature = "cuda")]
    pub fn take_pinned(&self, n: usize) -> Option<crate::pinned::PinnedBuf> {
        self.pinned.as_ref().and_then(|p| p.take(n * 4))
    }

    /// Upload a buffer from `take_pinned`: the DMA runs straight from it.
    #[cfg(feature = "cuda")]
    pub fn upload_pinned(&self, buf: crate::pinned::PinnedBuf) -> Handle {
        self.alloc_from(buf.into_bytes())
    }

    /// `n` words produced by `fill`, uploaded from page-locked memory when the pool has it
    /// (no host copy between `fill` and the DMA), else from a fresh `Vec` as `upload_u32`.
    /// `fill` must assign every word: the buffer it gets may hold a previous upload.
    pub fn upload_u32_with(&self, n: usize, fill: impl FnOnce(&mut [u32])) -> Handle {
        #[cfg(feature = "cuda")]
        if let Some(mut buf) = self.pinned.as_ref().and_then(|p| p.take(n * 4)) {
            fill(buf.as_mut_u32());
            return self.alloc_from(buf.into_bytes());
        }
        let mut v = vec![0u32; n];
        fill(&mut v);
        self.upload_u32(v)
    }

    /// Repack `n_blocks` Q4_0 blocks and upload the device layout: `(qs, sc)` handles with
    /// their word counts. The repack writes into page-locked memory when the pool has it, so
    /// the only copy is the DMA; otherwise into `Vec`s, as before.
    pub fn upload_q4_0(&self, bytes: &[u8], n_blocks: usize) -> ((Handle, usize), (Handle, usize)) {
        let (n_qs, n_sc) = (n_blocks * 4, n_blocks.div_ceil(2).max(1));
        // zero-copy: raw bytes from the page-locked mapping, repacked by the device. An even
        // block count keeps the raw buffer 4-byte aligned (the kernel reads word pairs).
        #[cfg(feature = "cuda")]
        if n_blocks > 0 && n_blocks % 2 == 0 && !self.host_repack.load(Ordering::Relaxed) {
            if let Some(raw) = self.registered_slice(&bytes[..n_blocks * 18]) {
                let raw = self.alloc_from(raw);
                return self.repack_on_device(raw, n_blocks);
            }
        }
        #[cfg(feature = "cuda")]
        if let Some(pool) = self.pinned.as_ref() {
            if let (Some(mut qs), Some(mut sc)) = (pool.take(n_qs * 4), pool.take(n_sc * 4)) {
                crate::repack_q4_0_into(bytes, n_blocks, qs.as_mut_u32(), sc.as_mut_u32());
                return ((self.alloc_from(qs.into_bytes()), n_qs), (self.alloc_from(sc.into_bytes()), n_sc));
            }
        }
        let (qs, sc) = crate::repack_q4_0(bytes, n_blocks);
        ((self.upload_u32(qs), n_qs), (self.upload_u32(sc), n_sc))
    }

    /// Repack `n_blocks` (even) raw Q4_0 blocks already on the device (`raw`: their
    /// `n_blocks * 18` file bytes) into fresh `qs`/`sc` buffers with [`q4_0_repack_kernel`].
    /// Any runtime. The raw buffer is released when `raw` drops.
    pub fn repack_on_device(&self, raw: Handle, n_blocks: usize) -> ((Handle, usize), (Handle, usize)) {
        assert!(n_blocks > 0 && n_blocks % 2 == 0, "device repack needs an even block count, got {n_blocks}");
        let (n_qs, n_sc) = (n_blocks * 4, n_blocks / 2);
        let qs = self.alloc(n_qs * 4);
        let sc = self.alloc(n_sc * 4);
        let n = self.const_u32(&[n_sc as u32]);
        unsafe {
            q4_0_repack_kernel::launch(
                &self.client,
                cube_count(n_sc, REPACK_CUBE),
                CubeDim::new_1d(REPACK_CUBE as u32),
                BufferArg::from_raw_parts(raw, n_blocks * 18 / 4),
                BufferArg::from_raw_parts(qs.clone(), n_qs),
                BufferArg::from_raw_parts(sc.clone(), n_sc),
                BufferArg::from_raw_parts(n, 1),
            );
        }
        ((qs, n_qs), (sc, n_sc))
    }

    /// Upload the raw file bytes of `n_blocks` (even) Q4_0 blocks through the ordinary path
    /// and repack on the device: the any-runtime form of the zero-copy path, for tests and
    /// for sources that are not a registered mapping.
    pub fn upload_q4_0_raw(&self, bytes: &[u8], n_blocks: usize) -> ((Handle, usize), (Handle, usize)) {
        let words: Vec<u32> = bytes[..n_blocks * 18].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let raw = self.upload_u32(words);
        self.repack_on_device(raw, n_blocks)
    }

    /// Read `n` u32 words of a buffer back (synchronises).
    pub fn read_u32(&self, h: &Handle, n: usize) -> Result<Vec<u32>, String> {
        let bytes = self.client.read(vec![first_bytes(h.clone(), n * 4)]).map_err(|e| format!("GPU read failed: {e:?}"))?;
        Ok(u32::from_bytes(&bytes[0])[..n].to_vec())
    }

    /// Copy a device buffer of f32 to another `Gpu` of the same runtime, **device to device and
    /// stream ordered on both sides** when the runtime has a transport between its devices
    /// (cubecl-cuda: NCCL send/recv on the communication streams, the receiving stream waits on
    /// the device; no host sync). Without one cubecl copies through the host (synchronously):
    /// [`Gpu::device_transport`] says which.
    pub fn copy_to(&self, h: &Handle, dst: &Gpu) -> Handle {
        let mut c = self.client.clone();
        c.to_client(h.clone(), &dst.client, cubecl::ir::ElemType::Float(cubecl::ir::FloatKind::F32))
    }

    /// Whether [`Gpu::copy_to`] goes device to device (cubecl-cuda with NCCL loadable).
    pub fn device_transport(&self) -> bool {
        self.client.has_device_transport()
    }

    /// Wait for this device and recycle the scratch handed out since its last read: the end of
    /// a token for a card that never reads in the middle of one (in-box expert cards).
    pub fn sync_recycle(&self) -> Result<(), String> {
        self.sync()?;
        self.recycle();
        Ok(())
    }

    /// `x` (`n` f32) as a new f16 scratch buffer (`n` halves), for the tensor-core GEMM's input.
    pub fn to_f16(&self, x: &Handle, n: usize) -> Handle {
        let y = self.scratch(n.div_ceil(2) * 4);
        unsafe {
            crate::gemm::f32_to_f16_kernel::launch(
                &self.client,
                cube_count(n, 256),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(x.clone(), n),
                BufferArg::from_raw_parts(y.clone(), n),
                BufferArg::from_raw_parts(self.upload_u32(vec![n as u32]), 1),
            );
        }
        y
    }

    /// Start a launch trace: `device` brackets every launch with events (device time per launch).
    pub fn trace_start(&self, device: bool) {
        self.trace.start(device);
        if device {
            self.trace.set_window(self.client.profile_start().ok());
        }
    }

    /// Stop the trace and take its rows (closes the open event window, waits for the device).
    pub fn trace_take(&self) -> Vec<crate::trace::Row> {
        if let Some(w) = self.trace.take_window() {
            self.client.profile_abandon(w);
        }
        self.trace.take()
    }

    /// Trace hook, called right after a kernel launch is queued (`trace.rs`): free when off.
    #[inline]
    pub fn tr(&self, name: &'static str, tag: usize) {
        if self.trace.is_on() {
            let dur = if self.trace.sync_mode() {
                // close the window that opened before this launch, open the next one
                let d = self.trace.take_window().and_then(|w| self.client.profile_end(w).ok());
                self.trace.set_window(self.client.profile_start().ok());
                d
            } else {
                None
            };
            self.trace.push(name, tag, dur);
        }
    }

    /// Wait for everything submitted so far (a timing fence).
    pub fn sync(&self) -> Result<(), String> {
        cubecl::future::block_on(self.client.sync()).map_err(|e| format!("GPU sync failed: {e:?}"))
    }

    /// Whether this is the CUDA runtime (f32 subnormals kept, so `fp4::nv_multi` may use them).
    pub fn is_cuda(&self) -> bool {
        self.profile.key.cuda_cc.is_some()
    }

    /// Whether a buffer of `bytes` gets a card allocation of its own. CubeCL's pool carves pages the size of the largest buffer it ever served:
    /// with a layer's experts (over 500 MB) in it, one more small buffer can take a page of 563 MiB, which a card that is nearly full does not have.
    /// Bytes free on the card now and its size: from the driver (CUDA), from the kernel (AMD, whatever runtime works on it); `None` elsewhere.
    /// Allocations still in the queue are not in it: sync first.
    pub fn free_memory(&self) -> Option<(usize, usize)> {
        #[cfg(feature = "cuda")]
        if let Some(i) = self.cuda_index {
            use cudarc::driver::result;
            // SAFETY: the primary context of a valid device, retained while it is asked, made current on this thread as every host-side call here
            // does (CubeCL sets its own before each of its calls), and released again.
            return unsafe {
                let dev = result::device::get(i as i32).ok()?;
                let ctx = result::primary_ctx::retain(dev).ok()?;
                let r = result::ctx::set_current(ctx).and_then(|_| result::mem_get_info()).ok();
                let _ = result::primary_ctx::release(dev);
                r
            };
        }
        sysfs_memory(std::path::Path::new("/sys/bus/pci/devices"), &self.profile.key.label)
    }

    /// Give the scratch buffers nothing uses back to the card.
    pub fn free_spare(&self) {
        let _ = self.sync();
        self.in_flight.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *self.free.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        let _ = self.client.memory_cleanup();
        let _ = self.sync();
    }

    fn alone(&self, bytes: usize) -> bool {
        bytes >= 1 << 20 && self.is_cuda()
    }

    /// An uninitialised buffer; see [`alone`](Self::alone) for the large ones, which go back to the card as soon as the last handle is dropped.
    pub fn alloc(&self, bytes: usize) -> Handle {
        if self.alone(bytes) { self.client.memory_dedicated_allocation((), |_| self.client.empty(bytes)) } else { self.client.empty(bytes) }
    }

    /// [`alloc`](Self::alloc) holding `data`.
    pub fn alloc_from(&self, data: Bytes) -> Handle {
        if self.alone(data.len()) { self.client.memory_dedicated_allocation(data, |d| self.client.create(d)) } else { self.client.create(data) }
    }

    /// A scratch buffer of `bytes`, reusing a recycled one when one is free.
    ///
    /// `GpuQ4Mat::launch` and `GpuExpert::launch` allocated a fresh buffer for every
    /// intermediate, which in decode is about four allocations per resident expert, so
    /// hundreds a token. Sizes repeat exactly, so recycling removes essentially all of them.
    /// A larger one serves a smaller request (its end stays unused), and the ones a longer batch has outgrown go back to the
    /// card: see [`crate::spare`].
    pub fn scratch(&self, bytes: usize) -> Handle {
        let mut free = self.free.lock().expect("scratch pool");
        let (size, h) = match free.take(bytes) {
            Some(x) => x,
            None => {
                if std::env::var("LB_SCRATCH_LOG").is_ok() {
                    eprintln!("scratch pool miss: {bytes} bytes");
                }
                if bytes >= 1 << 20 && free.drop_outgrown(bytes, OUTGROWN) {
                    // refused while a graph is recorded: then they go with the next one
                    let _ = self.client.memory_cleanup();
                }
                // the card is nearly full: what is only kept for later goes first
                if bytes >= 1 << 20 && free.len() > 0 && self.free_memory().is_some_and(|(f, _)| f < bytes + NEARLY_FULL) {
                    *free = Default::default();
                    let _ = self.client.memory_cleanup();
                }
                (bytes, self.alloc(bytes))
            }
        };
        drop(free);
        self.in_flight.lock().expect("scratch pool").push((size, h.clone()));
        if size > bytes { h.offset_end((size - bytes) as u64) } else { h }
    }

    /// Take every scratch handle handed out since the last recycle, without recycling them: a
    /// captured graph keeps writing these exact buffers on every replay, so they must never go
    /// back to the pool (`device_decode.rs`, `LB_DD_GRAPH`).
    pub fn take_in_flight(&self) -> Vec<Handle> {
        std::mem::take(&mut *self.in_flight.lock().expect("scratch pool")).into_iter().map(|(_, h)| h).collect()
    }

    /// The device stream the calling thread's work goes to (cubecl gives every OS thread its own).
    /// A captured graph replays on the stream it was recorded on, so it is only valid for this key.
    pub fn stream_key(&self) -> u64 {
        cubecl_environment::stream::StreamId::current().value
    }

    /// Return every scratch buffer handed out since the last sync. Only safe once the
    /// device has finished with them, which is why `read_all` is the one caller.
    pub fn recycle(&self) {
        let taken: Vec<(usize, Handle)> = std::mem::take(&mut *self.in_flight.lock().expect("scratch pool"));
        let mut free = self.free.lock().expect("scratch pool");
        for (bytes, h) in taken {
            free.give(bytes, h, POOL_PER_SIZE);
        }
    }

    /// Read several f32 outputs back in one synchronisation, then recycle this round's scratch.
    pub fn read_all(&self, handles: Vec<(Handle, usize)>) -> Result<Vec<Vec<f32>>, String> {
        let lens: Vec<usize> = handles.iter().map(|(_, n)| *n).collect();
        let hs: Vec<Handle> = handles.into_iter().map(|(h, n)| first_bytes(h, n * 4)).collect();
        let bytes = self.client.read(hs).map_err(|e| format!("GPU read failed: {e:?}"))?;
        // the bytes themselves where they can become the vector, else a copy
        let own = |b: Bytes, n: usize| match b.try_into_vec::<f32>() {
            Ok(mut v) => {
                v.truncate(n);
                v
            }
            Err(b) => f32::from_bytes(&b)[..n].to_vec(),
        };
        let out: Vec<Vec<f32>> = bytes.into_iter().zip(lens).map(|(b, n)| own(b, n)).collect();
        // the read synchronised, so nothing handed out before it is still in flight
        self.recycle();
        Ok(out)
    }

    /// Buffers currently held for reuse, for tests and reporting.
    pub fn pooled(&self) -> usize {
        self.free.lock().expect("scratch pool").len()
    }

    /// A second device stream for work that must not queue behind the caller's (the expert
    /// staging ring's prefetch copies, `lb-lfm2` `stage.rs`). CubeCL 0.11 gives every OS thread
    /// its own stream and orders work across streams itself: a kernel on the main stream that
    /// binds a buffer written on this one waits for it on the device (`cuStreamWaitEvent`), so
    /// the host never blocks on a copy it issued here, and a read on the main stream does not
    /// wait for this stream's queue. See [`Gpu::on_stream`].
    pub fn side_stream(&self) -> SideStream {
        SideStream(cubecl_environment::stream::StreamId::allocate())
    }

    /// Run `f` with every device call it makes submitted on `s` instead of the calling
    /// thread's stream (restored afterwards, also on unwind).
    pub fn on_stream<T>(&self, s: &SideStream, f: impl FnOnce() -> T) -> T {
        s.0.executes(f)
    }
}

/// A read started by [`Gpu::read_begin`].
pub struct PendingRead<'a> {
    fut: std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<Bytes>, String>> + Send + 'a>>,
    lens: Vec<usize>,
}

/// A device stream other than the calling thread's (see [`Gpu::side_stream`]).
#[derive(Clone, Copy, Debug)]
pub struct SideStream(cubecl_environment::stream::StreamId);

impl SideStream {
    /// The stream of the calling thread, for another thread to go on with.
    pub fn current() -> Self {
        SideStream(cubecl_environment::stream::StreamId::current())
    }

    /// Run `f` with its device calls on this stream, whatever the card.
    pub fn run<T>(self, f: impl FnOnce() -> T) -> T {
        self.0.executes(f)
    }
}

/// A Q8_0 matrix resident on the device (X7b follow-up; see `repack_q8_0`). Rows kernel only
/// (4 rows a plane, f32 math, plane ops needed). Rows are padded to a multiple of 4 with zero
/// blocks: `launch` writes `[m, rows_pad]`, `matvec` returns `[m, rows]`.
pub struct GpuQ8Mat {
    pub rows: usize,
    pub rows_pad: usize,
    pub cols: usize,
    qs: Handle,
    sc: Handle,
    n_qs: usize,
    n_sc: usize,
    dims: Handle,
}

impl GpuQ8Mat {
    /// Upload `w` as Q8_0: a Q8_0 matrix as it is, anything else lb-gguf can dequantize re-encoded
    /// to Q8_0 (`lb_gguf::types::quantize_q8_0`, the quality-preserving transcode target).
    pub fn upload(gpu: &Gpu, w: QuantMat<'_>) -> Result<Self, String> {
        if w.cols % 32 != 0 || !gpu.use_plane {
            return Err(format!("GpuQ8Mat needs cols % 32 == 0 and plane ops ({}x{})", w.rows, w.cols));
        }
        let rows_pad = w.rows.div_ceil(4) * 4;
        let mut bytes: Vec<u8> = if w.ty == lb_gguf::GgmlType::Q8_0 {
            w.bytes[..w.rows * w.cols / 32 * 34].to_vec()
        } else {
            let mut out = Vec::with_capacity(rows_pad * w.cols / 32 * 34);
            let mut buf = vec![0f32; w.cols];
            for r in 0..w.rows {
                w.dequant_row(r, &mut buf);
                out.extend_from_slice(&lb_gguf::types::quantize_q8_0(&buf));
            }
            out
        };
        bytes.resize(rows_pad * w.cols / 32 * 34, 0);
        let n_blocks = rows_pad * w.cols / 32;
        let (qs, sc) = crate::repack_q8_0(&bytes, n_blocks);
        let (n_qs, n_sc) = (qs.len(), sc.len());
        Ok(Self { rows: w.rows, rows_pad, cols: w.cols, qs: gpu.upload_u32(qs), sc: gpu.upload_u32(sc), n_qs, n_sc, dims: gpu.const_u32(&matvec_dims(rows_pad, w.cols)) })
    }

    pub fn bytes_on_device(&self) -> usize {
        (self.n_qs + self.n_sc) * 4
    }

    /// `launch` for 2..=4 token rows with every weight byte read once for all of them (`[m, rows_pad]`).
    pub fn launch_mt(&self, gpu: &Gpu, x: &Handle, m: usize) -> Handle {
        if !(2..=4).contains(&m) || self.rows_pad % 4 != 0 {
            return self.launch(gpu, x, m);
        }
        let n_out = m * self.rows_pad;
        let out = gpu.scratch(n_out * 4);
        macro_rules! go {
            ($mt:expr) => {
                unsafe {
                    crate::q8_0_matvec_rows_mt_kernel::launch(
                        &gpu.client,
                        cube_count(self.rows_pad / 4, gpu.per_cube()),
                        CubeDim::new_1d(gpu.cube_dim as u32),
                        BufferArg::from_raw_parts(self.qs.clone(), self.n_qs / 4),
                        BufferArg::from_raw_parts(self.sc.clone(), self.n_sc),
                        BufferArg::from_raw_parts(x.clone(), m * self.cols / 4),
                        BufferArg::from_raw_parts(self.dims.clone(), 2),
                        BufferArg::from_raw_parts(out.clone(), n_out),
                        4usize,
                        $mt,
                    )
                }
            };
        }
        match m {
            2 => go!(2usize),
            3 => go!(3usize),
            _ => go!(4usize),
        }
        out
    }

    /// `out = x @ W^T` for `m` rows of `x`; the output is `[m, rows_pad]`.
    pub fn launch(&self, gpu: &Gpu, x: &Handle, m: usize) -> Handle {
        let n_out = m * self.rows_pad;
        let out = gpu.scratch(n_out * 4);
        unsafe {
            crate::q8_0_matvec_rows_kernel::launch(
                &gpu.client,
                cube_count(n_out / 4, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(self.qs.clone(), self.n_qs / 4),
                BufferArg::from_raw_parts(self.sc.clone(), self.n_sc),
                BufferArg::from_raw_parts(x.clone(), m * self.cols / 4),
                BufferArg::from_raw_parts(self.dims.clone(), 2),
                BufferArg::from_raw_parts(out.clone(), n_out),
                4usize,
            );
        }
        out
    }

    /// Prefill GEMM straight on the decode copy (repacked quants): `out[t, r] = W[r] . x[t]` for `m` token rows, `[m, rows]` (no row padding).
    /// One device copy serves both decode and prefill. The default (V1) GEMM kernel only: `LB_QGEMM_V4` has no repacked-layout staging.
    pub fn gemm(&self, gpu: &Gpu, x: &Handle, m: usize) -> Handle {
        assert!(std::env::var("LB_QGEMM_V4").is_err(), "LB_QGEMM_V4 does not support the shared Q8_0 layout");
        let out = gpu.scratch(m * self.rows * 4);
        let d = gpu.const_u32(&[0u32]);
        crate::kquant::gemm_launch(gpu, crate::kquant::QT_Q8R, [(&self.qs, self.n_qs), (&self.sc, self.n_sc), (&d, 1)], None, x, &d, 1, &d, 1, &d, 1, &[self.rows as u32, self.cols as u32, m as u32], &out, m * self.rows, m * self.cols, (false, false), m.div_ceil(64));
        out
    }

    pub fn matvec(&self, gpu: &Gpu, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        let xh = gpu.upload_f32(x);
        let out = self.launch(gpu, &xh, m);
        let padded = gpu.read_all(vec![(out, m * self.rows_pad)])?.remove(0);
        Ok(padded.chunks_exact(self.rows_pad).flat_map(|r| r[..self.rows].iter().copied()).collect())
    }

    /// `silu(gate . x) * (up . x)` for one token row in one launch (`q8_0_gate_up_silu_rows_kernel`; `LB_QW_SH_FUSE`), bit-identical to
    /// `gate.launch`, `up.launch` and `qw_silu_mul`. `None` when the two matrices differ in shape. Output `[rows_pad]`.
    pub fn gate_up_silu(gpu: &Gpu, gate: &GpuQ8Mat, up: &GpuQ8Mat, x: &Handle) -> Option<Handle> {
        if gate.rows_pad != up.rows_pad || gate.cols != up.cols || gate.rows_pad % 4 != 0 {
            return None;
        }
        let out = gpu.scratch(gate.rows_pad * 4);
        unsafe {
            crate::q8_0_gate_up_silu_rows_kernel::launch(
                &gpu.client,
                cube_count(gate.rows_pad / 4, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(gate.qs.clone(), gate.n_qs / 4),
                BufferArg::from_raw_parts(gate.sc.clone(), gate.n_sc),
                BufferArg::from_raw_parts(up.qs.clone(), up.n_qs / 4),
                BufferArg::from_raw_parts(up.sc.clone(), up.n_sc),
                BufferArg::from_raw_parts(x.clone(), gate.cols / 4),
                BufferArg::from_raw_parts(gate.dims.clone(), 2),
                BufferArg::from_raw_parts(out.clone(), gate.rows_pad),
                4usize,
            );
        }
        Some(out)
    }
}

/// A Q4_0 matrix resident on the device, repacked (see [`repack_q4_0`]).
pub struct GpuQ4Mat {
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    qs: Handle,
    sc: Handle,
    n_qs: usize,
    n_sc: usize,
    dims: Handle,
}

impl GpuQ4Mat {
    /// Upload `w`; a non-Q4_0 matrix is transcoded to Q4_0 first (X7b, `transcode.rs`).
    pub fn upload(gpu: &Gpu, w: QuantMat<'_>) -> Result<Self, String> {
        if w.cols % 32 != 0 {
            return Err(format!("Q4_0 needs cols % 32 == 0, got {}", w.cols));
        }
        let bytes = crate::transcode::q4_0_bytes(&w)?;
        let n_blocks = w.rows * (w.cols / 32);
        let ((qs, n_qs), (sc, n_sc)) = gpu.upload_q4_0(&bytes, n_blocks);
        let dims = matvec_dims(w.rows, w.cols);
        Ok(Self { rows: w.rows, cols: w.cols, row_bytes: w.cols / 32 * 18, n_qs, n_sc, qs, sc, dims: gpu.const_u32(&dims) })
    }

    pub fn bytes_on_device(&self) -> usize {
        (self.n_qs + self.n_sc) * 4
    }

    /// The packed words as the device holds them, `(qs, sc)`; synchronises. For parity checks
    /// between upload paths (the batched expert path hands out offset views of shared buffers).
    pub fn words(&self, gpu: &Gpu) -> Result<(Vec<u32>, Vec<u32>), String> {
        Ok((gpu.read_u32(&self.qs, self.n_qs)?, gpu.read_u32(&self.sc, self.n_sc)?))
    }

    /// Launch `out = x @ W^T` for `m` rows of `x` already on the device; returns the output handle.
    pub fn launch(&self, gpu: &Gpu, x: &Handle, m: usize) -> Handle {
        let n_out = m * self.rows;
        let out = gpu.scratch(n_out * 4);
        if let Some(r) = gpu.rows_for(self.rows) {
            let math = gpu.math_for(m == 1, self.cols);
            let (xsh, xlen) = Gpu::x_stage(math, gpu.xshared_for(m, self.cols), self.cols);
            unsafe {
                q4_0_matvec_rows_kernel::launch(
                    &gpu.client,
                    cube_count(n_out / r, gpu.per_cube()),
                    CubeDim::new_1d(gpu.cube_dim as u32),
                    BufferArg::from_raw_parts(self.qs.clone(), self.n_qs / 4),
                    BufferArg::from_raw_parts(self.sc.clone(), self.n_sc),
                    BufferArg::from_raw_parts(x.clone(), m * self.cols / 4),
                    // not routed: `routes` is never read, any real buffer will do
                    BufferArg::from_raw_parts(self.dims.clone(), 2),
                    BufferArg::from_raw_parts(self.dims.clone(), 2),
                    BufferArg::from_raw_parts(out.clone(), n_out),
                    r,
                    xsh,
                    xlen,
                    false,
                    math,
                );
            }
            gpu.tr("q4_matvec", self.rows);
            return out;
        }
        unsafe {
            // `from_raw_parts` counts ELEMENTS of the kernel's slice type, not u32 words:
            // `qs`/`qv` are `&[V4U]` and `x` is `&[V4F]`, so the word counts divide by 4. Both
            // divide exactly by construction (a Q4_0 block repacks to 4 u32 words, and `cols` is
            // a multiple of 32) -- assert it so a future shape change fails here instead of
            // silently handing the kernel a length 4x too long.
            debug_assert_eq!(self.n_qs % 4, 0);
            debug_assert_eq!((m * self.cols) % 4, 0);
            q4_0_matvec_kernel::launch(
                &gpu.client,
                cube_count(n_out, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(self.qs.clone(), self.n_qs / 4),
                BufferArg::from_raw_parts(self.sc.clone(), self.n_sc),
                BufferArg::from_raw_parts(x.clone(), m * self.cols / 4),
                BufferArg::from_raw_parts(self.dims.clone(), 2),
                BufferArg::from_raw_parts(out.clone(), n_out),
                gpu.use_plane,
            );
        }
        out
    }

    pub fn matvec(&self, gpu: &Gpu, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        let xh = gpu.upload_f32(x);
        let out = self.launch(gpu, &xh, m);
        Ok(gpu.read_all(vec![(out, m * self.rows)])?.remove(0))
    }

    /// Tiled GEMM (`gemm.rs`) for `m` rows of `x`: each weight tile read once per 64 rows.
    /// The prefill path's choice for large `m`; same result as [`GpuQ4Mat::launch`] to rounding.
    pub fn launch_gemm(&self, gpu: &Gpu, x: &Handle, m: usize) -> Handle {
        self.gemm_with(gpu, None, x, m)
    }

    /// `silu(x @ gate^T) * (x @ up^T)` through the tiled GEMM, `[m, rows]`.
    pub fn launch_gemm_gate_up(gpu: &Gpu, gate: &GpuQ4Mat, up: &GpuQ4Mat, x: &Handle, m: usize) -> Handle {
        assert!(gate.rows == up.rows && gate.cols == up.cols, "gate/up shape mismatch");
        gate.gemm_with(gpu, Some(up), x, m)
    }

    fn gemm_with(&self, gpu: &Gpu, up: Option<&GpuQ4Mat>, x: &Handle, m: usize) -> Handle {
        let n_out = m * self.rows;
        let out = gpu.scratch(n_out * 4);
        let dims = gpu.upload_u32(vec![self.rows as u32, self.cols as u32, m as u32, 0]);
        let (uq, us, nuq, nus) = match up {
            Some(u) => (u.qs.clone(), u.sc.clone(), u.n_qs, u.n_sc),
            None => (self.qs.clone(), self.sc.clone(), self.n_qs, self.n_sc),
        };
        unsafe {
            gemm_launch!(
                gpu,
                CubeCount::Static(self.rows.div_ceil(crate::gemm::TILE) as u32, m.div_ceil(crate::gemm::TILE) as u32, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(self.qs.clone(), self.n_qs),
                BufferArg::from_raw_parts(self.sc.clone(), self.n_sc),
                BufferArg::from_raw_parts(uq, nuq),
                BufferArg::from_raw_parts(us, nus),
                (x, m * self.cols),
                // dense: routes / perm / tiles are never read; bind any real buffer
                BufferArg::from_raw_parts(dims.clone(), 4),
                BufferArg::from_raw_parts(dims.clone(), 4),
                BufferArg::from_raw_parts(dims.clone(), 4),
                BufferArg::from_raw_parts(dims, 4),
                BufferArg::from_raw_parts(out.clone(), n_out),
                false,
                up.is_some(),
                false,
            );
        }
        out
    }

    /// `silu(x @ gate^T) * (x @ up^T)` in one dispatch (`q4_0_gate_up_silu_kernel`), for a dense
    /// SwiGLU whose gate and up are separate resident matrices of one shape. Returns `[m, rows]`.
    pub fn launch_gate_up_silu(gpu: &Gpu, gate: &GpuQ4Mat, up: &GpuQ4Mat, x: &Handle, m: usize) -> Handle {
        assert!(gate.rows == up.rows && gate.cols == up.cols, "gate/up shape mismatch");
        let n_h = m * gate.rows;
        let h = gpu.scratch(n_h * 4);
        if gpu.rows_for(gate.rows).is_some() {
            gpu.gate_up_rows(gate, up, x, m, &h);
            return h;
        }
        unsafe {
            debug_assert_eq!(gate.n_qs % 4, 0);
            debug_assert_eq!((m * gate.cols) % 4, 0);
            q4_0_gate_up_silu_kernel::launch(
                &gpu.client,
                cube_count(n_h, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(gate.qs.clone(), gate.n_qs / 4),
                BufferArg::from_raw_parts(gate.sc.clone(), gate.n_sc),
                BufferArg::from_raw_parts(up.qs.clone(), up.n_qs / 4),
                BufferArg::from_raw_parts(up.sc.clone(), up.n_sc),
                BufferArg::from_raw_parts(x.clone(), m * gate.cols / 4),
                BufferArg::from_raw_parts(gate.dims.clone(), 2),
                BufferArg::from_raw_parts(h.clone(), n_h),
                gpu.use_plane,
            );
        }
        h
    }
}

impl Gpu {
    /// The rows variant of the fused gate/up/silu into `h` (`m * gate.rows`), two resident matrices.
    fn gate_up_rows(&self, gate: &GpuQ4Mat, up: &GpuQ4Mat, x: &Handle, m: usize, h: &Handle) {
        let r = self.rows_for(gate.rows).expect("caller checked");
        let n_h = m * gate.rows;
        let math = self.math_for(m == 1, gate.cols);
        let (xsh, xlen) = Gpu::x_stage(math, self.xshared_for(m, gate.cols), gate.cols);
        unsafe {
            q4_0_gate_up_silu_rows_kernel::launch(
                &self.client,
                cube_count(n_h / r, self.per_cube()),
                CubeDim::new_1d(self.cube_dim as u32),
                BufferArg::from_raw_parts(gate.qs.clone(), gate.n_qs / 4),
                BufferArg::from_raw_parts(gate.sc.clone(), gate.n_sc),
                BufferArg::from_raw_parts(up.qs.clone(), up.n_qs / 4),
                BufferArg::from_raw_parts(up.sc.clone(), up.n_sc),
                BufferArg::from_raw_parts(x.clone(), m * gate.cols / 4),
                BufferArg::from_raw_parts(gate.dims.clone(), 2),
                BufferArg::from_raw_parts(gate.dims.clone(), 2),
                BufferArg::from_raw_parts(h.clone(), n_h),
                r,
                xsh,
                xlen,
                false,
                math,
            );
        }
        self.tr("gate_up_silu", gate.rows);
    }

    /// The short-conv middle for one token on device buffers: `bcx` is `in_proj`'s output
    /// (`[b | c | x]`, `3e`), `taps` `[l, e]`, `state` `[l - 1, e]` (advanced in place). Returns
    /// `y` (scratch, `e`), the input of `out_proj`. See `conv_decode_kernel`.
    pub fn conv_decode(&self, bcx: &Handle, taps: &Handle, state: &Handle, e: usize, l: usize) -> Handle {
        assert!(l >= 2, "l_cache {l}");
        let y = self.scratch(e * 4);
        unsafe {
            conv_decode_kernel::launch(
                &self.client,
                cube_count(e, self.cube_dim),
                CubeDim::new_1d(self.cube_dim as u32),
                BufferArg::from_raw_parts(bcx.clone(), 3 * e),
                BufferArg::from_raw_parts(taps.clone(), l * e),
                BufferArg::from_raw_parts(state.clone(), (l - 1) * e),
                BufferArg::from_raw_parts(y.clone(), e),
                BufferArg::from_raw_parts(self.const_u32(&[e as u32, l as u32]), 2),
            );
        }
        self.tr("conv_decode", e);
        y
    }

    /// Open a device-timestamp window (see `LB_Q4_GPUPROF` in lb-qwen4).
    pub fn gprof_start(&self) -> Option<GpuWindow> {
        self.client.profile_start().ok().map(GpuWindow)
    }

    /// Close a window; the duration is resolved later by [`GpuDur::secs`].
    pub fn gprof_end(&self, w: GpuWindow) -> Option<GpuDur> {
        self.client.profile_end(w.0).ok().map(GpuDur)
    }

    /// Hand the launches queued so far to the device thread now, without waiting for it.
    ///
    /// CubeCL batches tasks for its device thread in a 32-slot queue and delivers the batch when it
    /// is full or when something flushes it; the E2 path queues about a dozen launches a layer and
    /// then reads, so the device thread issues the whole layer only at the read (measured:
    /// `docs/ENGINE_SYNC_COST.md`). Abandoning a profiling window that was never opened is a
    /// public, non-blocking, side-effect-free call whose documented effect is exactly this flush
    /// (`Client::profile_abandon`: "does not wait for the server ... but does flush"); the server
    /// removes an unknown token from an empty map. No CubeCL patch.
    pub fn flush_queue(&self) {
        self.pass_on(u64::MAX);
    }

    /// Everything queued so far goes to the card now, not when the library has a group of launches together. Does not wait. (CUDA has no groups:
    /// there it is [`flush_queue`](Self::flush_queue).)
    pub fn submit_now(&self) {
        self.pass_on(cubecl::wgpu::SUBMIT_NOW);
    }

    /// What is queued goes to the card; the launches from here on are kept back until [`go`](Self::go), so their commands can be written while the
    /// CPU still computes what they read. No read and no sync in between. (Not on CUDA: a launch there is on its way at once.)
    pub fn hold(&self) {
        self.pass_on(cubecl::wgpu::HOLD);
    }

    /// Write the commands of what is kept back now, so that [`go`](Self::go) only has to submit them.
    pub fn ready(&self) {
        self.pass_on(cubecl::wgpu::READY);
    }

    /// What was kept back goes to the card.
    pub fn go(&self) {
        self.pass_on(cubecl::wgpu::GO);
    }

    fn pass_on(&self, id: u64) {
        let window = cubecl::client::ProfileWindow { stream_id: cubecl_environment::stream::StreamId::current(), token: cubecl::server::ProfilingToken { id } };
        self.client.profile_abandon(window);
    }

    /// [`Gpu::read_raw`] without recycling the scratch pool: for a read in the middle of a token
    /// whose scratch buffers (the router input, the last FFN output) are still needed afterwards.
    /// The token's last `read_raw` recycles them.
    pub fn read_raw_keep(&self, handles: Vec<(Handle, usize)>) -> Result<Vec<Vec<u8>>, String> {
        let lens: Vec<usize> = handles.iter().map(|(_, n)| *n).collect();
        let hs: Vec<Handle> = handles.into_iter().map(|(h, n)| first_bytes(h, n)).collect();
        let bytes = self.client.read(hs).map_err(|e| format!("GPU read failed: {e:?}"))?;
        Ok(bytes.iter().zip(lens).map(|(b, n)| b[..n].to_vec()).collect())
    }

    /// Start a read without waiting for it: the copies are enqueued on the stream now (cubecl's `read_async`
    /// enqueues before it returns its future), so they run after the kernels queued so far and before any
    /// launched after this call. [`Gpu::read_finish`] waits for the fence that follows the copies only.
    /// Like [`Gpu::read_raw_keep`] it does not recycle the scratch pool.
    pub fn read_begin(&self, handles: Vec<(Handle, usize)>) -> PendingRead<'_> {
        let lens: Vec<usize> = handles.iter().map(|(_, n)| *n).collect();
        let hs: Vec<Handle> = handles.into_iter().map(|(h, n)| first_bytes(h, n)).collect();
        let fut = self.client.read_async(hs);
        PendingRead { fut: Box::pin(async move { fut.await.map_err(|e| format!("GPU read failed: {e:?}")) }), lens }
    }

    /// Wait for a [`Gpu::read_begin`] read and return its bytes (`lens` bytes of each buffer).
    pub fn read_finish(&self, p: PendingRead<'_>) -> Result<Vec<Vec<u8>>, String> {
        let bytes = cubecl_environment::future::reader::read_sync(p.fut)?;
        Ok(bytes.iter().zip(p.lens).map(|(b, n)| b[..n].to_vec()).collect())
    }

    /// Overwrite a whole device buffer of `u32`s, stream-ordered after what is queued.
    pub fn write_u32(&self, h: &Handle, v: &[u32]) {
        self.client.write(h, Bytes::from_elems(v.to_vec()));
    }

    /// [`Gpu::write_u32`] taking the words by value: no second host copy (an expert slot is 1.25 MB, so the copy is as slow as the PCIe transfer).
    pub fn write_u32_owned(&self, h: &Handle, v: Vec<u32>) {
        self.client.write(h, Bytes::from_elems(v));
    }

    /// Page-lock the pool's buffers for writes of `n` words now, up to its cap: the first write through each would pay about a millisecond.
    pub fn warm_pinned(&self, n: usize) {
        #[cfg(feature = "cuda")]
        if let Some(p) = &self.pinned {
            let mut held = Vec::new();
            while let Some(b) = p.take(n * 4) {
                held.push(b);
            }
        }
        #[cfg(not(feature = "cuda"))]
        let _ = n;
    }

    /// Write `bytes` at `at` bytes into a device buffer straight from the page-locked mapping they lie in: no host copy. False (nothing
    /// written) when they are not in one.
    pub fn write_registered(&self, h: &Handle, at: usize, bytes: &[u8]) -> bool {
        let Some(b) = self.registered_slice(bytes) else { return false };
        self.client.write(&h.clone().offset_start(at as u64), b);
        true
    }

    /// Overwrite `n` words of a device buffer with what `fill` writes, from page-locked memory when the pool has it: one host copy and
    /// a DMA the host does not wait for (from pageable memory the driver copies once more, and may wait for the stream). `fill` must
    /// assign every word that matters: the buffer may hold an earlier upload.
    pub fn write_u32_with(&self, h: &Handle, n: usize, fill: impl FnOnce(&mut [u32])) {
        #[cfg(feature = "cuda")]
        if let Some(mut buf) = self.pinned.as_ref().and_then(|p| p.take(n * 4)) {
            fill(buf.as_mut_u32());
            return self.client.write(h, buf.into_bytes());
        }
        let mut v = vec![0u32; n];
        fill(&mut v);
        self.write_u32_owned(h, v);
    }

    /// Read buffers of any element type back in **one** synchronisation, then recycle this
    /// round's scratch (as [`Gpu::read_all`]). `want` is the byte count to keep from each.
    pub fn read_raw(&self, handles: Vec<(Handle, usize)>) -> Result<Vec<Vec<u8>>, String> {
        let lens: Vec<usize> = handles.iter().map(|(_, n)| *n).collect();
        let hs: Vec<Handle> = handles.into_iter().map(|(h, n)| first_bytes(h, n)).collect();
        let bytes = self.client.read(hs).map_err(|e| format!("GPU read failed: {e:?}"))?;
        let out = bytes.iter().zip(lens).map(|(b, n)| b[..n].to_vec()).collect();
        self.recycle();
        Ok(out)
    }
}

/// One LFM2 short-conv block resident on the device: `in_proj`, the taps, the rolling state
/// and `out_proj`, so a decode step costs **one** host sync for the layer instead of two.
///
/// The state lives on the device and is updated in place by the kernel, so it never crosses
/// the bus. That also means [`Self::launch`] is **stateful**: calling it advances the layer
/// by one token, and it must be called once per token in order. `reset` clears it between
/// sequences, and prefill (`m > 1`) must not use this path at all -- it would leave the state
/// holding the wrong rows.
pub struct GpuConv {
    pub in_proj: GpuQ4Mat,
    pub out_proj: GpuQ4Mat,
    /// `[l_cache, n_embd]`, tap `k` at `k * n_embd`.
    conv: Handle,
    /// `[l_cache - 1, n_embd]`, the most recent rows of `b * x`.
    state: Handle,
    dims: Handle,
    e: usize,
    l: usize,
}

impl GpuConv {
    /// `conv` is `[l_cache][n_embd]`, already in tap order (see `lb_lfm2::weights`).
    pub fn upload(gpu: &Gpu, in_proj: QuantMat<'_>, conv: &[f32], out_proj: QuantMat<'_>) -> Result<Self, String> {
        let e = out_proj.rows;
        if conv.len() % e != 0 {
            return Err(format!("conv taps {} not a multiple of n_embd {e}", conv.len()));
        }
        let l = conv.len() / e;
        if l < 2 {
            return Err(format!("l_cache must be at least 2, got {l}"));
        }
        if in_proj.rows != 3 * e {
            return Err(format!("in_proj rows {} expected 3 x {e}", in_proj.rows));
        }
        Ok(Self {
            in_proj: GpuQ4Mat::upload(gpu, in_proj)?,
            out_proj: GpuQ4Mat::upload(gpu, out_proj)?,
            conv: gpu.upload_f32(conv),
            state: gpu.alloc_from(Bytes::from_elems(vec![0f32; (l - 1) * e])),
            dims: gpu.const_u32(&[e as u32, l as u32]),
            e,
            l,
        })
    }

    pub fn bytes_on_device(&self) -> usize {
        self.in_proj.bytes_on_device() + self.out_proj.bytes_on_device() + (self.l * 2 - 1) * self.e * 4
    }

    /// Rows the state holds: `l_cache - 1` rows of `n_embd`.
    pub fn state_rows(&self) -> (usize, usize) {
        (self.l - 1, self.e)
    }

    /// Overwrite the state with `rows` (`(l_cache - 1) * n_embd` values, oldest first).
    ///
    /// Prefill runs on the CPU, so after it the device state has to be told where the
    /// sequence got to, or the first decode token would convolve against zeros.
    pub fn set_state(&self, gpu: &Gpu, rows: &[f32]) -> Result<(), String> {
        let want = (self.l - 1) * self.e;
        if rows.len() != want {
            return Err(format!("conv state needs {want} values, got {}", rows.len()));
        }
        gpu.client.write(&self.state, Bytes::from_elems(rows.to_vec()));
        Ok(())
    }

    /// Read the state back. Costs a sync, so this is for the rare path where the host needs
    /// the history again (a multi-token forward after decoding has already advanced it).
    pub fn read_state(&self, gpu: &Gpu) -> Result<Vec<f32>, String> {
        let n = (self.l - 1) * self.e;
        let bytes = gpu.client.read(vec![self.state.clone()]).map_err(|e| format!("conv state read failed: {e:?}"))?;
        Ok(f32::from_bytes(&bytes[0])[..n].to_vec())
    }

    /// Zero the rolling state: a new sequence starts with no history.
    pub fn reset(&self, gpu: &Gpu) {
        let zeros = vec![0f32; (self.l - 1) * self.e];
        // overwrite in place so every handle already captured in a launch still refers to it
        gpu.client.write(&self.state, Bytes::from_elems(zeros));
    }

    /// One decode token: `in_proj -> conv -> out_proj`, all on the device. Returns the output
    /// handle and its length; nothing is read back, so the caller syncs once for the layer.
    ///
    /// Advances the rolling state by one token. `x` must be a single row (`m = 1`).
    pub fn launch(&self, gpu: &Gpu, x: &Handle) -> (Handle, usize) {
        let bcx = self.in_proj.launch(gpu, x, 1);
        let y = gpu.scratch(self.e * 4);
        unsafe {
            conv_decode_kernel::launch(
                &gpu.client,
                cube_count(self.e, gpu.cube_dim),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(bcx.clone(), 3 * self.e),
                BufferArg::from_raw_parts(self.conv.clone(), self.l * self.e),
                BufferArg::from_raw_parts(self.state.clone(), (self.l - 1) * self.e),
                BufferArg::from_raw_parts(y.clone(), self.e),
                BufferArg::from_raw_parts(self.dims.clone(), 2),
            );
        }
        let out = self.out_proj.launch(gpu, &y, 1);
        (out, self.e)
    }

    /// Upload `x`, run the block, read the result (one token, one round trip).
    pub fn forward(&self, gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, String> {
        let xh = gpu.upload_f32(x);
        let (out, n) = self.launch(gpu, &xh);
        Ok(gpu.read_all(vec![(out, n)])?.remove(0))
    }
}

/// A Q6_K matrix resident on the device, repacked (see [`repack_q6_k`]).
///
/// The one Q6_K tensor in LFM2.5 is `token_embd`, which is also the tied LM head: 128000 x
/// 2048, the largest dense matrix in the model and 55 ms of CPU per token on its own.
pub struct GpuQ6KMat {
    pub rows: usize,
    pub cols: usize,
    qv: Handle,
    sd: Handle,
    n_qv: usize,
    n_sd: usize,
    dims: Handle,
}

impl GpuQ6KMat {
    pub fn upload(gpu: &Gpu, w: QuantMat<'_>) -> Result<Self, String> {
        if w.ty != lb_gguf::GgmlType::Q6K {
            return Err(format!("expected Q6_K, got {}", w.ty.name()));
        }
        if w.cols % 256 != 0 {
            return Err(format!("Q6_K needs cols % 256 == 0, got {}", w.cols));
        }
        let n_super = w.rows * (w.cols / 256);
        let (qv, sd) = repack_q6_k(w.bytes, n_super);
        let dims = matvec_dims(w.rows, w.cols);
        Ok(Self {
            rows: w.rows,
            cols: w.cols,
            n_qv: qv.len(),
            n_sd: sd.len(),
            qv: gpu.upload_u32(qv),
            sd: gpu.upload_f32(&sd),
            dims: gpu.const_u32(&dims),
        })
    }

    pub fn bytes_on_device(&self) -> usize {
        (self.n_qv + self.n_sd) * 4
    }

    /// Launch `out = x @ W^T` for `m` rows of `x` already on the device.
    pub fn launch(&self, gpu: &Gpu, x: &Handle, m: usize) -> Handle {
        let n_out = m * self.rows;
        let out = gpu.scratch(n_out * 4);
        unsafe {
            // `from_raw_parts` counts ELEMENTS of the kernel's slice type, not u32 words:
            // `qs`/`qv` are `&[V4U]` and `x` is `&[V4F]`, so the word counts divide by 4. Both
            // divide exactly by construction (a Q4_0 block repacks to 4 u32 words, and `cols` is
            // a multiple of 32) -- assert it so a future shape change fails here instead of
            // silently handing the kernel a length 4x too long.
            debug_assert_eq!(self.n_qv % 4, 0);
            debug_assert_eq!((m * self.cols) % 4, 0);
            q6_k_matvec_kernel::launch(
                &gpu.client,
                cube_count(n_out, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(self.qv.clone(), self.n_qv / 4),
                BufferArg::from_raw_parts(self.sd.clone(), self.n_sd),
                BufferArg::from_raw_parts(x.clone(), m * self.cols / 4),
                BufferArg::from_raw_parts(self.dims.clone(), 2),
                BufferArg::from_raw_parts(out.clone(), n_out),
                gpu.use_plane,
            );
        }
        gpu.tr("q6_matvec", self.rows);
        out
    }

    pub fn matvec(&self, gpu: &Gpu, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        let xh = gpu.upload_f32(x);
        let out = self.launch(gpu, &xh, m);
        Ok(gpu.read_all(vec![(out, m * self.rows)])?.remove(0))
    }
}

/// One SwiGLU expert resident on the device: `down(silu(gate x) * up x)`.
pub struct GpuExpert {
    pub gate: GpuQ4Mat,
    pub up: GpuQ4Mat,
    pub down: GpuQ4Mat,
}

impl GpuExpert {
    /// Upload the three matrices: as one batch when the bytes are page-locked and the
    /// shapes allow it (`Gpu::upload_expert_batched`, cuda), else one matrix at a time.
    pub fn upload(gpu: &Gpu, gate: QuantMat<'_>, up: QuantMat<'_>, down: QuantMat<'_>) -> Result<Self, String> {
        #[cfg(feature = "cuda")]
        if let Some([gate, up, down]) = gpu.upload_expert_batched([&gate, &up, &down]) {
            return Ok(Self { gate, up, down });
        }
        Self::upload_per_matrix(gpu, gate, up, down)
    }

    /// One matrix at a time, whatever the runtime: the path for experts that stay resident.
    ///
    /// Measured 2026-11-04 on c4 GPU 3 (`docs/WORK_LOG.md`): loading all 2432 experts of the
    /// 24B through the batched path put 16,267 MiB on the card against 15,291 MiB this way
    /// (+0.4 MiB an expert from how the memory pool rounds the larger shared allocations),
    /// and the first token then ran out of device memory. The batched path is a win per miss
    /// (transient), not per resident.
    pub fn upload_per_matrix(gpu: &Gpu, gate: QuantMat<'_>, up: QuantMat<'_>, down: QuantMat<'_>) -> Result<Self, String> {
        Ok(Self { gate: GpuQ4Mat::upload(gpu, gate)?, up: GpuQ4Mat::upload(gpu, up)?, down: GpuQ4Mat::upload(gpu, down)? })
    }

    pub fn bytes_on_device(&self) -> usize {
        self.gate.bytes_on_device() + self.up.bytes_on_device() + self.down.bytes_on_device()
    }

    /// Launch the expert on `m` rows of `x` (device handle); returns (output handle, length).
    pub fn launch(&self, gpu: &Gpu, x: &Handle, m: usize) -> (Handle, usize) {
        let n_ff = self.gate.rows;
        assert!(self.gate.rows == self.up.rows && self.gate.cols == self.up.cols, "gate/up shape mismatch");
        let n_h = m * n_ff;
        let h = gpu.scratch(n_h * 4);
        if gpu.rows_for(n_ff).is_some() {
            gpu.gate_up_rows(&self.gate, &self.up, x, m, &h);
            let out = self.down.launch(gpu, &h, m);
            return (out, m * self.down.rows);
        }
        unsafe {
            // `from_raw_parts` counts ELEMENTS of the kernel's slice type, not u32 words:
            // `qs`/`qv` are `&[V4U]` and `x` is `&[V4F]`, so the word counts divide by 4. Both
            // divide exactly by construction (a Q4_0 block repacks to 4 u32 words, and `cols` is
            // a multiple of 32) -- assert it so a future shape change fails here instead of
            // silently handing the kernel a length 4x too long.
            debug_assert_eq!(self.gate.n_qs % 4, 0);
            debug_assert_eq!(self.up.n_qs % 4, 0);
            debug_assert_eq!((m * self.gate.cols) % 4, 0);
            q4_0_gate_up_silu_kernel::launch(
                &gpu.client,
                cube_count(n_h, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(self.gate.qs.clone(), self.gate.n_qs / 4),
                BufferArg::from_raw_parts(self.gate.sc.clone(), self.gate.n_sc),
                BufferArg::from_raw_parts(self.up.qs.clone(), self.up.n_qs / 4),
                BufferArg::from_raw_parts(self.up.sc.clone(), self.up.n_sc),
                BufferArg::from_raw_parts(x.clone(), m * self.gate.cols / 4),
                BufferArg::from_raw_parts(self.gate.dims.clone(), 2),
                BufferArg::from_raw_parts(h.clone(), n_h),
                gpu.use_plane,
            );
        }
        let out = self.down.launch(gpu, &h, m);
        (out, m * self.down.rows)
    }

    /// Upload `x`, run the expert, read the result (one expert, one round trip).
    pub fn ffn(&self, gpu: &Gpu, x: &[f32], m: usize) -> Result<Vec<f32>, String> {
        let xh = gpu.upload_f32(x);
        let (out, n) = self.launch(gpu, &xh, m);
        Ok(gpu.read_all(vec![(out, n)])?.remove(0))
    }
}

/// Every expert of one MoE layer, concatenated so the layer is **2 dispatches, not 2 per expert**.
///
/// A dispatch on a loaded device measures 0.108 ms, so a top-4 layer costs 8 of them and the 38
/// MoE layers of a token cost 304 -- 37.6 ms, 42% of the matmul budget. Here the layer's experts
/// share one buffer per projection and the routing arrives as data, so the cost stops scaling
/// with top-k. It also collapses ~14,600 separate buffers to ~114, which should return a chunk
/// of the 1.5 GB gap between the weights (13.66 GB) and what nvidia-smi reports (15.2 GB).
pub struct GpuExpertLayer {
    n_experts: usize,
    /// gate/up rows (n_ff_exp) and cols (n_embd); `down` is the transpose.
    n_ff: usize,
    n_embd: usize,
    gate: (Handle, usize, Handle, usize),
    up: (Handle, usize, Handle, usize),
    down: (Handle, usize, Handle, usize),
    gu_dims: Handle,
    dn_dims: Handle,
    bytes: usize,
}

impl GpuExpertLayer {
    /// Concatenate `experts` (gate, up, down per expert, all Q4_0 and all the same shape).
    ///
    /// The scale buffer can be concatenated verbatim only because `q4_row_partial` reads
    /// `sc[gb / 2]` from the GLOBAL block index: a layer whose per-expert block count were odd
    /// would put an expert boundary mid-u32 and shift every scale after it. Asserted here rather
    /// than left to a wrong answer.
    pub fn upload<'a>(gpu: &Gpu, experts: impl IntoIterator<Item = (QuantMat<'a>, QuantMat<'a>, QuantMat<'a>)>) -> Result<Self, String> {
        let mut shape: Option<(usize, usize)> = None;
        let (mut gq, mut gs, mut uq, mut us, mut dq, mut ds) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut n_experts = 0usize;
        for (g, u, d) in experts {
            for m in [&g, &u, &d] {
                if m.ty != lb_gguf::GgmlType::Q4_0 && !crate::transcode::transcodable(m.ty) {
                    return Err(format!("GpuExpertLayer needs Q4_0 (or a transcodable type), got {}", m.ty.name()));
                }
                if m.cols % 32 != 0 {
                    return Err(format!("Q4_0 needs cols % 32 == 0, got {}", m.cols));
                }
            }
            if g.rows != u.rows || g.cols != u.cols || d.rows != g.cols || d.cols != g.rows {
                return Err("GpuExpertLayer: gate/up must share a shape and down must be its transpose".into());
            }
            match shape {
                None => shape = Some((g.rows, g.cols)),
                Some(s) if s == (g.rows, g.cols) => {}
                Some(s) => return Err(format!("GpuExpertLayer: expert shape {:?} does not match {:?}", (g.rows, g.cols), s)),
            }
            for (m, q, s) in [(&g, &mut gq, &mut gs), (&u, &mut uq, &mut us), (&d, &mut dq, &mut ds)] {
                let nb = m.rows * (m.cols / 32);
                if nb % 2 != 0 {
                    return Err(format!("GpuExpertLayer: {} blocks per expert is odd; concatenated scales would shift", nb));
                }
                let (qw, sw) = repack_q4_0(&crate::transcode::q4_0_bytes(m)?, nb);
                q.extend_from_slice(&qw);
                s.extend_from_slice(&sw);
            }
            n_experts += 1;
        }
        let (n_ff, n_embd) = shape.ok_or("GpuExpertLayer: no experts")?;
        let bytes = (gq.len() + gs.len() + uq.len() + us.len() + dq.len() + ds.len()) * 4;
        let (ngq, ngs, nuq, nus, ndq, nds) = (gq.len(), gs.len(), uq.len(), us.len(), dq.len(), ds.len());
        Ok(Self {
            n_experts,
            n_ff,
            n_embd,
            gate: (gpu.upload_u32(gq), ngq, gpu.upload_u32(gs), ngs),
            up: (gpu.upload_u32(uq), nuq, gpu.upload_u32(us), nus),
            down: (gpu.upload_u32(dq), ndq, gpu.upload_u32(ds), nds),
            gu_dims: gpu.const_u32(&[n_ff as u32, n_embd as u32, 0]),
            dn_dims: gpu.const_u32(&[n_embd as u32, n_ff as u32, 0]),
            bytes,
        })
    }

    /// One layer's experts from the GGUF stacks as they are on disk: `gate` and `up` are
    /// `[n_experts * n_ff, n_embd]`, `down` `[n_experts * n_embd, n_ff]`, each one contiguous
    /// `QuantMat` (`ExpertMats` in `lb-lfm2`: expert `i` starts at `i * per_expert`, so the
    /// experts are already concatenated). Uploaded through `Gpu::upload_q4_0`, so on the cuda
    /// runtime with a registered mapping the raw bytes are DMA'd and repacked on the device.
    ///
    /// The per-expert block count must be even (concatenated scales, see [`Self::upload`]).
    pub fn upload_stacked(gpu: &Gpu, gate: QuantMat<'_>, up: QuantMat<'_>, down: QuantMat<'_>, n_experts: usize) -> Result<Self, String> {
        if n_experts == 0 {
            return Err("GpuExpertLayer: no experts".into());
        }
        for m in [&gate, &up, &down] {
            if m.ty != lb_gguf::GgmlType::Q4_0 && !crate::transcode::transcodable(m.ty) {
                return Err(format!("GpuExpertLayer needs Q4_0 (or a transcodable type), got {}", m.ty.name()));
            }
            if m.cols % 32 != 0 || m.rows % n_experts != 0 {
                return Err(format!("GpuExpertLayer: [{}, {}] is not {n_experts} Q4_0 experts", m.rows, m.cols));
            }
        }
        let (n_ff, n_embd) = (gate.rows / n_experts, gate.cols);
        if up.rows != gate.rows || up.cols != gate.cols || down.rows != n_experts * n_embd || down.cols != n_ff {
            return Err("GpuExpertLayer: gate/up must share a shape and down must be its transpose".into());
        }
        let mut parts = Vec::with_capacity(3);
        for m in [&gate, &up, &down] {
            let nb_e = (m.rows / n_experts) * (m.cols / 32);
            if nb_e % 2 != 0 {
                return Err(format!("GpuExpertLayer: {nb_e} blocks per expert is odd; concatenated scales would shift"));
            }
            let ((qs, n_qs), (sc, n_sc)) = gpu.upload_q4_0(&crate::transcode::q4_0_bytes(m)?, n_experts * nb_e);
            parts.push((qs, n_qs, sc, n_sc));
        }
        let bytes = parts.iter().map(|p| (p.1 + p.3) * 4).sum();
        let down = parts.pop().expect("three");
        let up = parts.pop().expect("three");
        let gate = parts.pop().expect("three");
        Ok(Self {
            n_experts,
            n_ff,
            n_embd,
            gate,
            up,
            down,
            gu_dims: gpu.const_u32(&[n_ff as u32, n_embd as u32, 0]),
            dn_dims: gpu.const_u32(&[n_embd as u32, n_ff as u32, 0]),
            bytes,
        })
    }

    /// Expert `e` as an ordinary [`GpuExpert`] whose matrices are offset views of this layer's
    /// buffers: no copy, no extra device memory. The per-expert path (`GpuExpert::launch`) and
    /// the routed layer path then read the very same words, so an A/B between them compares
    /// kernels, never two uploads.
    ///
    /// A view's byte offset must be a multiple of 256 (wgpu's storage-binding offset alignment;
    /// the 24B's experts are 1,572,864 + 196,608 bytes a matrix, so they are).
    pub fn expert(&self, gpu: &Gpu, e: usize) -> Result<GpuExpert, String> {
        if e >= self.n_experts {
            return Err(format!("expert {e} >= {}", self.n_experts));
        }
        let n = self.n_experts;
        let view = |p: &(Handle, usize, Handle, usize), rows: usize, cols: usize| -> Result<GpuQ4Mat, String> {
            let (n_qs, n_sc) = (p.1 / n, p.3 / n);
            if p.1 % n != 0 || p.3 % n != 0 || (n_qs * 4) % 256 != 0 || (n_sc * 4) % 256 != 0 {
                return Err(format!("expert views need 256-byte aligned slices ({} qs / {} sc words per expert)", n_qs, n_sc));
            }
            let qs = p.0.clone().offset_start((e * n_qs * 4) as u64).offset_end(((n - 1 - e) * n_qs * 4) as u64);
            let sc = p.2.clone().offset_start((e * n_sc * 4) as u64).offset_end(((n - 1 - e) * n_sc * 4) as u64);
            Ok(GpuQ4Mat { rows, cols, row_bytes: cols / 32 * 18, qs, sc, n_qs, n_sc, dims: gpu.const_u32(&matvec_dims(rows, cols)) })
        };
        Ok(GpuExpert { gate: view(&self.gate, self.n_ff, self.n_embd)?, up: view(&self.up, self.n_ff, self.n_embd)?, down: view(&self.down, self.n_embd, self.n_ff)? })
    }

    /// The layer on **device-resident** routes: slots `base .. base + slots` of `routes` (a
    /// `[n_route_slots, 2]` u32 buffer of `[expert, token]` pairs that a kernel wrote, e.g.
    /// `Gpu::router_topk`). Nothing is checked on the host because nothing is on the host: the
    /// router kernel only ever writes expert ids below its `n_expert`, which `launch_device`
    /// requires to equal this layer's. Two dispatches. Returns `[slots, n_embd]`.
    pub fn launch_device(&self, gpu: &Gpu, x: &Handle, n_tokens: usize, routes: &Handle, n_route_slots: usize, base: usize, slots: usize) -> (Handle, usize) {
        assert!(slots > 0 && base + slots <= n_route_slots, "slots {base}+{slots} of {n_route_slots}");
        let gu = gpu.const_u32(&[self.n_ff as u32, self.n_embd as u32, base as u32]);
        let dn = gpu.const_u32(&[self.n_embd as u32, self.n_ff as u32, base as u32]);
        self.launch_with(gpu, x, n_tokens, routes, 2 * n_route_slots, slots, &gu, &dn)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_with(&self, gpu: &Gpu, x: &Handle, n_tokens: usize, rh: &Handle, n_route_words: usize, slots: usize, gu_dims: &Handle, dn_dims: &Handle) -> (Handle, usize) {
        let n_h = slots * self.n_ff;
        let h = gpu.scratch(n_h * 4);
        if let (Some(r), Some(_)) = (gpu.rows_for(self.n_ff), gpu.rows_for(self.n_embd)) {
            // every slot of a decode token reads token 0, so x can sit in shared memory
            let ppc = gpu.per_cube();
            let gmath = gpu.math_for(n_tokens == 1 && (self.n_ff / r) % ppc == 0, self.n_embd);
            let (xsh, xlen) = Gpu::x_stage(gmath, gpu.xshared_for(n_tokens, self.n_embd), self.n_embd);
            unsafe {
                q4_0_gate_up_silu_rows_kernel::launch(
                    &gpu.client,
                    cube_count(n_h / r, gpu.per_cube()),
                    CubeDim::new_1d(gpu.cube_dim as u32),
                    BufferArg::from_raw_parts(self.gate.0.clone(), self.gate.1 / 4),
                    BufferArg::from_raw_parts(self.gate.2.clone(), self.gate.3),
                    BufferArg::from_raw_parts(self.up.0.clone(), self.up.1 / 4),
                    BufferArg::from_raw_parts(self.up.2.clone(), self.up.3),
                    BufferArg::from_raw_parts(x.clone(), n_tokens * self.n_embd / 4),
                    BufferArg::from_raw_parts(rh.clone(), n_route_words),
                    BufferArg::from_raw_parts(gu_dims.clone(), 3),
                    BufferArg::from_raw_parts(h.clone(), n_h),
                    r,
                    xsh,
                    xlen,
                    true,
                    gmath,
                );
            }
            gpu.tr("expert_gate_up", n_h);
            let n_out = slots * self.n_embd;
            let out = gpu.scratch(n_out * 4);
            let dmath = gpu.math_for((self.n_embd / r) % ppc == 0, self.n_ff);
            let (_, dlen) = Gpu::x_stage(dmath, false, self.n_ff);
            unsafe {
                q4_0_matvec_rows_kernel::launch(
                    &gpu.client,
                    cube_count(n_out / r, gpu.per_cube()),
                    CubeDim::new_1d(gpu.cube_dim as u32),
                    BufferArg::from_raw_parts(self.down.0.clone(), self.down.1 / 4),
                    BufferArg::from_raw_parts(self.down.2.clone(), self.down.3),
                    BufferArg::from_raw_parts(h.clone(), n_h / 4),
                    BufferArg::from_raw_parts(rh.clone(), n_route_words),
                    BufferArg::from_raw_parts(dn_dims.clone(), 3),
                    BufferArg::from_raw_parts(out.clone(), n_out),
                    r,
                    false,
                    dlen,
                    true,
                    dmath,
                );
            }
            gpu.tr("expert_down", n_out);
            return (out, n_out);
        }
        unsafe {
            debug_assert_eq!(self.gate.1 % 4, 0);
            debug_assert_eq!((n_tokens * self.n_embd) % 4, 0);
            q4_0_routed_gate_up_silu_kernel::launch(
                &gpu.client,
                cube_count(n_h, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(self.gate.0.clone(), self.gate.1 / 4),
                BufferArg::from_raw_parts(self.gate.2.clone(), self.gate.3),
                BufferArg::from_raw_parts(self.up.0.clone(), self.up.1 / 4),
                BufferArg::from_raw_parts(self.up.2.clone(), self.up.3),
                BufferArg::from_raw_parts(x.clone(), n_tokens * self.n_embd / 4),
                BufferArg::from_raw_parts(rh.clone(), n_route_words),
                BufferArg::from_raw_parts(gu_dims.clone(), 3),
                BufferArg::from_raw_parts(h.clone(), n_h),
                gpu.use_plane,
            );
        }
        let n_out = slots * self.n_embd;
        let out = gpu.scratch(n_out * 4);
        unsafe {
            debug_assert_eq!(self.down.1 % 4, 0);
            debug_assert_eq!(n_h % 4, 0);
            q4_0_routed_matvec_kernel::launch(
                &gpu.client,
                cube_count(n_out, gpu.per_cube()),
                CubeDim::new_1d(gpu.cube_dim as u32),
                BufferArg::from_raw_parts(self.down.0.clone(), self.down.1 / 4),
                BufferArg::from_raw_parts(self.down.2.clone(), self.down.3),
                BufferArg::from_raw_parts(h.clone(), n_h / 4),
                BufferArg::from_raw_parts(rh.clone(), n_route_words),
                BufferArg::from_raw_parts(dn_dims.clone(), 3),
                BufferArg::from_raw_parts(out.clone(), n_out),
                gpu.use_plane,
            );
        }
        (out, n_out)
    }

    /// The layer for a whole prefill chunk through the tiled GEMM (`gemm.rs`): slots grouped by
    /// expert on the host (`gemm::group_slots` over the chunk's `routes`, uploaded as `perm` and
    /// `tiles`), each expert's weight tiles read once per 64 of its slots. `routes` is the
    /// `[expert, token]` buffer the router wrote (`n_slots` pairs), `x` `[n_tokens, n_embd]`.
    /// Returns `[n_slots, n_embd]` in slot order, as [`GpuExpertLayer::launch_device`] does.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_grouped(&self, gpu: &Gpu, x: &Handle, n_tokens: usize, routes: &Handle, n_slots: usize, perm: &Handle, tiles: &Handle, n_tiles: usize) -> (Handle, usize) {
        let n_h = n_slots * self.n_ff;
        let h = gpu.scratch(n_h * 4);
        let gu = gpu.const_u32(&[self.n_ff as u32, self.n_embd as u32, 0, 0]);
        let dn = gpu.const_u32(&[self.n_embd as u32, self.n_ff as u32, 0, 0]);
        unsafe {
            gemm_launch!(
                gpu,
                CubeCount::Static(self.n_ff.div_ceil(crate::gemm::TILE) as u32, n_tiles as u32, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(self.gate.0.clone(), self.gate.1),
                BufferArg::from_raw_parts(self.gate.2.clone(), self.gate.3),
                BufferArg::from_raw_parts(self.up.0.clone(), self.up.1),
                BufferArg::from_raw_parts(self.up.2.clone(), self.up.3),
                (x, n_tokens * self.n_embd),
                BufferArg::from_raw_parts(routes.clone(), 2 * n_slots),
                BufferArg::from_raw_parts(perm.clone(), n_slots),
                BufferArg::from_raw_parts(tiles.clone(), 3 * n_tiles),
                BufferArg::from_raw_parts(gu, 4),
                BufferArg::from_raw_parts(h.clone(), n_h),
                true,
                true,
                true,
            );
        }
        let n_out = n_slots * self.n_embd;
        let out = gpu.scratch(n_out * 4);
        unsafe {
            gemm_launch!(
                gpu,
                CubeCount::Static(self.n_embd.div_ceil(crate::gemm::TILE) as u32, n_tiles as u32, 1),
                CubeDim::new_1d(256),
                BufferArg::from_raw_parts(self.down.0.clone(), self.down.1),
                BufferArg::from_raw_parts(self.down.2.clone(), self.down.3),
                BufferArg::from_raw_parts(self.down.0.clone(), self.down.1),
                BufferArg::from_raw_parts(self.down.2.clone(), self.down.3),
                (h, n_h),
                BufferArg::from_raw_parts(routes.clone(), 2 * n_slots),
                BufferArg::from_raw_parts(perm.clone(), n_slots),
                BufferArg::from_raw_parts(tiles.clone(), 3 * n_tiles),
                BufferArg::from_raw_parts(dn, 4),
                BufferArg::from_raw_parts(out.clone(), n_out),
                true,
                false,
                false,
            );
        }
        (out, n_out)
    }

    pub fn n_experts(&self) -> usize {
        self.n_experts
    }

    pub fn bytes_on_device(&self) -> usize {
        self.bytes
    }

    /// Run the whole layer in **two** dispatches.
    ///
    /// `routes` is `[expert_id, token_index]` per slot, a slot being one (expert, token) pair the
    /// router chose. `x` holds `n_tokens` activation rows of `n_embd`. Returns the output handle
    /// and its length, `slots * n_embd`, in the same slot order as `routes`.
    pub fn launch(&self, gpu: &Gpu, x: &Handle, n_tokens: usize, routes: &[u32]) -> Result<(Handle, usize), String> {
        if routes.len() % 2 != 0 {
            return Err("GpuExpertLayer::launch: routes must be [expert, token] pairs".into());
        }
        let slots = routes.len() / 2;
        if slots == 0 {
            return Err("GpuExpertLayer::launch: no slots".into());
        }
        if let Some(bad) = routes.chunks(2).find(|c| c[0] as usize >= self.n_experts) {
            return Err(format!("GpuExpertLayer::launch: expert {} >= {}", bad[0], self.n_experts));
        }
        if let Some(bad) = routes.chunks(2).find(|c| c[1] as usize >= n_tokens) {
            return Err(format!("GpuExpertLayer::launch: token {} >= {n_tokens}", bad[1]));
        }
        let rh = gpu.upload_u32(routes.to_vec());
        let out = self.launch_with(gpu, x, n_tokens, &rh, routes.len(), slots, &self.gu_dims, &self.dn_dims);
        // the routes buffer must outlive the launches: it is dropped after they are queued,
        // which the runtime orders after them
        Ok(out)
    }
}

/// A fixed bank of device slots for experts of one shape (gate/up `[n_ff, n_embd]`, down its
/// transpose, Q4_0), allocated **once**, plus a few fixed staging buffers for the raw file bytes of
/// an expert being filled. Filling a slot is a DMA of the three raw slices into a staging buffer
/// (straight from the page-locked mapping when it is registered) and one repack launch per
/// projection into the slot; nothing is allocated per fill, so the device bytes are exactly
/// [`ExpertSlots::bytes`] for the life of the bank, whatever the cache does.
///
/// Why (MoE exp. #2, `docs/STAGE_RING.md`): experts uploaded one by one and kept took 7 MiB pool
/// slices plus a transient raw buffer each while being counted as 5.31 MB, and device memory grew
/// until the card ran out.
///
/// **Layout (engine step E2).** The slots are one [`GpuExpertLayer`] with `n_experts = n_slots`: one
/// contiguous `qs` and one `sc` buffer per projection. So the routed kernels address a slot exactly
/// as they address an expert of a stacked layer, from a routes buffer holding slot numbers
/// ([`ExpertSlots::bank`], `GpuExpertLayer::launch_device`), and the per-slot [`GpuExpert`] views
/// serve the host-routed prefill path from the same memory.
///
/// All work is on the calling stream, in order: a slot refilled after kernels that read its old
/// contents were queued is written only after those kernels ran, and a staging buffer is rewritten
/// only after the repack that read it.
pub struct ExpertSlots {
    bank: GpuExpertLayer,
    slots: Vec<GpuExpert>,
    staging: Vec<Handle>,
    next_stage: AtomicUsize,
    /// File bytes of one matrix (`nb * 18`).
    raw_len: usize,
    n_sc: usize,
    /// Output of [`ExpertSlots::fence`]; nothing reads it.
    fence_out: Handle,
    /// Device bytes held: the slots plus the staging buffers.
    pub bytes: usize,
}

impl ExpertSlots {
    /// Device bytes of one slot for three matrices of `nb` Q4_0 blocks each (repacked: 16 bytes of
    /// `qs` and 2 of `sc` a block, the same 18 a block as the file).
    pub fn slot_bytes(nb: usize) -> usize {
        3 * (nb * 4 + nb / 2) * 4
    }

    /// Device bytes of the staging buffers.
    pub fn staging_bytes(nb: usize, n_staging: usize) -> usize {
        n_staging * 3 * nb * 18
    }

    /// `n_slots` slots for experts whose three matrices are `shapes` (rows, cols) in the order gate,
    /// up, down, Q4_0, all with the same even block count; `n_staging` raw staging buffers.
    pub fn new(gpu: &Gpu, n_slots: usize, shapes: [(usize, usize); 3], n_staging: usize) -> Result<Self, String> {
        let nb = shapes[0].0 * shapes[0].1 / 32;
        for (r, c) in shapes {
            if c % 32 != 0 || r * c / 32 != nb {
                return Err(format!("expert slots need three Q4_0 matrices of one block count, got {shapes:?}"));
            }
        }
        if nb == 0 || nb % 2 != 0 {
            return Err(format!("expert slots need an even block count, got {nb}"));
        }
        let (n_ff, n_embd) = shapes[0];
        if shapes[1] != shapes[0] || shapes[2] != (n_embd, n_ff) {
            return Err(format!("expert slots need gate = up and down their transpose, got {shapes:?}"));
        }
        let (n_qs, n_sc) = (nb * 4, nb / 2);
        let raw_len = nb * 18;
        let n_staging = n_staging.max(1);
        // Allocated once, in CubeCL's persistent pool: exact-fit slices that the pool never sweeps.
        // The default adaptive pool carves from pages sized to the largest request seen, which left
        // ~2 GB of a P100 unused around 5 GB of slots (measured, `docs/ENGINE_E1_CACHE.md`).
        let (parts, staging): (Vec<(Handle, Handle)>, Vec<Handle>) = gpu.client.memory_persistent_allocation((), |_| {
            let parts = (0..3).map(|_| (gpu.client.empty(n_slots * n_qs * 4), gpu.client.empty(n_slots * n_sc * 4))).collect();
            let staging = (0..n_staging).map(|_| gpu.client.empty(3 * raw_len)).collect();
            (parts, staging)
        });
        let proj = |i: usize| (parts[i].0.clone(), n_slots * n_qs, parts[i].1.clone(), n_slots * n_sc);
        let bank = GpuExpertLayer {
            n_experts: n_slots,
            n_ff,
            n_embd,
            gate: proj(0),
            up: proj(1),
            down: proj(2),
            gu_dims: gpu.const_u32(&[n_ff as u32, n_embd as u32, 0]),
            dn_dims: gpu.const_u32(&[n_embd as u32, n_ff as u32, 0]),
            bytes: n_slots * Self::slot_bytes(nb),
        };
        let slots: Vec<GpuExpert> = (0..n_slots).map(|s| bank.expert(gpu, s)).collect::<Result<_, _>>()?;
        let bytes = bank.bytes + n_staging * 3 * raw_len;
        let fence_out = gpu.upload_u32(vec![0u32]);
        Ok(Self { bank, slots, staging, next_stage: AtomicUsize::new(0), raw_len, n_sc, fence_out, bytes })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// The expert held in `slot` (whatever was filled last).
    pub fn expert(&self, slot: usize) -> &GpuExpert {
        &self.slots[slot]
    }

    /// The slots as one stacked layer: `launch_device` on it takes routes holding slot numbers.
    pub fn bank(&self) -> &GpuExpertLayer {
        &self.bank
    }

    /// Fill `slot` with the expert whose raw Q4_0 file bytes are `raws` (gate, up, down; each the
    /// matrix's whole byte range). Queued on the calling stream; returns at once.
    pub fn fill(&self, gpu: &Gpu, slot: usize, raws: [&[u8]; 3]) -> Result<(), String> {
        let st = &self.staging[self.next_stage.fetch_add(1, Ordering::Relaxed) % self.staging.len()];
        let ex = &self.slots[slot];
        let n = gpu.const_u32(&[self.n_sc as u32]);
        for (j, (raw, m)) in raws.iter().zip([&ex.gate, &ex.up, &ex.down]).enumerate() {
            if raw.len() < self.raw_len {
                return Err(format!("expert slot fill: matrix {j} has {} bytes, need {}", raw.len(), self.raw_len));
            }
            let raw = &raw[..self.raw_len];
            let dst = st.clone().offset_start((j * self.raw_len) as u64).offset_end(((2 - j) * self.raw_len) as u64);
            #[cfg(feature = "cuda")]
            let reg = if gpu.host_repack() { None } else { gpu.registered_slice(raw) };
            #[cfg(not(feature = "cuda"))]
            let reg: Option<Bytes> = if gpu.host_repack() { None } else { gpu.registered_slice(raw) };
            match reg {
                Some(b) => gpu.client.write(&dst, b),
                None => {
                    // a plain byte copy: the buffer is bytes to the driver, and the old per-word `u32` conversion cost
                    // ~3-5 ms per expert on c1's CPU (the repack kernel reads the same bytes as little-endian words)
                    gpu.client.write(&dst, Bytes::from_bytes_vec(raw.to_vec()));
                }
            }
            unsafe {
                q4_0_repack_kernel::launch(
                    &gpu.client,
                    cube_count(self.n_sc, REPACK_CUBE),
                    CubeDim::new_1d(REPACK_CUBE as u32),
                    BufferArg::from_raw_parts(dst, self.raw_len / 4),
                    BufferArg::from_raw_parts(m.qs.clone(), m.n_qs),
                    BufferArg::from_raw_parts(m.sc.clone(), m.n_sc),
                    BufferArg::from_raw_parts(n.clone(), 1),
                );
            }
        }
        Ok(())
    }

    /// Device bytes of `n` prefetch landing buffers (see [`ExpertSlots::land`]).
    pub fn landing_bytes(nb: usize, n: usize) -> usize {
        n * 3 * nb * 18
    }

    /// Bytes of one expert's raw file slices (the size of a landing buffer).
    pub fn raw_expert_bytes(&self) -> usize {
        3 * self.raw_len
    }

    /// Allocate `n` landing buffers on `side` (persistent pool, once) for [`ExpertSlots::land`].
    pub fn landing_buffers(&self, gpu: &Gpu, side: &SideStream, n: usize) -> Vec<Handle> {
        let size = 3 * self.raw_len;
        gpu.on_stream(side, || gpu.client.memory_persistent_allocation((), |_| (0..n).map(|_| gpu.client.empty(size)).collect()))
    }

    /// Prefetch: copy an expert's raw Q4_0 slices (gate, up, down) into the landing buffer `lb`,
    /// queued on `side` so the copy overlaps the main stream's kernels. Returns a sentinel handle
    /// created on `side` **after** the copies: CubeCL's cross-stream ordering works by buffer cursors
    /// set when a buffer is allocated, not when it is written, so a kernel binding the (long-lived)
    /// landing buffer would not wait for this copy; a freshly allocated sentinel has a cursor after
    /// the copies, and a main-stream kernel that binds it waits on the device for them. The sentinel
    /// doubles as the repack's block-count argument, so the kernel signature does not change.
    pub fn land(&self, gpu: &Gpu, side: &SideStream, lb: &Handle, raws: [&[u8]; 3]) -> Result<Handle, String> {
        for (j, raw) in raws.iter().enumerate() {
            if raw.len() < self.raw_len {
                return Err(format!("expert landing: matrix {j} has {} bytes, need {}", raw.len(), self.raw_len));
            }
        }
        Ok(gpu.on_stream(side, || {
            for (j, raw) in raws.iter().enumerate() {
                let raw = &raw[..self.raw_len];
                let dst = lb.clone().offset_start((j * self.raw_len) as u64).offset_end(((2 - j) * self.raw_len) as u64);
                #[cfg(feature = "cuda")]
                let reg = if gpu.host_repack() { None } else { gpu.registered_slice(raw) };
                #[cfg(not(feature = "cuda"))]
                let reg: Option<Bytes> = if gpu.host_repack() { None } else { gpu.registered_slice(raw) };
                match reg {
                    Some(b) => gpu.client.write(&dst, b),
                    None => {
                        // a plain byte copy: the buffer is bytes to the driver, and the old per-word `u32` conversion cost
                        // ~3-5 ms per expert on c1's CPU (the repack kernel reads the same bytes as little-endian words)
                        gpu.client.write(&dst, Bytes::from_bytes_vec(raw.to_vec()));
                    }
                }
            }
            gpu.upload_u32(vec![self.n_sc as u32])
        }))
    }

    /// Prefetch into a spare slot: copy the raw slices into `raw_buf` and repack them into slot `phys`,
    /// all on `side`, so neither the bus nor the repack is on the main stream. `phys` must be a slot no
    /// kernel can be reading (one that no expert maps to). Returns a sentinel allocated after the
    /// repack; [`ExpertSlots::fence`] on the main stream waits for it before the slot is read.
    pub fn land_spare(&self, gpu: &Gpu, side: &SideStream, raw_buf: &Handle, phys: usize, raws: [&[u8]; 3]) -> Result<Handle, String> {
        for (j, raw) in raws.iter().enumerate() {
            if raw.len() < self.raw_len {
                return Err(format!("expert landing: matrix {j} has {} bytes, need {}", raw.len(), self.raw_len));
            }
        }
        let ex = &self.slots[phys];
        Ok(gpu.on_stream(side, || {
            let n = gpu.const_u32(&[self.n_sc as u32]);
            for (j, (raw, m)) in raws.iter().zip([&ex.gate, &ex.up, &ex.down]).enumerate() {
                let raw = &raw[..self.raw_len];
                let dst = raw_buf.clone().offset_start((j * self.raw_len) as u64).offset_end(((2 - j) * self.raw_len) as u64);
                #[cfg(feature = "cuda")]
                let reg = if gpu.host_repack() { None } else { gpu.registered_slice(raw) };
                #[cfg(not(feature = "cuda"))]
                let reg: Option<Bytes> = if gpu.host_repack() { None } else { gpu.registered_slice(raw) };
                match reg {
                    Some(b) => gpu.client.write(&dst, b),
                    None => {
                        // a plain byte copy: the buffer is bytes to the driver, and the old per-word `u32` conversion cost
                        // ~3-5 ms per expert on c1's CPU (the repack kernel reads the same bytes as little-endian words)
                        gpu.client.write(&dst, Bytes::from_bytes_vec(raw.to_vec()));
                    }
                }
                unsafe {
                    q4_0_repack_kernel::launch(
                        &gpu.client,
                        cube_count(self.n_sc, REPACK_CUBE),
                        CubeDim::new_1d(REPACK_CUBE as u32),
                        BufferArg::from_raw_parts(dst, self.raw_len / 4),
                        BufferArg::from_raw_parts(m.qs.clone(), m.n_qs),
                        BufferArg::from_raw_parts(m.sc.clone(), m.n_sc),
                        BufferArg::from_raw_parts(n.clone(), 1),
                    );
                }
            }
            gpu.upload_u32(vec![self.n_sc as u32])
        }))
    }

    /// Make the calling stream wait on the device for the side-stream work that produced `sentinel`.
    pub fn fence(&self, gpu: &Gpu, sentinel: &Handle) {
        unsafe {
            stream_fence_kernel::launch(&gpu.client, cube_count(1, 1), CubeDim::new_1d(1), BufferArg::from_raw_parts(sentinel.clone(), 1), BufferArg::from_raw_parts(self.fence_out.clone(), 1));
        }
    }

    /// Fill `slot` from a landing buffer filled by [`ExpertSlots::land`]: repack only (three launches
    /// on the calling stream), the bus already paid. `sentinel` is the handle `land` returned; binding
    /// it makes the calling stream wait on the device for the copy if it has not landed yet.
    pub fn repack_landed(&self, gpu: &Gpu, slot: usize, lb: &Handle, sentinel: &Handle) {
        let ex = &self.slots[slot];
        for (j, m) in [&ex.gate, &ex.up, &ex.down].into_iter().enumerate() {
            let src = lb.clone().offset_start((j * self.raw_len) as u64).offset_end(((2 - j) * self.raw_len) as u64);
            unsafe {
                q4_0_repack_kernel::launch(
                    &gpu.client,
                    cube_count(self.n_sc, REPACK_CUBE),
                    CubeDim::new_1d(REPACK_CUBE as u32),
                    BufferArg::from_raw_parts(src, self.raw_len / 4),
                    BufferArg::from_raw_parts(m.qs.clone(), m.n_qs),
                    BufferArg::from_raw_parts(m.sc.clone(), m.n_sc),
                    BufferArg::from_raw_parts(sentinel.clone(), 1),
                );
            }
        }
    }
}

/// The CUDA cards this process can see (the driver's order inside `CUDA_VISIBLE_DEVICES`), keyed for card-profile matching. Queries the
/// driver only; no context is created, so it is safe next to a running seat.
#[cfg(feature = "cuda")]
pub fn probe_cuda_cards() -> Vec<lb_card_profile::CardKey> {
    use cudarc::driver::result;
    // dynamic loading panics, rather than errors, on a box with no libcuda (an AMD node)
    if !matches!(std::panic::catch_unwind(|| result::init().is_ok()), Ok(true)) {
        return Vec::new();
    }
    let n = result::device::get_count().unwrap_or(0).max(0) as usize;
    (0..n)
        .map(|i| lb_card_profile::CardKey { label: format!("cuda:{i}"), name: cuda_device_name(i).unwrap_or_default(), cuda_cc: cuda_compute_capability(i), pci: None })
        .collect()
}

/// The Vulkan adapters of this machine (discrete and others), keyed for card-profile matching, with the kernel's facts where the PCI bus is
/// known. Enumeration only; no device is created.
pub fn probe_vulkan_cards() -> Vec<(lb_card_profile::CardKey, Option<lb_ternary_gpu::card_facts::CardFacts>)> {
    lb_ternary_gpu::list_adapters()
        .into_iter()
        .map(|row| {
            let facts = (!row.bus.is_empty()).then(|| lb_ternary_gpu::card_facts::read_card_facts(&row.bus)).flatten();
            let idx = row.discrete_index.map(|i| format!("discrete:{i}")).unwrap_or_else(|| row.device_type.clone());
            let key = lb_card_profile::CardKey { label: if row.bus.is_empty() { idx } else { format!("{} {idx}", row.bus) }, name: row.name, cuda_cc: None, pci: facts.as_ref().map(|f| (f.vendor, f.device)) };
            (key, facts)
        })
        .collect()
}

#[cfg(test)]
mod card_profile_tests {
    use super::*;

    #[test]
    fn gpu_less_probe_paths_do_not_panic() {
        // enumeration only; on a box with no Vulkan adapter this is an empty list
        let _ = probe_vulkan_cards();
        #[cfg(feature = "cuda")]
        let _ = probe_cuda_cards();
    }
}

/// What `--print-card-profile` shows: for every visible card (CUDA when built with the `cuda` feature, plus every Vulkan adapter) which
/// profile matched and each knob's value with its source (default / profile / env). Probes only; no device is opened.
pub fn card_profile_report() -> String {
    card_profile_report_opts(false)
}

/// [`card_profile_report`]; `full` keeps the whole source text of each profile value.
pub fn card_profile_report_opts(full: bool) -> String {
    let mut out = String::new();
    let set = lb_card_profile::ProfileSet::global();
    out += &format!("{} profiles loaded{}\n", set.profiles.len(), std::env::var("LB_CARD_PROFILE_DIR").map(|d| format!(" (built-in + {d})")).unwrap_or_else(|_| " (built-in)".into()));
    #[allow(unused_mut)]
    let mut n = 0;
    #[cfg(feature = "cuda")]
    for key in probe_cuda_cards() {
        n += 1;
        out += &lb_card_profile::format_report_opts(&lb_card_profile::resolve_quiet(&key), full);
    }
    for (key, facts) in probe_vulkan_cards() {
        n += 1;
        let r = lb_card_profile::resolve_quiet(&key);
        out += &lb_card_profile::format_report_opts(&r, full);
        if let Some(f) = facts {
            out += &format!("  card facts: {}\n", f.summary());
        }
    }
    if n == 0 {
        out += "no CUDA or Vulkan card visible\n";
    }
    out
}

/// An open device-timestamp window.
pub struct GpuWindow(cubecl::client::ProfileWindow);

/// A closed window whose device duration can be resolved.
pub struct GpuDur(cubecl::profile::ProfileDuration);

impl GpuDur {
    /// Device seconds of the window (blocks until the card has answered); None when the backend carried no measurement.
    pub fn secs(self) -> Option<f64> {
        cubecl::future::block_on(self.0.resolve()).map(|t| t.duration().as_secs_f64())
    }
}
