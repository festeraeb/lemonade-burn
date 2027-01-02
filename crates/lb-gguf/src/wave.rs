//! Sixteen rows of a matrix side by side, one a SIMD lane, as a graphics card computes them (`wave16.rs` for AVX-512, `lanes.rs` for any width:
//! AVX-512, AVX2 + FMA, AVX). For a type, a shape or a processor it does not know, callers keep the row kernels of [`crate::kernels_k`].
//!
//! Types: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS (widths that are multiples of 256), Q4_0, Q8_0, IQ4_NL,
//! MXFP4 (of 32) and NVFP4 (of 64). It reads the bytes as they are in the file (`packed` = false, no second copy of the
//! weights) or tiles made once by [`Wave::pack`]. The same arithmetic as the row kernels, `f32` activations without rounding; only the order
//! of the sums differs, so the last bits of a result do too.
//!
//! `LB_WAVE=0` switches it off; `avx512`, `avx2` or `avx` take a level by name (`lanes512`: `lanes.rs` for every type); `LB_WAVE=/path/libwave.so` takes the same loop from a shared library (the `wave` package in Blood).

#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code, irrefutable_let_patterns))]

use crate::iq_grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID};
use crate::GgmlType;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

type Tables = unsafe extern "C" fn(*const u64, usize, *const u32, usize, *const u32, usize, *mut u8, usize) -> u32;
type Rows = unsafe extern "C" fn(u32, bool, *const u8, usize, u64, *const u8, usize, *const f32, usize, *const f32, usize, u64, *mut f32, usize) -> u32;
type Units = unsafe extern "C" fn(u32, u32, bool, *const u8, usize, *const u8, usize, u64, *const u8, usize, *const f32, usize, *const f32, usize, u64, *mut f32, usize) -> u32;
type Pack = unsafe extern "C" fn(u32, *const u8, usize, u64, *const u8, usize, *mut u8, usize) -> u32;

type More = unsafe extern "C" fn(*const u64, usize, *const u64, usize, *mut u8, usize) -> u32;

/// Bytes of a library's tables: for the seven types of `wave16.rs`, and for all (`wv_more`).
const TABLES: usize = 7232;
const ALL_TABLES: usize = 10304;
/// Rows that are computed together: a matrix, and every piece of it, has a multiple of this.
pub const ROWS: usize = 16;
/// Tokens one call takes at most.
pub const TOKENS: usize = 8;

#[repr(C, align(64))]
struct Aligned([u8; ALL_TABLES]);

struct Library {
    tables: Box<Aligned>,
    rows: Rows,
    units: Units,
    pack: Pack,
    /// bytes of `tables` it takes; `ALL_TABLES`: it knows every type
    len: usize,
    /// 1 AVX, 2 AVX2 + FMA, 3 AVX-512
    level: u32,
    _lib: libloading::Library,
}

enum How {
    /// `wave16.rs` for the types it knows, `lanes.rs` for the others
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// `lanes.rs`
    #[cfg(target_arch = "x86_64")]
    Lanes(Level),
    Library(Library),
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Level {
    Avx,
    Avx2,
    Avx512,
}

pub struct Wave(How);

/// `n` activation rows one after another, and their sums over 32 values.
pub struct Acts<'a> {
    pub x: &'a [f32],
    sums: Vec<f32>,
    n: u64,
    /// `x` as `lanes.rs` wants it for a weight type, made when the first rows of that type come
    #[cfg(target_arch = "x86_64")]
    ready: [OnceLock<Vec<f32>>; 16],
}

impl<'a> Acts<'a> {
    pub fn new(x: &'a [f32], n: usize) -> Self {
        Acts { x, sums: x.chunks(32).map(|c| c.iter().sum()).collect(), n: n as u64, #[cfg(target_arch = "x86_64")] ready: Default::default() }
    }
}

pub(crate) const Q40: u32 = 2;
pub(crate) const Q80: u32 = 8;
pub(crate) const Q2K: u32 = 10;
pub(crate) const Q3K: u32 = 11;
pub(crate) const Q4K: u32 = 12;
pub(crate) const Q5K: u32 = 13;
pub(crate) const Q6K: u32 = 14;
pub(crate) const IQ2XXS: u32 = 16;
pub(crate) const IQ2XS: u32 = 17;
pub(crate) const IQ3XXS: u32 = 18;
pub(crate) const IQ4NL: u32 = 20;
pub(crate) const IQ3S: u32 = 21;
pub(crate) const IQ2S: u32 = 22;
pub(crate) const IQ4XS: u32 = 23;
pub(crate) const MXFP4: u32 = 39;
pub(crate) const NVFP4: u32 = 40;

fn id(ty: GgmlType) -> Option<u32> {
    Some(match ty {
        GgmlType::Q4K => Q4K,
        GgmlType::Q5K => Q5K,
        GgmlType::Q6K => Q6K,
        GgmlType::IQ4XS => IQ4XS,
        GgmlType::IQ3XXS => IQ3XXS,
        GgmlType::IQ3S => IQ3S,
        GgmlType::IQ2S => IQ2S,
        GgmlType::IQ2XS => IQ2XS,
        GgmlType::IQ2XXS => IQ2XXS,
        GgmlType::Q2K => Q2K,
        GgmlType::Q3K => Q3K,
        GgmlType::Q4_0 => Q40,
        GgmlType::Q8_0 => Q80,
        GgmlType::IQ4NL => IQ4NL,
        GgmlType::MXFP4 => MXFP4,
        GgmlType::NVFP4 => NVFP4,
        _ => return None,
    })
}

/// Bytes of 256 values of one row in the file.
pub(crate) const fn block(id: u32) -> usize {
    match id {
        Q4K => 144,
        Q5K => 176,
        Q6K => 210,
        IQ3XXS => 98,
        IQ3S => 110,
        IQ2S => 82,
        IQ4XS => 136,
        IQ2XS => 74,
        IQ2XXS => 66,
        Q2K => 84,
        Q3K => 110,
        Q40 | IQ4NL | NVFP4 => 144,
        MXFP4 => 136,
        Q80 => 272,
        _ => 0,
    }
}
/// Columns of a block of the file.
pub(crate) const fn unit(id: u32) -> usize {
    match id {
        Q40 | IQ4NL | MXFP4 | Q80 => 32,
        NVFP4 => 64,
        _ => 256,
    }
}
/// Bytes of a block of the file.
pub(crate) const fn step(id: u32) -> usize {
    block(id) * unit(id) / 256
}
/// The types of `wave16.rs`.
const fn of_sixteen(id: u32) -> bool {
    matches!(id, Q4K | Q5K | Q6K | IQ2S | IQ3XXS | IQ3S | IQ4XS)
}
pub(crate) const fn tile_of(id: u32) -> usize {
    match id {
        Q5K | Q6K => 4480,
        Q80 => 4608,
        Q40 | IQ4NL | MXFP4 => 2560,
        NVFP4 => 3072,
        Q2K => 2688,
        _ => 2432,
    }
}

static OFF: AtomicBool = AtomicBool::new(false);

/// For comparisons in one process: with `false` every caller uses the row kernels.
pub fn set_on(on: bool) {
    OFF.store(!on, Ordering::Relaxed);
}

/// The sixteen-row loop of this processor; `None` where there is none, or with `LB_WAVE=0`.
pub fn get() -> Option<&'static Wave> {
    static W: OnceLock<Option<Wave>> = OnceLock::new();
    if OFF.load(Ordering::Relaxed) {
        return None;
    }
    W.get_or_init(|| match std::env::var("LB_WAVE").as_deref() {
        Ok("0") => None,
        Err(_) | Ok("" | "1") => Wave::here(),
        Ok(name) if Wave::NAMES.contains(&name) => {
            let w = Wave::named(name);
            if w.is_none() {
                eprintln!("lb-gguf: LB_WAVE={name}: not on this processor; the row kernels are used");
            }
            w
        }
        Ok(path) => match Wave::open(path) {
            Ok(w) => {
                eprintln!("lb-gguf: sixteen rows at a time through {path}");
                Some(w)
            }
            Err(e) => {
                eprintln!("lb-gguf: LB_WAVE={path}: {e}; the row kernels are used");
                None
            }
        },
    })
    .as_ref()
}

#[cfg(target_arch = "x86_64")]
fn can() -> bool {
    crate::wave16::can()
}
#[cfg(not(target_arch = "x86_64"))]
fn can() -> bool {
    false
}

impl Wave {
    /// The loop in this crate, where the processor has what it needs.
    pub fn here() -> Option<Self> {
        ["avx512", "avx2", "avx"].into_iter().find_map(Wave::named)
    }

    /// What `LB_WAVE` takes besides a path.
    pub const NAMES: [&str; 4] = ["avx512", "lanes512", "avx2", "avx"];

    /// A level by its name; `None` where the processor does not have it.
    pub fn named(name: &str) -> Option<Self> {
        #[cfg(target_arch = "x86_64")]
        {
            let f16c = is_x86_feature_detected!("avx") && is_x86_feature_detected!("f16c");
            return match name {
                "avx512" if can() => Some(Wave(How::Avx512)),
                "lanes512" if can() => Some(Wave(How::Lanes(Level::Avx512))),
                "avx2" if f16c && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") => Some(Wave(How::Lanes(Level::Avx2))),
                "avx" if f16c => Some(Wave(How::Lanes(Level::Avx))),
                _ => None,
            };
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = name;
            None
        }
    }

    /// The level of the row code of Q8_0 and MXFP4 (`kern.rs`), where there is one.
    #[cfg(target_arch = "x86_64")]
    fn kern(&self, id: u32) -> Option<crate::kern::Simd> {
        use crate::kern::Simd;
        match (&self.0, self.lanes(id)) {
            (_, Some(Level::Avx512)) | (How::Library(Library { level: 3, .. }), _) => Some(Simd::Avx512),
            (_, Some(Level::Avx2)) | (How::Library(Library { level: 2, .. }), _) => Some(Simd::Avx2),
            _ => None,
        }
    }

    /// The level of `lanes.rs` that computes a type here.
    #[cfg(target_arch = "x86_64")]
    fn lanes(&self, id: u32) -> Option<Level> {
        match self.0 {
            How::Lanes(l) => Some(l),
            How::Avx512 if !of_sixteen(id) => Some(Level::Avx512),
            _ => None,
        }
    }

    /// Bytes of a packed tile: 16 rows of 256 columns (or of the last columns, where the width is no multiple of 256).
    pub fn tile(&self, ty: GgmlType) -> usize {
        let Some(id) = id(ty) else { return 0 };
        #[cfg(target_arch = "x86_64")]
        if self.lanes(id).is_some() {
            return crate::lanes::tile(id);
        }
        tile_of(id)
    }

    /// Bytes of a row: in the file, or its share of the tiles.
    pub fn row_bytes(&self, ty: GgmlType, cols: usize, packed: bool) -> usize {
        if packed { cols.div_ceil(256) * self.tile(ty) / ROWS } else { ty.row_bytes(cols).unwrap_or(0) }
    }

    /// Do the lengths belong together: rows of `cols` columns, `a.n` tokens?
    fn fits(&self, ty: GgmlType, packed: bool, bytes: usize, cols: usize, a: &Acts<'_>, y: usize) -> bool {
        let n = a.n as usize;
        n > 0 && n <= TOKENS && self.takes(ty, ROWS, cols) && y % (ROWS * n) == 0 && a.x.len() == n * cols && bytes == y / n * self.row_bytes(ty, cols, packed)
    }

    /// The same loop from a shared library.
    pub fn open(path: &str) -> Result<Self, String> {
        // SAFETY: the signatures are those of the package's generated header
        unsafe {
            let lib = libloading::Library::new(path).map_err(|e| e.to_string())?;
            // what it was compiled for; a library that does not say needs AVX-512
            let level = lib.get::<unsafe extern "C" fn() -> u32>(b"wv_level\0").map_or(3, |f| f());
            let here = match level {
                1 => Wave::named("avx").is_some(),
                2 => Wave::named("avx2").is_some(),
                _ => can(),
            };
            if !here {
                return Err(format!("made for {}, which this processor does not have", ["", "AVX + F16C", "AVX2 + FMA", "AVX-512 (F, BW, DQ, VL)"][level.clamp(1, 3) as usize]));
            }
            let (t, rows, units, pack) = (
                *lib.get::<Tables>(b"wv_tables\0").map_err(|e| e.to_string())?,
                *lib.get::<Rows>(b"wv_rows\0").map_err(|e| e.to_string())?,
                *lib.get::<Units>(b"wv_units\0").map_err(|e| e.to_string())?,
                *lib.get::<Pack>(b"wv_pack\0").map_err(|e| e.to_string())?,
            );
            let mut tables = Box::new(Aligned([0; ALL_TABLES]));
            let more = lib.get::<More>(b"wv_more\0").map(|f| *f).ok();
            let len = if more.is_some() { ALL_TABLES } else { TABLES };
            if t(IQ2S_GRID.as_ptr(), 1024, IQ3XXS_GRID.as_ptr(), 256, IQ3S_GRID.as_ptr(), 512, tables.0.as_mut_ptr(), len) != 1 || more.is_some_and(|f| f(crate::iq_grids::IQ2XS_GRID.as_ptr(), 512, crate::iq_grids::IQ2XXS_GRID.as_ptr(), 256, tables.0.as_mut_ptr(), len) != 1) {
                return Err("the library refused the grids".into());
            }
            Ok(Wave(How::Library(Library { tables, rows, units, pack, len, level, _lib: lib })))
        }
    }

    pub fn name(&self) -> &'static str {
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            How::Avx512 => "AVX-512",
            #[cfg(target_arch = "x86_64")]
            How::Lanes(Level::Avx512) => "AVX-512, lanes.rs",
            #[cfg(target_arch = "x86_64")]
            How::Lanes(Level::Avx2) => "AVX2 + FMA",
            #[cfg(target_arch = "x86_64")]
            How::Lanes(Level::Avx) => "AVX",
            How::Library(_) => "library",
        }
    }

    /// Does it take matrices of this type and shape?
    pub fn takes(&self, ty: GgmlType, rows: usize, cols: usize) -> bool {
        id(ty).is_some_and(|id| match &self.0 {
            How::Library(l) => cols % 256 == 0 && (of_sixteen(id) || l.len == ALL_TABLES),
            #[cfg(target_arch = "x86_64")]
            _ => cols % unit(id) == 0,
        }) && rows % ROWS == 0 && rows > 0 && cols > 0
    }

    /// Rows times `a.n` tokens: 16 rows of the first token, of the second, ..., then the next 16 rows.
    pub fn rows(&self, ty: GgmlType, packed: bool, bytes: &[u8], cols: usize, a: &Acts<'_>, y: &mut [f32]) {
        let id = id(ty).expect("a type of `takes`");
        let ok = self.fits(ty, packed, bytes.len(), cols, a, y.len())
            && match &self.0 {
                // these two have row code that nothing here beats while the bytes stay as they are
                #[cfg(target_arch = "x86_64")]
                _ if !packed && matches!(id, Q80 | MXFP4) && self.kern(id).is_some() => {
                    use crate::kern::{rows_mul, Rows};
                    let (n, rb) = (a.n as usize, bytes.len() / (y.len() / a.n as usize));
                    let s = self.kern(id).expect("asked just now");
                    for (b, y) in bytes.chunks_exact(ROWS * rb).zip(y.chunks_exact_mut(ROWS * n)) {
                        // SAFETY: the lengths were checked in `fits`: 16 rows, `n` tokens of `cols` values, 16 results each
                        unsafe { rows_mul(s, &Rows { ty, ptr: b.as_ptr(), rows: ROWS, cols, rb }, a.x.as_ptr(), cols, n, y.as_mut_ptr(), ROWS) };
                    }
                    true
                }
                #[cfg(target_arch = "x86_64")]
                _ if self.lanes(id).is_some() => {
                    use crate::lanes::*;
                    let slot = [Q40, Q80, Q2K, Q3K, Q4K, Q5K, Q6K, IQ2XXS, IQ2XS, IQ3XXS, IQ4NL, IQ3S, IQ2S, IQ4XS, MXFP4, NVFP4].iter().position(|t| *t == id).expect("type");
                    let (x, c) = (a.ready[slot].get_or_init(|| ready(id, a.x, cols)), Call { packed, rows: y.len() / a.n as usize, cols, rb: ty.row_bytes(cols).unwrap_or(0), tokens: a.n as usize });
                    // SAFETY: the processor was asked in `named`, the lengths in `fits`
                    unsafe {
                        match self.lanes(id) {
                            Some(Level::Avx512) => run_avx512(id, c, bytes.as_ptr(), x, y),
                            Some(Level::Avx2) => run_avx2(id, c, bytes.as_ptr(), x, y),
                            _ => run_avx(id, c, bytes.as_ptr(), x, y),
                        }
                    }
                    true
                }
                #[cfg(target_arch = "x86_64")]
                How::Lanes(_) => unreachable!(),
                // SAFETY: the processor was asked in `here`, the lengths in `fits`
                #[cfg(target_arch = "x86_64")]
                How::Avx512 => unsafe {
                    crate::wave16::run(id, packed, bytes, cols / 256, a.x, &a.sums, a.n as usize, y);
                    true
                },
                // SAFETY: slices; the library checks every length and answers 0 when one is wrong
                How::Library(l) => unsafe { (l.rows)(id, packed, bytes.as_ptr(), bytes.len(), (cols / 256) as u64, l.tables.0.as_ptr(), l.len, a.x.as_ptr(), a.x.len(), a.sums.as_ptr(), a.sums.len(), a.n, y.as_mut_ptr(), y.len()) == 1 },
            };
        assert!(ok, "wave: {ty:?}, {} bytes, {cols} columns, {} tokens, {} results", bytes.len(), a.n, y.len());
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) const AVX: Wave = Wave(How::Lanes(Level::Avx));

    /// `outs[t][r] = row r of m . xs[t]` for the rows that make whole sixteens, wherever the rows and the inputs lie; answers how many rows it
    /// did. 0: another way is better here, or it does not know the type.
    ///
    /// # Safety
    /// Every `xs[t]` holds `m.cols` values; every `outs[t]` has room for `m.rows` values nobody else writes.
    pub unsafe fn rows_at(&self, m: &crate::kern::Rows, xs: &[*const f32], outs: &[*mut f32]) -> usize {
        #[cfg(target_arch = "x86_64")]
        if let (Some(id), whole @ 1..) = (id(m.ty), m.rows / ROWS * ROWS) {
            use crate::lanes::*;
            let level = match self.0 {
                How::Lanes(l) => l,
                How::Avx512 => Level::Avx512,
                How::Library(_) => return 0,
            };
            if !self.takes(m.ty, whole, m.cols) || matches!(id, Q80 | MXFP4) && level != Level::Avx {
                return 0;
            }
            for (xs, outs) in xs.chunks(TOKENS).zip(outs.chunks(TOKENS)) {
                let n = xs.len();
                let mut flat = Vec::with_capacity(n * m.cols);
                xs.iter().for_each(|x| flat.extend_from_slice(std::slice::from_raw_parts(*x, m.cols)));
                let (x, c) = (ready(id, &flat, m.cols), Call { packed: false, rows: whole, cols: m.cols, rb: m.rb, tokens: n });
                let mut y = vec![0f32; whole * n];
                match level {
                    Level::Avx512 => run_avx512(id, c, m.ptr, &x, &mut y),
                    Level::Avx2 => run_avx2(id, c, m.ptr, &x, &mut y),
                    Level::Avx => run_avx(id, c, m.ptr, &x, &mut y),
                }
                for (i, v) in y.chunks_exact(ROWS).enumerate() {
                    std::ptr::copy_nonoverlapping(v.as_ptr(), outs[i % n].add(i / n * ROWS), ROWS);
                }
            }
            return whole;
        }
        let _ = (m, xs, outs);
        0
    }

    /// Hidden units silu(gate x) * (up x), in the order of [`rows`](Self::rows).
    pub fn units(&self, (gate_ty, gate): (GgmlType, &[u8]), (up_ty, up): (GgmlType, &[u8]), packed: bool, cols: usize, a: &Acts<'_>, h: &mut [f32]) {
        if let How::Library(l) = &self.0 {
            // SAFETY: as in `rows`
            let ok = unsafe { (l.units)(id(gate_ty).expect("type"), id(up_ty).expect("type"), packed, gate.as_ptr(), gate.len(), up.as_ptr(), up.len(), (cols / 256) as u64, l.tables.0.as_ptr(), l.len, a.x.as_ptr(), a.x.len(), a.sums.as_ptr(), a.sums.len(), a.n, h.as_mut_ptr(), h.len()) };
            assert_eq!(ok, 1, "wave: {gate_ty:?} {up_ty:?}, {} and {} bytes, {cols} columns, {} tokens, {} results", gate.len(), up.len(), a.n, h.len());
            return;
        }
        const AT_ONCE: usize = 2 * ROWS * TOKENS;
        let (step, n) = (AT_ONCE.min(h.len()), h.len().max(1));
        let mut g = [0f32; AT_ONCE];
        // both matrices in pieces of 32 rows a token at most, so that gate and up of a piece meet in the first cache
        let piece = step / (ROWS * a.n as usize) * ROWS * a.n as usize;
        for (i, h) in h.chunks_mut(piece.max(1)).enumerate() {
            let of = |b: &[u8]| b.len() * (i * piece) / n..b.len() * (i * piece + h.len()) / n;
            let g = &mut g[..h.len()];
            self.rows(gate_ty, packed, &gate[of(gate)], cols, a, g);
            self.rows(up_ty, packed, &up[of(up)], cols, a, h);
            h.iter_mut().zip(g).for_each(|(h, g)| *h *= *g / (1.0 + (-*g).exp()));
        }
    }

    /// Rows of the file -> tiles (`rows / 16 * cols / 256` of [`tile`](Self::tile) bytes, best at a multiple of 64).
    pub fn pack(&self, ty: GgmlType, bytes: &[u8], cols: usize, to: &mut [u8]) {
        let id = id(ty).expect("a type of `takes`");
        let b = cols.div_ceil(256);
        let tiles = to.len() / (b * self.tile(ty)).max(1);
        let ok = self.takes(ty, ROWS, cols)
            && to.len() == tiles * b * self.tile(ty)
            && Some(bytes.len()) == ty.row_bytes(cols).map(|r| tiles * ROWS * r)
            && match &self.0 {
                #[cfg(target_arch = "x86_64")]
                _ if self.lanes(id).is_some() => {
                    use crate::lanes::*;
                    let c = Call { packed: false, rows: tiles * ROWS, cols, rb: ty.row_bytes(cols).unwrap_or(0), tokens: 0 };
                    // SAFETY: as in `rows`
                    unsafe {
                        match self.lanes(id) {
                            Some(Level::Avx512) => pack_avx512(id, c, bytes, to),
                            Some(Level::Avx2) => pack_avx2(id, c, bytes, to),
                            _ => pack_avx(id, c, bytes, to),
                        }
                    }
                    true
                }
                #[cfg(target_arch = "x86_64")]
                How::Lanes(_) => unreachable!(),
                // SAFETY: the processor was asked in `here`, the lengths just now
                #[cfg(target_arch = "x86_64")]
                How::Avx512 => unsafe {
                    crate::wave16::pack(id, bytes, tiles, b, to);
                    true
                },
                // SAFETY: as in `rows`
                How::Library(l) => unsafe { (l.pack)(id, bytes.as_ptr(), bytes.len(), b as u64, l.tables.0.as_ptr(), l.len, to.as_mut_ptr(), to.len()) == 1 },
            };
        assert!(ok, "wave: pack {ty:?}, {} bytes to {}", bytes.len(), to.len());
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Every type at every level this processor has, in place and packed, one token and three, against the row written out in full.
    #[test]
    fn sixteen_rows_match_the_rows_one_by_one() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        use GgmlType::*;
        let all: [(GgmlType, &[usize]); 16] = [(IQ2S, &[0]), (IQ3XXS, &[0]), (IQ3S, &[0]), (IQ4XS, &[0]), (Q4K, &[0, 2]), (Q5K, &[0, 2]), (Q6K, &[208]), (Q2K, &[80, 82]), (Q3K, &[108]), (IQ2XS, &[0]), (IQ2XXS, &[0]), (Q4_0, &[0]), (Q8_0, &[0]), (IQ4NL, &[0]), (MXFP4, &[]), (NVFP4, &[])];
        // WAVE_LIB=/path/libwave.so: a library as well
        let lib = std::env::var("WAVE_LIB").ok();
        for name in Wave::NAMES.into_iter().chain(lib.as_deref()) {
            let w = if Some(name) == lib.as_deref() { Some(Wave::open(name).expect("the library")) } else { Wave::named(name) };
            let Some(w) = w else {
                eprintln!("no {name} here: not tested");
                continue;
            };
            for (ty, halves) in all {
                let (unit, per) = ty.block().unwrap();
                for cols in [768usize, 256, 1152, 64] {
                    if cols % unit != 0 {
                        assert!(!w.takes(ty, 16, cols));
                        continue;
                    }
                    if !w.takes(ty, 16, cols) {
                        assert!(matches!(w.0, How::Library(_)) && cols % 256 != 0);
                        continue;
                    }
                    let (rows, n) = (48usize, 3usize);
                    let x: Vec<f32> = (0..n * cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
                    let (one, all) = (Acts::new(&x[..cols], 1), Acts::new(&x, n));
                    let rb = ty.row_bytes(cols).unwrap();
                    let mut bytes: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
                    for b in bytes.chunks_exact_mut(per) {
                        halves.iter().for_each(|&o| b[o..o + 2].copy_from_slice(&half::f16::from_f32((rnd() % 1000) as f32 * 1e-5 + 1e-4).to_le_bytes()));
                        if ty == MXFP4 {
                            b[0] = 110 + b[0] % 16;
                        }
                    }
                    let mut tiles = vec![0u8; rows * w.row_bytes(ty, cols, true)];
                    w.pack(ty, &bytes, cols, &mut tiles);
                    let mut row = vec![0f32; cols];
                    for (packed, a) in [(false, &one), (true, &one), (false, &all), (true, &all)] {
                        let n = a.n as usize;
                        let mut y = vec![f32::NAN; n * rows];
                        w.rows(ty, packed, if packed { &tiles } else { &bytes }, cols, a, &mut y);
                        for (r, t) in (0..rows).flat_map(|r| (0..n).map(move |t| (r, t))) {
                            ty.dequant_row(&bytes[r * rb..(r + 1) * rb], &mut row);
                            let (sum, size) = row.iter().zip(&x[t * cols..]).fold((0f64, 0f64), |(s, m), (w, x)| (s + *w as f64 * *x as f64, m + (*w as f64 * *x as f64).abs()));
                            let got = y[(r / ROWS * n + t) * ROWS + r % ROWS] as f64;
                            assert!((got - sum).abs() <= 3e-7 * size, "{name} {ty:?} {cols} columns packed {packed} row {r} token {t}: {got} for {sum}, {:.1e}", (got - sum).abs() / size);
                        }
                    }
                }
            }
        }
    }

    /// Pieces of longer rows, 23 of them, two tokens: whole sixteens done, the rest left alone.
    #[test]
    fn rows_that_lie_apart() {
        let (ty, rows, cols, long) = (GgmlType::IQ2XS, 23usize, 512usize, 1024usize);
        let (rb, part) = (ty.row_bytes(long).unwrap(), ty.row_bytes(cols).unwrap());
        let mut bytes: Vec<u8> = (0..rows * rb).map(|i| (i * 167 % 251) as u8).collect();
        bytes.chunks_exact_mut(74).enumerate().for_each(|(i, b)| b[..2].copy_from_slice(&half::f16::from_f32(1e-3 + i as f32 * 1e-5).to_le_bytes()));
        let x: Vec<f32> = (0..2 * cols).map(|i| (i * 7919 % 1013) as f32 / 1013.0 - 0.5).collect();
        let mut row = vec![0f32; cols];
        for w in Wave::NAMES.into_iter().filter_map(Wave::named) {
            let mut y = vec![f32::NAN; 2 * rows];
            let m = crate::kern::Rows { ty, ptr: bytes[rb - part..].as_ptr(), rows, cols, rb };
            // SAFETY: 23 rows of `part` bytes, `rb` apart, end with the bytes; two inputs, two outputs of 23
            let done = unsafe { w.rows_at(&m, &[x.as_ptr(), x[cols..].as_ptr()], &[y.as_mut_ptr(), y.as_mut_ptr().add(rows)]) };
            assert_eq!(done, 16);
            for (r, t) in (0..rows).flat_map(|r| [(r, 0), (r, 1)]) {
                ty.dequant_row(&bytes[r * rb + rb - part..(r + 1) * rb], &mut row);
                let (sum, size) = row.iter().zip(&x[t * cols..]).fold((0f64, 0f64), |(s, m), (w, x)| (s + *w as f64 * *x as f64, m + (*w as f64 * *x as f64).abs()));
                let got = y[t * rows + r];
                assert!(if r < 16 { (got as f64 - sum).abs() <= 3e-7 * size } else { got.is_nan() }, "{} row {r} token {t}: {got} for {sum}", w.name());
            }
        }
    }

    #[test]
    #[should_panic(expected = "wave: Q4K")]
    fn a_wrong_length_is_refused() {
        let Some(w) = Wave::here() else { panic!("wave: Q4K (no AVX here)") };
        let x = [0f32; 256];
        w.rows(GgmlType::Q4K, false, &[0; 16 * 144 - 1], 256, &Acts::new(&x, 1), &mut [0.0; 16]);
    }
}
