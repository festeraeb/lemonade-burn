//! Sixteen rows of a matrix side by side, one a SIMD lane, as a graphics card computes them (`wave16.rs`, AVX-512). For a type, a shape or a
//! processor it does not know, callers keep the row kernels of [`crate::kernels_k`].
//!
//! Types: Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS. It reads the bytes as they are in the file (`packed` = false, no second copy of the
//! weights) or tiles made once by [`Wave::pack`]. The same arithmetic as the row kernels, `f32` activations without rounding; only the order
//! of the sums differs, so the last bits of a result do too.
//!
//! `LB_WAVE=0` switches it off; `LB_WAVE=/path/libwave.so` takes the same loop from a shared library (the `wave` package in Blood).

use crate::iq_grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID};
use crate::GgmlType;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

type Tables = unsafe extern "C" fn(*const u64, usize, *const u32, usize, *const u32, usize, *mut u8, usize) -> u32;
type Rows = unsafe extern "C" fn(u32, bool, *const u8, usize, u64, *const u8, usize, *const f32, usize, *const f32, usize, u64, *mut f32, usize) -> u32;
type Units = unsafe extern "C" fn(u32, u32, bool, *const u8, usize, *const u8, usize, u64, *const u8, usize, *const f32, usize, *const f32, usize, u64, *mut f32, usize) -> u32;
type Pack = unsafe extern "C" fn(u32, *const u8, usize, u64, *const u8, usize, *mut u8, usize) -> u32;

const TABLES: usize = 5696;
/// Bytes of a packed tile: 16 rows of 256 columns.
pub fn tile(ty: GgmlType) -> usize {
    id(ty).map_or(0, tile_of)
}
/// Rows that are computed together: a matrix, and every piece of it, has a multiple of this.
pub const ROWS: usize = 16;
/// Tokens one call takes at most.
pub const TOKENS: usize = 8;

#[repr(C, align(64))]
struct Aligned([u8; TABLES]);

struct Library {
    tables: Box<Aligned>,
    rows: Rows,
    units: Units,
    pack: Pack,
    _lib: libloading::Library,
}

enum How {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    Library(Library),
}

pub struct Wave(How);

/// `n` activation rows one after another, and their sums over 32 values.
pub struct Acts<'a> {
    pub x: &'a [f32],
    sums: Vec<f32>,
    n: u64,
}

impl<'a> Acts<'a> {
    pub fn new(x: &'a [f32], n: usize) -> Self {
        Acts { x, sums: x.chunks(32).map(|c| c.iter().sum()).collect(), n: n as u64 }
    }
}

pub(crate) const Q4K: u32 = 12;
pub(crate) const Q5K: u32 = 13;
pub(crate) const Q6K: u32 = 14;
pub(crate) const IQ3XXS: u32 = 18;
pub(crate) const IQ3S: u32 = 21;
pub(crate) const IQ2S: u32 = 22;
pub(crate) const IQ4XS: u32 = 23;

fn id(ty: GgmlType) -> Option<u32> {
    Some(match ty {
        GgmlType::Q4K => Q4K,
        GgmlType::Q5K => Q5K,
        GgmlType::Q6K => Q6K,
        GgmlType::IQ4XS => IQ4XS,
        GgmlType::IQ3XXS => IQ3XXS,
        GgmlType::IQ3S => IQ3S,
        GgmlType::IQ2S => IQ2S,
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
        _ => 0,
    }
}
/// [`tile`] of a type number.
pub(crate) const fn tile_of(id: u32) -> usize {
    if matches!(id, Q5K | Q6K) { 4480 } else { 2432 }
}

/// Do the lengths belong together: `rows` rows of `cols` columns, `n` tokens?
fn fits(id: u32, packed: bool, bytes: usize, cols: usize, a: &Acts<'_>, y: usize) -> bool {
    let (b, n) = (cols / 256, a.n as usize);
    n > 0 && n <= TOKENS && b > 0 && cols % 256 == 0 && y % (ROWS * n) == 0 && a.x.len() == n * cols && a.sums.len() == n * b * 8 && bytes == y / (ROWS * n) * b * if packed { tile_of(id) } else { ROWS * block(id) }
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
        #[cfg(target_arch = "x86_64")]
        if can() {
            return Some(Wave(How::Avx512));
        }
        None
    }

    /// The same loop from a shared library.
    pub fn open(path: &str) -> Result<Self, String> {
        // asked here and not in the library, whose own code already needs AVX2
        if !can() {
            return Err("this processor has no AVX-512 (F, BW, DQ, VL)".into());
        }
        // SAFETY: the signatures are those of the package's generated header
        unsafe {
            let lib = libloading::Library::new(path).map_err(|e| e.to_string())?;
            let (t, rows, units, pack) = (
                *lib.get::<Tables>(b"wv_tables\0").map_err(|e| e.to_string())?,
                *lib.get::<Rows>(b"wv_rows\0").map_err(|e| e.to_string())?,
                *lib.get::<Units>(b"wv_units\0").map_err(|e| e.to_string())?,
                *lib.get::<Pack>(b"wv_pack\0").map_err(|e| e.to_string())?,
            );
            let mut tables = Box::new(Aligned([0; TABLES]));
            if t(IQ2S_GRID.as_ptr(), 1024, IQ3XXS_GRID.as_ptr(), 256, IQ3S_GRID.as_ptr(), 512, tables.0.as_mut_ptr(), TABLES) != 1 {
                return Err("the library refused the grids".into());
            }
            Ok(Wave(How::Library(Library { tables, rows, units, pack, _lib: lib })))
        }
    }

    pub fn name(&self) -> &'static str {
        match self.0 {
            #[cfg(target_arch = "x86_64")]
            How::Avx512 => "AVX-512, Rust",
            How::Library(_) => "library",
        }
    }

    /// Does it take matrices of this type and shape?
    pub fn takes(&self, ty: GgmlType, rows: usize, cols: usize) -> bool {
        id(ty).is_some() && rows % ROWS == 0 && cols % 256 == 0 && rows > 0 && cols > 0
    }

    /// Rows times `a.n` tokens: 16 rows of the first token, of the second, ..., then the next 16 rows.
    pub fn rows(&self, ty: GgmlType, packed: bool, bytes: &[u8], cols: usize, a: &Acts<'_>, y: &mut [f32]) {
        let id = id(ty).expect("a type of `takes`");
        let ok = fits(id, packed, bytes.len(), cols, a, y.len())
            && match &self.0 {
                // SAFETY: the processor was asked in `here`, the lengths in `fits`
                #[cfg(target_arch = "x86_64")]
                How::Avx512 => unsafe {
                    crate::wave16::run(id, packed, bytes, cols / 256, a.x, &a.sums, a.n as usize, y);
                    true
                },
                // SAFETY: slices; the library checks every length and answers 0 when one is wrong
                How::Library(l) => unsafe { (l.rows)(id, packed, bytes.as_ptr(), bytes.len(), (cols / 256) as u64, l.tables.0.as_ptr(), TABLES, a.x.as_ptr(), a.x.len(), a.sums.as_ptr(), a.sums.len(), a.n, y.as_mut_ptr(), y.len()) == 1 },
            };
        assert!(ok, "wave: {ty:?}, {} bytes, {cols} columns, {} tokens, {} results", bytes.len(), a.n, y.len());
    }

    /// Hidden units silu(gate x) * (up x), in the order of [`rows`](Self::rows).
    pub fn units(&self, (gate_ty, gate): (GgmlType, &[u8]), (up_ty, up): (GgmlType, &[u8]), packed: bool, cols: usize, a: &Acts<'_>, h: &mut [f32]) {
        if let How::Library(l) = &self.0 {
            // SAFETY: as in `rows`
            let ok = unsafe { (l.units)(id(gate_ty).expect("type"), id(up_ty).expect("type"), packed, gate.as_ptr(), gate.len(), up.as_ptr(), up.len(), (cols / 256) as u64, l.tables.0.as_ptr(), TABLES, a.x.as_ptr(), a.x.len(), a.sums.as_ptr(), a.sums.len(), a.n, h.as_mut_ptr(), h.len()) };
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

    /// Rows of the file -> tiles (`rows / 16 * cols / 256` of [`tile`] bytes, best at a multiple of 64).
    pub fn pack(&self, ty: GgmlType, bytes: &[u8], cols: usize, to: &mut [u8]) {
        let id = id(ty).expect("a type of `takes`");
        let (b, tiles) = (cols / 256, to.len() / (cols / 256 * tile_of(id)));
        let ok = cols % 256 == 0
            && to.len() == tiles * b * tile_of(id)
            && bytes.len() == tiles * ROWS * b * block(id)
            && match &self.0 {
                // SAFETY: the processor was asked in `here`, the lengths just now
                #[cfg(target_arch = "x86_64")]
                How::Avx512 => unsafe {
                    crate::wave16::pack(id, bytes, tiles, b, to);
                    true
                },
                // SAFETY: as in `rows`
                How::Library(l) => unsafe { (l.pack)(id, bytes.as_ptr(), bytes.len(), b as u64, l.tables.0.as_ptr(), TABLES, to.as_mut_ptr(), to.len()) == 1 },
            };
        assert!(ok, "wave: pack {ty:?}, {} bytes to {}", bytes.len(), to.len());
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    /// Every type, in place and packed, one token and three, against the row written out in full.
    #[test]
    fn sixteen_rows_match_the_rows_one_by_one() {
        let Some(w) = Wave::here() else { return eprintln!("no AVX-512 here: nothing tested") };
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut rnd = move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let (rows, cols, n) = (48usize, 768usize, 3usize);
        let x: Vec<f32> = (0..n * cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect();
        let (one, all) = (Acts::new(&x[..cols], 1), Acts::new(&x, n));
        for (ty, halves) in [(GgmlType::IQ2S, &[0usize][..]), (GgmlType::IQ3XXS, &[0]), (GgmlType::IQ3S, &[0]), (GgmlType::IQ4XS, &[0]), (GgmlType::Q4K, &[0, 2]), (GgmlType::Q5K, &[0, 2]), (GgmlType::Q6K, &[208])] {
            let per = block(id(ty).unwrap());
            let rb = cols / 256 * per;
            assert_eq!(Some(rb), ty.row_bytes(cols));
            let mut bytes: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
            for b in bytes.chunks_exact_mut(per) {
                halves.iter().for_each(|&o| b[o..o + 2].copy_from_slice(&half::f16::from_f32((rnd() % 1000) as f32 * 1e-5 + 1e-4).to_le_bytes()));
            }
            let mut tiles = vec![0u8; rows / ROWS * cols / 256 * tile(ty)];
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
                    assert!((got - sum).abs() <= 2e-7 * size, "{ty:?} packed {packed} row {r} token {t}: {got} for {sum}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "wave: Q4K")]
    fn a_wrong_length_is_refused() {
        let Some(w) = Wave::here() else { panic!("wave: Q4K (no AVX-512 here)") };
        let x = [0f32; 256];
        w.rows(GgmlType::Q4K, false, &[0; 16 * 144 - 1], 256, &Acts::new(&x, 1), &mut [0.0; 16]);
    }
}
