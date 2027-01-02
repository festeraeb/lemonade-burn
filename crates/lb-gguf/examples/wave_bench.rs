//! Sixteen rows side by side (`lb_gguf::wave`) against the row kernels: `wave_bench [cols=2048] [rows=512] [type]` checks the loop against
//! unpack-and-multiply for every type it knows, then times both, one thread. `LB_WAVE=avx2` (see `lb_gguf::wave`) takes a level; the row
//! kernels are then those such a processor would use.
use lb_gguf::kern::{rows_dot, Rows, Simd};
use lb_gguf::kernels_f32x::{dot_nvfp4_at, dot_q4_0_f32x_at};
use lb_gguf::kernels_i8::SimdLevel;
use lb_gguf::kernels_k::{dot_row, ActF32, KLevel};
use lb_gguf::wave::{self, Acts};
use lb_gguf::{GgmlType, QuantMat};
use std::time::Instant;
use GgmlType::*;

fn main() {
    let arg = |i: usize, d: usize| std::env::args().nth(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (cols, rows) = (arg(1, 2048), arg(2, 512) / 16 * 16);
    let only = std::env::args().nth(3);
    let w = wave::get().expect("no sixteen-row loop here, or LB_WAVE names none");
    // BASE=avx, avx2: the row kernels of that level, for a library
    let base = std::env::var("BASE").map_or(w.name(), |b| if b == "avx" { "AVX" } else if b == "avx2" { "AVX2 + FMA" } else { "" });
    let (k, s, l) = match base {
        "AVX" => (KLevel::Avx, Simd::None, SimdLevel::Scalar),
        "AVX2 + FMA" => (KLevel::Avx, Simd::Avx2, SimdLevel::Avx2),
        _ => (KLevel::Avx512, Simd::Avx512, SimdLevel::Avx512),
    };
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    let xs: Vec<Vec<f32>> = (0..4).map(|_| (0..cols).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect()).collect();
    let flat: Vec<f32> = xs.concat();
    println!("{}: {rows} rows x {cols}; ns a row, one thread, best of 15", w.name());
    println!("{:>8} {:>7} {:>9} {:>6} {:>7} {:>6} {:>7} {:>11} {:>8}", "", "rows", "in place", "", "tiles", "", "bytes", "4 tokens", "error");
    for (ty, at) in [(Q2K, &[80usize, 82][..]), (Q3K, &[108]), (Q4K, &[0, 2]), (Q5K, &[0, 2]), (Q6K, &[208]), (IQ2XXS, &[0]), (IQ2XS, &[0]), (IQ2S, &[0]), (IQ3XXS, &[0]), (IQ3S, &[0]), (IQ4XS, &[0]), (IQ4NL, &[0]), (Q4_0, &[0]), (Q8_0, &[0]), (MXFP4, &[]), (NVFP4, &[])] {
        if only.as_ref().is_some_and(|o| *o != ty.name()) || !w.takes(ty, rows, cols) {
            continue;
        }
        let rb = ty.row_bytes(cols).unwrap();
        let mut bytes: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        for b in bytes.chunks_exact_mut(ty.block().unwrap().1) {
            for &o in at { b[o..o + 2].copy_from_slice(&half::f16::from_f32((rnd() % 1000) as f32 * 1e-5 + 1e-4).to_le_bytes()); }
            if ty == MXFP4 { b[0] = 110 + b[0] % 16; }
        }
        let size = rows * w.row_bytes(ty, cols, true);
        let mut tiles = vec![0u8; size + 64];
        let o = tiles.as_ptr().align_offset(64);
        w.pack(ty, &bytes, cols, &mut tiles[o..o + size]);
        let mut out = vec![0f32; rows * 4];
        // the activations are made ready anew in every run, as for a real matrix
        let run = |packed: bool, n: usize, out: &mut [f32]| w.rows(ty, packed, if packed { &tiles[o..o + size] } else { &bytes }, cols, &Acts::new(&flat[..n * cols], n), &mut out[..n * rows]);
        // check: largest difference to an f64 sum, against the size of the sum of magnitudes
        let (mut row, mut worst) = (vec![0f32; cols], 0f64);
        for (packed, n) in [(false, 1), (true, 1), (false, 4)] {
            run(packed, n, &mut out);
            for r in 0..rows.min(64) {
                ty.dequant_row(&bytes[r * rb..(r + 1) * rb], &mut row);
                for t in 0..n {
                    let (e, m) = row.iter().zip(&xs[t]).fold((0f64, 0f64), |(e, m), (w, x)| (e + *w as f64 * *x as f64, m + (*w as f64 * *x as f64).abs()));
                    worst = worst.max((out[(r / 16 * n + t) * 16 + r % 16] as f64 - e).abs() / m);
                }
            }
        }
        let time = |f: &mut dyn FnMut()| (0..15).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min) / rows as f64 * 1e9;
        let (mut sc, mut o1) = (vec![0f32; cols], vec![0f32; rows]);
        let act = ActF32::new(&xs[0]);
        let m = Rows::of(&QuantMat::new(ty, rows, cols, &bytes));
        let each = |o1: &mut [f32], f: &mut dyn FnMut(&[u8]) -> f32| bytes.chunks_exact(rb).zip(o1).for_each(|(b, o)| *o = f(b));
        let old = time(&mut || match ty {
            // SAFETY: `o1` holds `rows` values, the activations `cols`
            Q8_0 | MXFP4 => unsafe { rows_dot(s, &m, xs[0].as_ptr(), o1.as_mut_ptr()) },
            Q4_0 => each(&mut o1, &mut |b| dot_q4_0_f32x_at(l, b, &xs[0])),
            NVFP4 => each(&mut o1, &mut |b| dot_nvfp4_at(l, b, &xs[0])),
            _ => each(&mut o1, &mut |b| dot_row(k, ty, b, &act, &mut sc)),
        });
        let (ip, pk, ip4) = (time(&mut || run(false, 1, &mut out)), time(&mut || run(true, 1, &mut out)), time(&mut || run(false, 4, &mut out)) / 4.0);
        println!("{:>8} {old:7.1} {ip:9.1} x{:<5.2} {pk:7.1} x{:<5.2} {:7.2} {ip4:11.1} {worst:8.1e}", ty.name(), old / ip, old / pk, w.row_bytes(ty, cols, true) as f64 / rb as f64);
    }
}
