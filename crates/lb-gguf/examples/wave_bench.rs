//! Sixteen rows side by side (`lb_gguf::wave`) against the row kernels: `wave_bench [cols=2048] [rows=512]` checks the
//! loop against unpack-and-multiply for every type it knows, then times both, one thread.
use lb_gguf::kernels_k::{dot_row, k_level, ActF32};
use lb_gguf::wave::{self, Acts};
use lb_gguf::GgmlType;
use std::time::Instant;

fn main() {
    let arg = |i: usize, d: usize| std::env::args().nth(i).and_then(|v| v.parse().ok()).unwrap_or(d);
    let (cols, rows) = (arg(1, 2048) / 256 * 256, arg(2, 512) / 16 * 16);
    let blocks = cols / 256;
    let w = wave::get().expect("no sixteen-row loop here (AVX-512), or LB_WAVE names no usable library");
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let xs: Vec<Vec<f32>> = (0..4).map(|_| (0..cols).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect()).collect();
    let flat: Vec<f32> = xs.concat();
    let (a1, a4) = (Acts::new(&xs[0], 1), Acts::new(&flat, 4));
    println!("{rows} rows x {cols}; ns a row, one thread, best of 15");
    for (ty, per, at) in [(GgmlType::IQ2S, 82usize, vec![0usize]), (GgmlType::IQ3XXS, 98, vec![0]), (GgmlType::IQ3S, 110, vec![0]), (GgmlType::IQ4XS, 136, vec![0]), (GgmlType::Q4K, 144, vec![0, 2]), (GgmlType::Q5K, 176, vec![0, 2]), (GgmlType::Q6K, 210, vec![208])] {
        let rb = blocks * per;
        let mut bytes: Vec<u8> = (0..rows * rb).map(|_| rnd() as u8).collect();
        for b in bytes.chunks_exact_mut(per) {
            for &o in &at { b[o..o + 2].copy_from_slice(&half::f16::from_f32((rnd() % 1000) as f32 * 1e-5 + 1e-4).to_le_bytes()); }
        }
        let size = rows / 16 * blocks * wave::tile(ty);
        let mut tiles = vec![0u8; size + 64];
        let o = tiles.as_ptr().align_offset(64);
        w.pack(ty, &bytes, cols, &mut tiles[o..o + size]);
        let acts: Vec<ActF32<'_>> = xs.iter().map(|x| ActF32::new(x)).collect();
        let mut out = vec![0f32; rows * 4];
        let run = |packed: bool, n: usize, out: &mut [f32]| w.rows(ty, packed, if packed { &tiles[o..o + size] } else { &bytes }, cols, if n == 1 { &a1 } else { &a4 }, &mut out[..n * rows]);
        // check: largest difference to an f64 sum, against the size of the sum of magnitudes
        let mut row = vec![0f32; cols];
        let mut worst = [0f64; 3];
        for (way, (packed, n)) in [(false, 1), (true, 1), (false, 4)].into_iter().enumerate() {
            run(packed, n, &mut out);
            for r in 0..rows {
                ty.dequant_row(&bytes[r * rb..(r + 1) * rb], &mut row);
                for t in 0..n {
                    let (e, m) = row.iter().zip(&xs[t]).fold((0f64, 0f64), |(e, m), (w, x)| (e + *w as f64 * *x as f64, m + (*w as f64 * *x as f64).abs()));
                    worst[way] = worst[way].max((out[(r / 16 * n + t) * 16 + r % 16] as f64 - e).abs() / m);
                }
            }
        }
        let mut time = |f: &mut dyn FnMut()| (0..15).map(|_| { let t = Instant::now(); f(); t.elapsed().as_secs_f64() }).fold(f64::MAX, f64::min) / rows as f64 * 1e9;
        let mut sc = vec![0f32; cols];
        let mut o1 = vec![0f32; rows];
        let old = time(&mut || for r in 0..rows { o1[r] = dot_row(k_level(), ty, &bytes[r * rb..(r + 1) * rb], &acts[0], &mut sc) });
        let (ip, pk, ip4) = (time(&mut || run(false, 1, &mut out)), time(&mut || run(true, 1, &mut out)), time(&mut || run(false, 4, &mut out)) / 4.0);
        println!("{:>8}  today {old:6.1}   in place {ip:6.1} (x{:.1})   packed {pk:6.1} (x{:.1}, {:.2} x the bytes)   4 tokens, in place {ip4:6.1} each   worst error / sum of magnitudes {:.1e} {:.1e} {:.1e}", ty.name(), old / ip, old / pk, wave::tile(ty) as f64 / 16.0 / per as f64, worst[0], worst[1], worst[2]);
    }
}
