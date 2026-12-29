//! The Q8_0 products of a `nemochonk` layer, one token: the time of a launch with the generic kernel (`iq`), the split one (`q8mv`) and
//! the whole-word one (`spans`) in the shape its rule picks and in every other shape it can take. A right answer is asked of all of them.
//! Not a check of speed: it prints. `LB_NC_SHAPES=all` prints every shape, else the picked one and the best.
//! `LB_WGPU_DEVICE=discrete:1 cargo test --release --features vulkan -p lb-q4-gpu --test nc_shapes -- --nocapture --ignored`
use lb_gguf::{GgmlType, QuantMat};
use lb_q4_gpu::spans::{self, Job, Shape};
use lb_q4_gpu::{iq, q8mv::Q8Mat, Gpu};
use std::time::Instant;

fn rnd(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

#[test]
#[ignore]
fn nc_shapes() {
    let gpu = Gpu::open().expect("device");
    let tab = iq::tables(&gpu);
    let zero = gpu.upload_u32(vec![0u32; 2]);
    let all = std::env::var("LB_NC_SHAPES").is_ok_and(|v| v == "all");
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    // (what it is, rows, cols, how often a token has it)
    for (what, rows, cols, times) in [
        ("mixer's six products (delta-net)", 18528usize, 3072usize, 32usize),
        ("mixer's three products (attention)", 4608, 3072, 8),
        ("mixer's output (delta-net)", 3072, 1536, 32),
        ("mixer's output (attention)", 3072, 4096, 8),
        ("router and narrowing", 1280, 3072, 28),
        ("shared expert up", 4096, 3072, 28),
        ("shared expert down", 3072, 4096, 28),
        ("widening", 3072, 768, 28),
        ("plain feed-forward up", 12288, 3072, 4),
        ("plain feed-forward down", 3072, 12288, 4),
        ("head", 262144, 3072, 1),
    ] {
        let rb = cols / 32 * 34;
        let mut bytes = vec![0u8; rows * rb];
        for b in bytes.chunks_mut(34) {
            for c in b.chunks_mut(8) {
                let v = rnd(&mut s).to_le_bytes();
                c.copy_from_slice(&v[..c.len()]);
            }
            let d = half::f16::from_f32(0.001 + (rnd(&mut s) >> 48) as f32 * 1e-7);
            b[..2].copy_from_slice(&d.to_le_bytes());
        }
        let w = QuantMat::new(GgmlType::Q8_0, rows, cols, &bytes);
        let m = iq::IqMat::upload(&gpu, w.ty, rows, cols, w.bytes).unwrap();
        let x: Vec<f32> = (0..cols).map(|_| ((rnd(&mut s) >> 40) as f32 / (1u64 << 24) as f32) * 6.0 - 3.0).collect();
        let xh = gpu.upload_f32(&x);
        let out = gpu.upload_f32(&vec![0f32; rows]);
        let j = Job { x: &xh, x_len: cols, x_off: 0, x_stride: 0, x_div: 1, out: &out, out_len: rows, o_off: 0, o_stride: rows, nk: 1, act: 0, xscale: 1.0, experts: None };
        let check = |name: &str| {
            let got = gpu.read_all(vec![(out.clone(), rows)]).unwrap().remove(0);
            let mut buf = vec![0f32; cols];
            for r in (0..rows).step_by((rows / 32).max(1)) {
                w.dequant_row(r, &mut buf);
                let (mut want, mut mag) = (0f64, 0f64);
                for (a, b) in buf.iter().zip(&x) {
                    want += *a as f64 * *b as f64;
                    mag += (*a as f64 * *b as f64).abs();
                }
                assert!((got[r] as f64 - want).abs() / mag < 1e-5, "{what}, {name}: row {r}");
            }
        };
        // microseconds a launch, the best of three rounds
        let time = |f: &dyn Fn()| -> f64 {
            f();
            gpu.sync().unwrap();
            let n = if rows > 100_000 { 20 } else { 100 };
            (0..3)
                .map(|_| {
                    let t = Instant::now();
                    for _ in 0..n {
                        f();
                    }
                    gpu.sync().unwrap();
                    t.elapsed().as_secs_f64() / n as f64 * 1e6
                })
                .fold(f64::INFINITY, f64::min)
        };
        let t_iq = time(&|| iq::qmv(&gpu, &tab, &m, &xh, cols, 0, &out, rows, 0));
        check("iq");
        let q8 = Q8Mat::upload(&gpu, &w, 1).unwrap();
        let mut t_q8 = (f64::INFINITY, 0);
        for lanes in [4usize, 8, 16] {
            let t = time(&|| q8.go(&gpu, &xh, cols, (0, 0, 1), &out, rows, (0, 0), 1, &zero, 2, lanes));
            check("q8mv");
            if t < t_q8.0 {
                t_q8 = (t, lanes);
            }
        }
        drop(q8);
        let picked = spans::pick(&gpu, &m, &j);
        let (mut best, mut t_pick) = ((f64::INFINITY, None), None);
        for lanes in [4usize, 8, 16, 32, 64, 128] {
            for r in [1usize, 2, 4] {
                for direct in [false, true] {
                    let shape = Shape { lanes, rows: r, direct };
                    if !spans::can(&m, &j, shape) {
                        continue;
                    }
                    let t = time(&|| spans::launch(&gpu, &m, &j, shape));
                    check("spans");
                    if all {
                        println!("    {what}: {lanes} units a row, {r} rows a unit, direct {direct}: {t:.0} us");
                    }
                    if t < best.0 {
                        best = (t, Some(shape));
                    }
                    if Some(shape) == picked {
                        t_pick = Some(t);
                    }
                }
            }
        }
        let gb = (rows * rb) as f64 / 1e3;
        println!(
            "NC {what}: {rows} x {cols}, {times} a token | iq {t_iq:.0} us ({:.0} GB/s) | q8mv {:.0} us ({} lanes) | spans picked {:?}: {} us | best {:.0} us {:?} ({:.0} GB/s)",
            gb / t_iq,
            t_q8.0,
            t_q8.1,
            picked.map(|s| (s.lanes, s.rows, s.direct)),
            t_pick.map_or("-".into(), |t| format!("{t:.0}")),
            best.0,
            best.1.map(|s| (s.lanes, s.rows, s.direct)),
            gb / best.0
        );
        gpu.free_memory();
    }
}
