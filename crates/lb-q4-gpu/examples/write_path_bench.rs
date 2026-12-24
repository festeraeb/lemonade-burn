//! The host-to-card write path as a decode step uses it: write N bytes into an existing buffer, copy it on the card
//! with a kernel, read a little back. Every round uses new values and the whole buffer is compared, so a write that
//! arrives late, early or not at all shows as `wrong`. Same binary with and without `CUBECL_WGPU_BAR=1`.
//! `LB_WGPU_DEVICE=discrete:N`; `WP_REPS` rounds a size (default 300).
use lb_q4_gpu::Gpu;
use std::time::Instant;

fn med(v: &mut [f64]) -> (f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[v.len() * 9 / 10])
}

fn main() {
    let gpu = Gpu::open().expect("device");
    let reps: usize = std::env::var("WP_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    println!("{} BAR={}", gpu.name, std::env::var("CUBECL_WGPU_BAR").unwrap_or_default());
    for &n in &[64usize, 1024, 16 << 10, 256 << 10, 512 << 10, 2 << 20] {
        let src = gpu.upload_f32(&vec![0f32; n]);
        let dst = gpu.upload_f32(&vec![0f32; n]);
        gpu.sync().unwrap();
        let reps = if n > 100_000 { reps / 3 } else { reps };
        let (mut call, mut step, mut wrong) = (Vec::new(), Vec::new(), 0usize);
        for r in 0..reps + 10 {
            let x: Vec<f32> = (0..n).map(|i| ((i * 7 + r * 131) % 65_521) as f32).collect();
            let t = Instant::now();
            gpu.write_f32(&src, &x);
            gpu.flush_queue();
            let c = t.elapsed().as_secs_f64() * 1e6;
            gpu.q4_copy(&src, &dst, n, n, 0);
            gpu.sync().unwrap();
            let s = t.elapsed().as_secs_f64() * 1e6;
            if r >= 10 {
                call.push(c);
                step.push(s);
            }
            // a second write while the copy of the first may still run: the queue path must be taken, in order
            let y: Vec<f32> = x.iter().map(|v| v + 0.5).collect();
            gpu.q4_copy(&src, &dst, n, n, 0);
            gpu.write_f32(&src, &y);
            let got = gpu.read_all(vec![(dst.clone(), n), (src.clone(), n)]).expect("read");
            wrong += got[0].iter().zip(&x).filter(|(a, b)| a != b).count();
            wrong += got[1].iter().zip(&y).filter(|(a, b)| a != b).count();
        }
        let ((c, c9), (s, s9)) = (med(&mut call), med(&mut step));
        println!("{:>9} B: write call {c:8.1} us (p90 {c9:8.1}), write+copy+sync {s:8.1} us (p90 {s9:8.1}), {:7.0} MB/s, wrong {wrong}", n * 4, (n * 4) as f64 / s);
    }
}
