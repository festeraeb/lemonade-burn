//! Measurement harness for the v2 pipeline simulator (docs/V2_PIPELINE.md): on the card named
//! by LB_WGPU_DEVICE, measures the numbers the discrete-event simulator needs, one card at a
//! time (no multi-GPU window needed, no seat evicted). Prints one JSON object per measurement
//! and a table at the end.
//!
//! Measurements (LFM2.5-24B-A2B shapes: n_embd 2048, expert n_ff 1536, dense in_proj 6144):
//!   h2d_expert_mb_s     host->device copy bandwidth, one expert's 3 matrices (5.3 MB blobs)
//!   h2d_bulk_mb_s       same with a 64 MB blob (what prestaging a layer looks like)
//!   d2h_act_us          read back an activation row block (m x 2048 f32) + re-upload it
//!   expert_ffn_ms       one resident expert, gate/up/silu/down, m = 1 and 4, launch+readback
//!   expert_ffn_batch_ms same, 4 experts launched then ONE readback (per-expert cost)
//!   dense_ms            in_proj 6144x2048, out_proj 2048x2048, k/v 512x2048, q6k head on CPU
//!   cpu_expert_ms       one expert on this host's CPU (lb-gguf reference path), all threads / 1 thread
//!   trip_*_us           one tiny launch and the read-back of 64 bytes; the same while the host makes it wait
//!   queue_write_ms      2 MB into a buffer through the queue, launch and read behind it
//!   bar_write_gb_s      2 MB pieces into card memory by 1, 2 and 4 threads of their own (`CUBECL_WGPU_BAR=1`), values checked
//! `LB_BENCH_ONLY=trip` measures only the last three.
use lb_gguf::types::quantize_q4_0;
use lb_gguf::{matvec_f32, GgmlType, QuantMat};
use lb_q4_gpu::{Gpu, GpuExpert, GpuQ4Mat};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn q4_bytes(rng: &mut Rng, rows: usize, cols: usize) -> Vec<u8> {
    let wf: Vec<f32> = (0..rows * cols).map(|_| rng.unit()).collect();
    wf.chunks_exact(cols).flat_map(|r| quantize_q4_0(r)).collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// What a wait for the card and a write into it cost, by the queue and past it.
fn trips(gpu: &Gpu, reps: usize, rows: &mut Vec<(String, f64, String)>) -> Result<(), String> {
    let small = gpu.upload_f32(&vec![1.0f32; 256]);
    let trip = |launches: usize| -> Result<f64, String> {
        for _ in 0..launches {
            gpu.q4_silu_scale(&small, 256, 1.0);
        }
        let t = Instant::now();
        gpu.read_raw_keep(vec![(small.clone(), 64)])?;
        Ok(t.elapsed().as_secs_f64() * 1e6)
    };
    for n in [1usize, 20] {
        (0..20).try_for_each(|_| trip(n).map(|_| ()))?;
        let v = (0..reps * 10).map(|_| trip(n)).collect::<Result<Vec<f64>, String>>()?;
        let (lo, hi) = (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(0.0, f64::max));
        rows.push((format!("trip_{n}_launches_us"), median(v), format!("least {lo:.0}, most {hi:.0}")));
    }
    // flushes between the launches: what a submission of its own costs
    for flush in [false, true] {
        let mut v = Vec::new();
        for i in 0..reps * 10 + 20 {
            let t = Instant::now();
            for _ in 0..20 {
                gpu.q4_silu_scale(&small, 256, 1.0);
                if flush {
                    gpu.flush_queue();
                }
            }
            gpu.read_raw_keep(vec![(small.clone(), 64)])?;
            if i >= 20 {
                v.push(t.elapsed().as_secs_f64() * 1e6);
            }
        }
        rows.push((format!("chain_of_20_{}_us", if flush { "a_flush_each" } else { "one_flush" }), median(v), "20 small launches and the read".into()));
    }
    const PIECE: usize = 2_000_000;
    let n = 64usize;
    let src: Vec<u8> = (0..n * PIECE).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
    let big = gpu.client.empty(n * PIECE);
    let t = Instant::now();
    for k in 0..n {
        let b = &src[k * PIECE..(k + 1) * PIECE];
        gpu.write_u32_with(&big.clone().offset_start((k * PIECE) as u64), PIECE / 4, |w| {
            // SAFETY: a u32 slice viewed as bytes
            unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr() as *mut u8, PIECE) }.copy_from_slice(b)
        });
    }
    let host = t.elapsed().as_secs_f64() * 1e3 / n as f64;
    gpu.sync()?;
    rows.push(("queue_write_ms".into(), t.elapsed().as_secs_f64() * 1e3 / n as f64, format!("{PIECE} bytes, of which the caller is held {host:.3} ms")));
    let Some(place) = gpu.place(&big) else {
        eprintln!("the CPU does not reach this card's memory (CUBECL_WGPU_BAR=1 not set, a small BAR, or CUDA): no bar_write rows");
        return Ok(());
    };
    for threads in [1usize, 2, 4] {
        let w = lb_q4_gpu::bar::BarWriter::new(threads);
        for round in 0..2 {
            // other bytes each time, so that a write that did not arrive shows
            let at = |k: usize| ((k + threads + round) % n) * PIECE;
            let t = Instant::now();
            // SAFETY: `src` and `place` outlive the writer, and nothing on the card uses `big` until the read below
            let puts: Vec<_> = (0..n).map(|k| unsafe { w.put(&place, k * PIECE, [&src[at(k)..at(k) + PIECE], &[], &[]]) }).collect();
            let held = t.elapsed().as_secs_f64() * 1e6 / n as f64;
            while !puts.iter().all(|p| p.done()) {
                std::hint::spin_loop();
            }
            let s = t.elapsed().as_secs_f64();
            let got = gpu.read_raw_keep(vec![(big.clone(), n * PIECE)])?;
            if let Some(k) = (0..n).find(|&k| got[0][k * PIECE..(k + 1) * PIECE] != src[at(k)..at(k) + PIECE]) {
                return Err(format!("piece {k} written by {threads} threads past the queue is not what the card reads"));
            }
            if round == 1 {
                rows.push((format!("bar_write_{threads}_threads_gb_s"), (n * PIECE) as f64 / 1e9 / s, format!("the caller is held {held:.1} us a piece; read back and equal")));
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), String> {
    let (n_embd, n_ff) = (2048usize, 1536usize);
    let reps: usize = std::env::var("LB_BENCH_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let host = std::fs::read_to_string("/etc/hostname").unwrap_or_default().trim().to_string();
    let device = std::env::var("LB_WGPU_DEVICE").unwrap_or_default();
    let mut rows_out: Vec<(String, f64, String)> = Vec::new();
    if std::env::var("LB_BENCH_ONLY").as_deref() == Ok("trip") {
        let gpu = Gpu::open()?;
        trips(&gpu, reps, &mut rows_out)?;
        println!("{{\"host\":\"{host}\",\"device\":\"{device}\",\"gpu\":\"{}\"}}", gpu.name);
        for (k, v, note) in &rows_out {
            println!("{{\"metric\":\"{k}\",\"value\":{v:.4},\"note\":\"{note}\"}}");
        }
        return Ok(());
    }
    let mut rng = Rng(3);
    let gate_b = q4_bytes(&mut rng, n_ff, n_embd);
    let up_b = q4_bytes(&mut rng, n_ff, n_embd);
    let down_b = q4_bytes(&mut rng, n_embd, n_ff);
    let expert_bytes = gate_b.len() + up_b.len() + down_b.len();
    let gate = QuantMat::new(GgmlType::Q4_0, n_ff, n_embd, &gate_b);
    let up = QuantMat::new(GgmlType::Q4_0, n_ff, n_embd, &up_b);
    let down = QuantMat::new(GgmlType::Q4_0, n_embd, n_ff, &down_b);

    // CPU reference timings first (no GPU needed)
    for (label, threads) in [("cpu_expert_ms_all_threads", 0usize), ("cpu_expert_ms_1_thread", 1)] {
        let pool = if threads == 0 { rayon::ThreadPoolBuilder::new().build() } else { rayon::ThreadPoolBuilder::new().num_threads(1).build() }.unwrap();
        let x: Vec<f32> = (0..n_embd).map(|_| rng.unit()).collect();
        let mut ts = Vec::new();
        for _ in 0..reps.max(5) {
            let t = Instant::now();
            pool.install(|| {
                let (mut g, mut u) = (vec![0f32; n_ff], vec![0f32; n_ff]);
                matvec_f32(gate, &x, 1, &mut g);
                matvec_f32(up, &x, 1, &mut u);
                for (gi, ui) in g.iter_mut().zip(&u) {
                    *gi = *gi / (1.0 + (-*gi).exp()) * ui;
                }
                let mut o = vec![0f32; n_embd];
                matvec_f32(down, &g, 1, &mut o);
                std::hint::black_box(o);
            });
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
        rows_out.push((label.into(), median(ts), format!("threads={}", if threads == 0 { pool.current_num_threads() } else { 1 })));
    }
    {
        // Q6_K head on CPU: 128000 x 2048 (random bytes are valid blocks)
        let rows = 128000usize;
        let rb = GgmlType::Q6K.row_bytes(n_embd).unwrap();
        let mut hb: Vec<u8> = (0..rows * rb).map(|_| (rng.next() >> 56) as u8).collect();
        for blk in hb.chunks_exact_mut(210) {
            blk[208..210].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        }
        let head = QuantMat::new(GgmlType::Q6K, rows, n_embd, &hb);
        let x: Vec<f32> = (0..n_embd).map(|_| rng.unit()).collect();
        let mut out = vec![0f32; rows];
        let mut ts = Vec::new();
        for _ in 0..5 {
            let t = Instant::now();
            matvec_f32(head, &x, 1, &mut out);
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
        rows_out.push(("cpu_q6k_head_ms".into(), median(ts), format!("threads={}", rayon::current_num_threads())));
    }

    let gpu = Gpu::open()?;
    eprintln!("device: {} ({device}) on {host}", gpu.name);
    let time = |f: &mut dyn FnMut() -> Result<(), String>| -> Result<f64, String> {
        let mut ts = Vec::new();
        f()?; // warm-up (shader compile)
        for _ in 0..reps {
            let t = Instant::now();
            f()?;
            ts.push(t.elapsed().as_secs_f64() * 1e3);
        }
        Ok(median(ts))
    };

    // host -> device bandwidth: expert blob and 64 MB blob
    let blob: Vec<u8> = (0..expert_bytes).map(|i| i as u8).collect();
    let ms = time(&mut || {
        let h = gpu.client.create_from_slice(&blob);
        gpu.sync()?;
        drop(h);
        Ok(())
    })?;
    rows_out.push(("h2d_expert_mb_s".into(), expert_bytes as f64 / 1e6 / (ms / 1e3), format!("{expert_bytes} bytes in {ms:.3} ms")));
    let big: Vec<u8> = (0..64 << 20).map(|i| i as u8).collect();
    let ms = time(&mut || {
        let h = gpu.client.create_from_slice(&big);
        gpu.sync()?;
        drop(h);
        Ok(())
    })?;
    rows_out.push(("h2d_bulk_mb_s".into(), big.len() as f64 / 1e6 / (ms / 1e3), format!("{} bytes in {ms:.3} ms", big.len())));

    // activation handoff through the host: read back [m, 2048] f32 then upload it again
    for m in [1usize, 4, 32] {
        let x: Vec<f32> = (0..m * n_embd).map(|_| rng.unit()).collect();
        let xh = gpu.upload_f32(&x);
        let ms = time(&mut || {
            let v = gpu.read_all(vec![(xh.clone(), m * n_embd)])?;
            let h2 = gpu.upload_f32(&v[0]);
            gpu.sync()?;
            drop(h2);
            Ok(())
        })?;
        rows_out.push((format!("d2h_h2d_act_m{m}_us"), ms * 1e3, format!("{} bytes each way", m * n_embd * 4)));
    }

    // resident expert FFN
    let e = GpuExpert::upload(&gpu, gate, up, down)?;
    for m in [1usize, 4] {
        let x: Vec<f32> = (0..m * n_embd).map(|_| rng.unit()).collect();
        let ms = time(&mut || {
            e.ffn(&gpu, &x, m)?;
            Ok(())
        })?;
        rows_out.push((format!("expert_ffn_m{m}_ms"), ms, "upload x + 4 launches + readback".into()));
        let ms = time(&mut || {
            let xh = gpu.upload_f32(&x);
            let hs: Vec<_> = (0..4).map(|_| e.launch(&gpu, &xh, m)).collect();
            gpu.read_all(hs)?;
            Ok(())
        })?;
        rows_out.push((format!("expert_ffn_batch4_m{m}_ms_per_expert"), ms / 4.0, "4 experts, one readback".into()));
    }

    // GPU-bound throughput: 24 distinct experts (no cache reuse between them), one readback.
    // At m = 1 the per-expert time is dominated by streaming the weights, so this is the number
    // to compare against the memory roofline.
    {
        let n_exp = 24usize;
        let mut es = Vec::new();
        for _ in 0..n_exp {
            let (g, u, d) = (q4_bytes(&mut rng, n_ff, n_embd), q4_bytes(&mut rng, n_ff, n_embd), q4_bytes(&mut rng, n_embd, n_ff));
            es.push(GpuExpert::upload(&gpu, QuantMat::new(GgmlType::Q4_0, n_ff, n_embd, &g), QuantMat::new(GgmlType::Q4_0, n_ff, n_embd, &u), QuantMat::new(GgmlType::Q4_0, n_embd, n_ff, &d))?);
        }
        for m in [1usize, 4] {
            let x: Vec<f32> = (0..m * n_embd).map(|_| rng.unit()).collect();
            let ms = time(&mut || {
                let xh = gpu.upload_f32(&x);
                let hs: Vec<_> = es.iter().map(|e| e.launch(&gpu, &xh, m)).collect();
                gpu.read_all(hs)?;
                Ok(())
            })?;
            // host-side cost of just enqueueing the launches (no wait): if this is close to the
            // total, the run is bound by dispatch overhead on the CPU, not by the kernels
            let mut enq = Vec::new();
            for _ in 0..reps {
                let xh = gpu.upload_f32(&x);
                let t = Instant::now();
                let hs: Vec<_> = es.iter().map(|e| e.launch(&gpu, &xh, m)).collect();
                enq.push(t.elapsed().as_secs_f64() * 1e3);
                gpu.read_all(hs)?;
            }
            rows_out.push((format!("expert_ffn_distinct{n_exp}_m{m}_enqueue_ms_per_expert"), median(enq) / n_exp as f64, "host time to enqueue only".into()));
            let per = ms / n_exp as f64;
            let gbs = es[0].bytes_on_device() as f64 / 1e9 / (per / 1e3);
            rows_out.push((format!("expert_ffn_distinct{n_exp}_m{m}_ms_per_expert"), per, format!("{gbs:.1} GB/s weight stream")));
        }
    }

    // dense projections
    for (label, rows, cols) in [("dense_in_proj_6144x2048_ms", 6144usize, n_embd), ("dense_out_proj_2048x2048_ms", 2048, n_embd), ("dense_kv_512x2048_ms", 512, n_embd)] {
        let wb = q4_bytes(&mut rng, rows, cols);
        let w = GpuQ4Mat::upload(&gpu, QuantMat::new(GgmlType::Q4_0, rows, cols, &wb))?;
        let x: Vec<f32> = (0..cols).map(|_| rng.unit()).collect();
        let xh = gpu.upload_f32(&x);
        let ms = time(&mut || {
            let o = w.launch(&gpu, &xh, 1);
            gpu.read_all(vec![(o, rows)])?;
            Ok(())
        })?;
        rows_out.push((label.into(), ms, "launch + readback, m=1".into()));
    }

    println!("{{\"host\":\"{host}\",\"device\":\"{device}\",\"gpu\":\"{}\",\"expert_bytes\":{expert_bytes}}}", gpu.name);
    for (k, v, note) in &rows_out {
        println!("{{\"metric\":\"{k}\",\"value\":{v:.4},\"note\":\"{note}\"}}");
    }
    eprintln!("\n{:<42} {:>12}  note", "metric", "value");
    for (k, v, note) in &rows_out {
        eprintln!("{k:<42} {v:>12.4}  {note}");
    }
    Ok(())
}
