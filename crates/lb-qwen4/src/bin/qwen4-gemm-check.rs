//! `qwen4-gemm-check`: the tiled GEMM (`lb_q4_gpu::iqgemm`) against the matvec kernels it replaces, on one matrix of every (role, format) the
//! model file holds, with random activations: largest relative difference, and the time of each on the card. Dense at several batch sizes; the
//! experts with a random routing of 8 of 256 a token. Needs the model file, not the whole model on the card. Exit status 1 over the bound.
//!
//! `--native`: one token instead. Every dense matrix of the file through this path's matvec (`iq::qmv`) and through the native-layout
//! kernel of its format (`lb_q4_gpu::kquant`: Q8_0, Q5_K, Q6_K; the Qwen 3.6 path runs on those), `--reps` launches in a chain and one
//! wait: microseconds a launch on this card, and the largest difference between the two results.
use anyhow::Result;
use clap::Parser;
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{qmv, qmv_pairs, qmvn, qmvn_silu, tables, IqMat};
use lb_q4_gpu::kquant::{GpuQ5KNative, GpuQ6KNative, GpuQ8Native};
use lb_q4_gpu::iqgemm::{iq_gemm, iq_gemm_grouped, Groups};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: std::path::PathBuf,
    #[arg(long, value_delimiter = ',', default_value = "2,8,16,64,256")]
    batch: Vec<usize>,
    /// largest allowed |difference| / rms of the output
    #[arg(long, default_value_t = 2e-3)]
    bound: f32,
    /// one token: this path's matvec against the native-layout kernel of the format, where the format has one
    #[arg(long)]
    native: bool,
    /// launches in a chain for `--native` (the 248,320-row head takes a tenth of them)
    #[arg(long, default_value_t = 64)]
    reps: usize,
}

/// The native-layout matrix of a format that has one.
enum Native {
    Q8(GpuQ8Native),
    Q5(GpuQ5KNative),
    Q6(GpuQ6KNative),
}

impl Native {
    fn upload(gpu: &lb_q4_gpu::Gpu, q: QuantMat<'_>) -> Option<Result<Self, String>> {
        Some(match q.ty {
            lb_gguf::GgmlType::Q8_0 => GpuQ8Native::upload(gpu, q).map(Native::Q8),
            lb_gguf::GgmlType::Q5K => GpuQ5KNative::upload(gpu, q).map(Native::Q5),
            lb_gguf::GgmlType::Q6K => GpuQ6KNative::upload(gpu, q).map(Native::Q6),
            _ => return None,
        })
    }
    fn launch_permuted(&self, gpu: &lb_q4_gpu::Gpu, xp: &lb_q4_gpu::Handle) -> lb_q4_gpu::Handle {
        match self {
            Native::Q8(m) => m.launch_permuted(gpu, xp, 1),
            Native::Q5(m) => m.launch_permuted(gpu, xp, 1),
            Native::Q6(m) => m.launch_permuted(gpu, xp, 1),
        }
    }
}

/// `--native`: see the module docs. The activation is permuted once, outside the timed chain, as a layer would do for the matrices
/// that read the same activation.
fn native_check(a: &Args, set: &GgufSet, gpu: &lb_q4_gpu::Gpu) -> Result<i32> {
    let e = |s: String| anyhow::anyhow!(s);
    let tab = tables(gpu);
    println!("card: planes {} (sizes {} to {}), cube {}, {} outputs a cube", if gpu.use_plane { "on" } else { "off" }, gpu.plane_size.0, gpu.plane_size.1, gpu.cube_dim, gpu.per_cube());
    println!("{:<24} {:>7} {:>14} {:>11} {:>10} {:>7} {:>9}", "matrix", "format", "rows x cols", "this path", "native", "ratio", "max diff");
    let mut bad = 0;
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<(String, String)> = Vec::new();
    for il in 0..40 {
        for role in ["hc_attn_down_inject", "hc_attn_up", "attn_qkv_gate", "ssm_beta_alpha", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_inp", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"] {
            names.push((role.to_string(), format!("blk.{il}.{role}.weight")));
        }
    }
    names.push(("output_hc_down_inject".into(), "output_hc_down_inject.weight".into()));
    names.push(("output_hc_up".into(), "output_hc_up.weight".into()));
    names.push(("output (the head)".into(), "output.weight".into()));
    for (role, name) in names {
        let Ok(q) = lb_qwen4::matrix(set, &name) else { continue };
        if q.cols % 32 != 0 || !seen.insert((role.clone(), format!("{:?}", q.ty), q.rows, q.cols)) {
            continue;
        }
        let q = QuantMat { ty: q.ty, rows: q.rows, cols: q.cols, bytes: q.bytes };
        let (rows, cols) = (q.rows, q.cols);
        let reps = if rows > 100_000 { (a.reps / 10).max(2) } else { a.reps };
        let m = IqMat::upload(gpu, q.ty, rows, cols, q.bytes).map_err(e)?;
        let x = gpu.upload_f32(&rnd(cols, 4242));
        let o1 = gpu.upload_f32(&vec![0f32; rows]);
        // this path: the same launch `reps` times into the same buffer, one wait
        qmv(gpu, &tab, &m, &x, cols, 0, &o1, rows, 0);
        gpu.sync_recycle().map_err(e)?;
        let t = Instant::now();
        for _ in 0..reps {
            qmv(gpu, &tab, &m, &x, cols, 0, &o1, rows, 0);
        }
        gpu.sync_recycle().map_err(e)?;
        let us_old = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let shape = format!("{rows} x {cols}");
        let fmt = format!("{:?}", q.ty);
        let nat = match Native::upload(gpu, QuantMat { ty: q.ty, rows, cols, bytes: q.bytes }) {
            Some(Ok(n)) => n,
            Some(Err(why)) => {
                println!("{role:<24} {fmt:>7} {shape:>14} {us_old:>9.1} us {:>10} {:>7} {:>9}  (native refuses: {why})", "-", "-", "-");
                continue;
            }
            None => {
                println!("{role:<24} {fmt:>7} {shape:>14} {us_old:>9.1} us {:>10} {:>7} {:>9}  (no native kernel for this format)", "-", "-", "-");
                continue;
            }
        };
        // the native launch writes a scratch buffer of the pool. A token of the engine finds its scratch in the pool (it goes back at
        // the token's end), so here it goes back after every launch: the next one takes the same buffer and allocates nothing. The
        // launches run one after the other on the card, so the last one's result is what the buffer holds at the end.
        // the permuted activation in a buffer of its own (the permute kernel writes scratch, which must not go back to the pool
        // while the launches still read it)
        let xp_s = GpuQ5KNative::permute_x(gpu, &x, cols);
        let xp = gpu.upload_f32(&gpu.read_all(vec![(xp_s, cols)]).map_err(e)?.remove(0));
        let first = nat.launch_permuted(gpu, &xp);
        gpu.sync().map_err(e)?;
        gpu.recycle();
        let t = Instant::now();
        let mut last = first;
        for _ in 0..reps {
            last = nat.launch_permuted(gpu, &xp);
            gpu.recycle();
        }
        gpu.sync().map_err(e)?;
        let us_new = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let v = gpu.read_all(vec![(o1, rows), (last, rows)]).map_err(e)?;
        let d = diff(&v[0], &v[1]);
        let ok = d <= a.bound;
        bad += !ok as i32;
        println!("{role:<24} {fmt:>7} {shape:>14} {us_old:>9.1} us {us_new:>7.1} us {:>6.2}x {d:>9.1e}{}", us_old / us_new, if ok { "" } else { "  <-- FAIL" });
    }
    Ok(bad)
}

fn rnd(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 40) as f32 / 8388608.0 - 1.0
        })
        .collect()
}

fn diff(a: &[f32], b: &[f32]) -> f32 {
    let rms = (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt().max(1e-30) as f32;
    a.iter().zip(b).map(|(x, y)| if x.is_finite() && y.is_finite() { (x - y).abs() } else { f32::INFINITY }).fold(0.0, f32::max) / rms
}

fn main() -> Result<()> {
    let a = Args::parse();
    let e = |s: String| anyhow::anyhow!(s);
    let set = GgufSet::open(&a.model)?;
    let gpu = lb_qwen4::dev::open_gpu()?;
    if a.native {
        let bad = native_check(&a, &set, &gpu)?;
        println!("{}", if bad == 0 { "all within the bound".into() } else { format!("{bad} FAILED") });
        std::process::exit((bad > 0) as i32)
    }
    let tab = tables(&gpu);
    let mut bad = 0;
    let mut seen = std::collections::BTreeSet::new();
    let mut time = |f: &mut dyn FnMut()| -> Result<f64> {
        f();
        gpu.sync_recycle().map_err(e)?;
        let reps = 8;
        let t = Instant::now();
        for _ in 0..reps {
            f();
        }
        gpu.sync_recycle().map_err(e)?;
        Ok(t.elapsed().as_secs_f64() * 1e3 / reps as f64)
    };
    println!("{:<26} {:>8} {:>12} {:>5} {:>10} {:>10} {:>7} {:>9}", "matrix", "format", "rows x cols", "n", "old ms", "new ms", "ratio", "max diff");
    for il in 0..40 {
        for role in ["attn_qkv_gate", "ssm_out", "ssm_beta_alpha", "attn_q", "attn_output", "hc_attn_down_inject", "hc_attn_up", "ffn_gate_inp", "ffn_gate_shexp", "ffn_down_shexp", "indexer.q_proj", "ffn_gate_exps", "ffn_down_exps"] {
            let Ok(q) = lb_qwen4::matrix(&set, &format!("blk.{il}.{role}.weight")) else { continue };
            if !seen.insert((role, format!("{:?}", q.ty))) {
                continue;
            }
            let exps = role.ends_with("_exps");
            let q = QuantMat { ty: q.ty, rows: q.rows, cols: q.cols, bytes: q.bytes };
            let m = IqMat::upload(&gpu, q.ty, q.rows, q.cols, q.bytes).map_err(e)?;
            let (rows, cols) = (if exps { q.rows / 256 } else { q.rows }, q.cols);
            for &n in &a.batch {
                let (kk, per) = (8usize, n * 8);
                let nout = if exps { per } else { n };
                // gate: x is the token's; down: x is the slot's
                let (x_div, nx) = if role == "ffn_gate_exps" { (kk, n) } else if exps { (1, per) } else { (1, n) };
                let x = gpu.upload_f32(&rnd(nx * cols, 77 + n as u64));
                let (o1, o2) = (gpu.upload_f32(&vec![0f32; nout * rows]), gpu.upload_f32(&vec![0f32; nout * rows]));
                let silu = role == "hc_attn_up";
                let (t_old, t_new);
                if exps {
                    let m1 = IqMat { rows, ..m.clone() };
                    let stride = rows * m.row_bytes;
                    // distinct picks within a token, as a router gives
                    let mut ids = Vec::with_capacity(per);
                    for t in 0..n {
                        let r = rnd(kk, 1000 + t as u64);
                        for (k, v) in r.iter().enumerate() {
                            ids.push(((v * 0.5 + 0.5) * 31.9) as u32 * 8 + k as u32);
                        }
                    }
                    let pairs = gpu.upload_u32(ids.iter().flat_map(|&i| [i, 0]).collect());
                    t_old = time(&mut || qmv_pairs(&gpu, &tab, &m1, &x, nx * cols, 0, &o1, nout * rows, 0, per, stride, cols, x_div, &pairs, 2 * per, kk, 2 * kk))?;
                    t_new = time(&mut || {
                        let g = Groups::new(&gpu, &ids, 256);
                        iq_gemm_grouped(&gpu, &tab, &m1, &g, g.all(), stride, x_div, &x, nx * cols, 0, cols, &o2, nout * rows, 0, rows)
                    })?;
                } else {
                    let s = if silu { 0.25 } else { 1.0 };
                    t_old = time(&mut || if silu { qmvn_silu(&gpu, &tab, &m, n, &x, n * cols, 0, cols, &o1, n * rows, 0, rows, s) } else { qmvn(&gpu, &tab, &m, n, &x, n * cols, 0, cols, &o1, n * rows, 0, rows) })?;
                    t_new = time(&mut || iq_gemm(&gpu, &tab, &m, n, &x, n * cols, 0, cols, &o2, n * rows, 0, rows, silu as u32, s))?;
                }
                let v = gpu.read_all(vec![(o1, nout * rows), (o2, nout * rows)]).map_err(e)?;
                let d = diff(&v[0], &v[1]);
                let ok = d <= a.bound;
                bad += !ok as i32;
                println!("{:<26} {:>8} {:>12} {:>5} {:>10.3} {:>10.3} {:>6.1}x {:>9.1e}{}", role, format!("{:?}", q.ty), format!("{rows} x {cols}"), n, t_old, t_new, t_old / t_new, d, if ok { "" } else { "  <-- FAIL" });
            }
        }
    }
    println!("{}", if bad == 0 { "all within the bound".into() } else { format!("{bad} FAILED") });
    std::process::exit((bad > 0) as i32)
}
