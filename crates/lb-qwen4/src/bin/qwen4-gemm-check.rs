//! `qwen4-gemm-check`: the tiled GEMM (`lb_q4_gpu::iqgemm`) against the matvec kernels it replaces, on one matrix of every (role, format) the
//! model file holds, with random activations: largest relative difference, and the time of each on the card. Dense at several batch sizes; the
//! experts with a random routing of 8 of 256 a token. Needs the model file, not the whole model on the card. Exit status 1 over the bound.
use anyhow::Result;
use clap::Parser;
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{qmv_pairs, qmvn, qmvn_silu, tables, IqMat};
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
