//! `qwen4-gemm-check`: the tiled GEMM (`lb_q4_gpu::iqgemm`) against the matvec kernels it replaces, on one matrix of every (role, format) the
//! model file holds, with random activations: largest relative difference, and the time of each on the card. Dense at several batch sizes; the
//! experts with a random routing of 8 of 256 a token. Needs the model file, not the whole model on the card. Exit status 1 over the bound.
//!
//! `--native`: one token instead. Every dense matrix of the file through this path's matvec (`iq::qmv`) and through the native-layout
//! kernel of its format (`lb_q4_gpu::kquant`: Q8_0, Q5_K, Q6_K; the Qwen 3.6 path runs on those), `--reps` launches in a chain and one
//! wait: microseconds a launch on this card, and the largest difference between the two results.
//!
//! `--shapes`: every F32, BF16, Q8_0, Q4_K, Q5_K and Q6_K matrix of the file through `lb_q4_gpu::spans` in every shape it can take, against `iq::qmv`; the fastest first.
use anyhow::Result;
use clap::Parser;
use lb_gguf::{GgufSet, QuantMat};
use lb_q4_gpu::iq::{qmv, qmv_pairs, qmvn, qmvn_silu, qmvn_spans, tables, IqMat};
use lb_q4_gpu::kquant::{GpuQ5KNative, GpuQ6KNative, GpuQ8Native};
use lb_q4_gpu::iqgemm::{iq_gemm, iq_gemm_classes, Groups};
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
    /// one token: the matrices of `lb_q4_gpu::spans` in every shape
    #[arg(long)]
    shapes: bool,
    /// 1 to 4 tokens: the Q4_K matrices through `lb_q4_gpu::nibbles` in every shape, rows of more than 8192 columns in blocks of a third
    #[arg(long)]
    nibbles: bool,
    /// `--shapes`: this many tokens at once (2 to 4) through `lb_q4_gpu::several`, against `iq::qmvn`
    #[arg(long, default_value_t = 1)]
    several: usize,
    /// the GEMM in half precision (`lb_q4_gpu::iqgemm_half`): needs a wider `--bound`
    #[arg(long)]
    half: bool,
    /// `--shapes`: only matrices with this in their name
    #[arg(long, default_value = "")]
    only: String,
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

/// `--shapes`: see the module docs.
fn shapes_check(a: &Args, set: &GgufSet, gpu: &lb_q4_gpu::Gpu) -> Result<i32> {
    use lb_q4_gpu::spans::{can, launch, Experts, Job, Shape};
    let e = |s: String| anyhow::anyhow!(s);
    let tab = tables(gpu);
    println!("card: planes {} (sizes {} to {})", if gpu.use_plane { "on" } else { "off" }, gpu.plane_size.0, gpu.plane_size.1);
    let mut bad = 0;
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<String> = Vec::new();
    for il in 0..40 {
        for role in ["hc_attn_down_inject", "hc_attn_up", "attn_qkv_gate", "ssm_beta_alpha", "ssm_out", "attn_q", "attn_k", "attn_output", "ffn_gate", "ffn_down", "ffn_gate_inp", "ffn_down_shexp", "ffn_gate_exps", "ffn_down_exps", "indexer.k_proj", "indexer.q_proj", "ple_key", "ple_value"] {
            names.push(format!("blk.{il}.{role}.weight"));
        }
    }
    names.push("output_hc_down_inject.weight".into());
    names.push("output_hc_up.weight".into());
    names.push("output.weight".into());
    for name in names {
        let Ok(q) = lb_qwen4::matrix(set, &name) else { continue };
        if !name.contains(&a.only) || !seen.insert((format!("{:?}", q.ty), q.rows, q.cols)) {
            continue;
        }
        // the experts of a layer are one matrix in the file: eight of them, picked at random
        let exps = name.contains("_exps");
        let (rows, cols) = (if exps { q.rows / 256 } else { q.rows }, q.cols);
        let whole = IqMat::upload(gpu, q.ty, q.rows, cols, q.bytes).map_err(e)?;
        let m = IqMat { rows, ..whole };
        if !lb_q4_gpu::spans::fits(&m) {
            println!("{name} {:?} {rows} x {cols}: not for this kernel", q.ty);
            continue;
        }
        let nk = if exps { 8 } else { 1 };
        let reps = if rows > 100_000 { (a.reps / 10).max(2) } else { a.reps };
        let ids: Vec<u32> = (0..nk as u32).flat_map(|i| [(i * 37 + 11) % 256, i]).collect();
        let ids = gpu.upload_u32(ids);
        // the way down has activations of its own for every expert
        let xs = if name.contains("down_exps") { cols } else { 0 };
        let xl = cols + (nk - 1) * xs;
        let x = gpu.upload_f32(&rnd(xl, 4242));
        let ol = nk * rows;
        let (o1, o2) = (gpu.upload_f32(&vec![0f32; ol]), gpu.upload_f32(&vec![0f32; ol]));
        // microseconds a launch, and milliseconds until the first one is done: the kernel is built then
        let timed = |f: &mut dyn FnMut()| -> Result<(f64, f64)> {
            let t = Instant::now();
            f();
            gpu.sync_recycle().map_err(e)?;
            let built = t.elapsed().as_secs_f64() * 1e3;
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            gpu.sync_recycle().map_err(e)?;
            Ok((t.elapsed().as_secs_f64() * 1e6 / reps as f64, built))
        };
        // the activation of the way up is applied with the product
        let acts: &[(u32, f32)] = if name.contains("hc") && name.contains("up") { &[(0, 1.0), (1, 0.7)] } else { &[(0, 1.0)] };
        for &(act, xscale) in acts {
            let (us_old, built_old) = timed(&mut || {
                if exps {
                    lb_q4_gpu::iq::qmv_multi(gpu, &tab, &m, &x, xl, 0, &o1, ol, 0, nk, rows * m.row_bytes, xs, &ids, 2 * nk)
                } else if act == 0 {
                    qmv(gpu, &tab, &m, &x, cols, 0, &o1, rows, 0)
                } else {
                    lb_q4_gpu::iq::qmv_silu(gpu, &tab, &m, &x, cols, 0, &o1, rows, 0, xscale)
                }
            })?;
            let want = gpu.read_all(vec![(o1.clone(), ol)]).map_err(e)?.remove(0);
            let mut runs = Vec::new();
            for direct in [true, false] {
                for lanes in [4, 8, 16, 32, 64, 128] {
                    for rr in [1, 2, 4] {
                        let s = Shape { lanes, rows: rr, direct };
                        let experts = exps.then_some(Experts { bytes: rows * m.row_bytes, ids: &ids, ids_len: 2 * nk, per: nk, stride: 0 });
                        let j = Job { x: &x, x_len: xl, x_off: 0, x_stride: xs, x_div: 1, out: &o2, out_len: ol, o_off: 0, o_stride: rows, nk, act, xscale, experts };
                        if !can(&m, &j, s) || !(1..=8).contains(&(lb_q4_gpu::spans::spans(&m) / lanes)) {
                            continue;
                        }
                        let (us, built) = timed(&mut || launch(gpu, &m, &j, s))?;
                        let got = gpu.read_all(vec![(o2.clone(), ol)]).map_err(e)?.remove(0);
                        let d = diff(&want, &got);
                        bad += (d > a.bound) as i32;
                        runs.push((us, s, d, built));
                    }
                }
            }
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!("{name} {:?} {nk} x {rows} x {cols}{}: this path {us_old:.1} us, built in {built_old:.0} ms", q.ty, if act == 1 { " silu" } else { "" });
            for (us, s, d, built) in &runs {
                println!("  {us:>7.1} us {:>5.2}x  {:>3} units a row, {} rows a unit, x {}  {d:.1e}  built in {built:.0} ms{}", us_old / us, s.lanes, s.rows, if s.direct { "direct" } else { "shared" }, if *d <= a.bound { "" } else { "  <-- FAIL" });
            }
        }
    }
    Ok(bad)
}

/// `--nibbles`: see the arguments. Against exact products of the first 64 rows.
fn nibbles_check(a: &Args, set: &GgufSet, gpu: &lb_q4_gpu::Gpu) -> Result<i32> {
    use lb_q4_gpu::nibbles::{can, fits, launch, Job, Shape};
    let e = |s: String| anyhow::anyhow!(s);
    let mut bad = 0;
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<String> = (0..60).flat_map(|il| ["attn_q", "attn_output", "ffn_gate", "ffn_down", "attn_qkv_gate"].map(|r| format!("blk.{il}.{r}.weight"))).collect();
    names.push("output.weight".into());
    for name in names {
        let Ok(q) = lb_qwen4::matrix(set, &name) else { continue };
        if !name.contains(&a.only) || q.ty != lb_gguf::GgmlType::Q4K || !seen.insert((q.rows, q.cols)) {
            continue;
        }
        let (rows, parts) = (q.rows, if q.cols > 8192 { 3 } else { 1 });
        let (cols, rb) = (q.cols / parts, q.row_bytes() / parts);
        let mut bytes = Vec::with_capacity(q.bytes.len());
        for p in 0..parts {
            (0..rows).for_each(|r| bytes.extend_from_slice(&q.bytes[r * q.row_bytes() + p * rb..][..rb]));
        }
        let mut m = IqMat::upload(gpu, q.ty, rows * parts, cols, &bytes).map_err(e)?;
        m.rows = rows;
        if !fits(gpu, &m) {
            println!("{name} {rows} x {}: not for this kernel or card", q.cols);
            continue;
        }
        let mut buf = vec![0f32; q.cols];
        for toks in [1usize, 2, 3, 4] {
            let x = rnd(q.cols * toks, 4242);
            let xh = gpu.upload_f32(&x);
            let out = gpu.upload_f32(&vec![0f32; rows * toks]);
            let want: Vec<f32> = (0..64.min(rows)).map(|r| {
                q.dequant_row(r, &mut buf);
                buf.iter().zip(&x).map(|(w, x)| *w as f64 * *x as f64).sum::<f64>() as f32
            }).collect();
            let reps = if rows > 100_000 { (a.reps / 10).max(2) } else { a.reps };
            let mut runs = Vec::new();
            for rr in [4, 8, 16, 32] {
                for groups in [1, 2, 4] {
                    for ahead in [false, true] {
                        let s = Shape { rows: rr, groups, ahead };
                        let j = Job { x: &xh, x_len: x.len(), x_off: 0, x_stride: q.cols, out: &out, out_len: rows * toks, o_off: 0, o_stride: rows, toks, parts, part_bytes: rows * rb };
                        if !can(gpu, &m, &j, s) {
                            continue;
                        }
                        let t = Instant::now();
                        launch(gpu, &m, &j, s);
                        gpu.sync_recycle().map_err(e)?;
                        let built = t.elapsed().as_secs_f64() * 1e3;
                        let t = Instant::now();
                        (0..reps).for_each(|_| launch(gpu, &m, &j, s));
                        gpu.sync_recycle().map_err(e)?;
                        let us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
                        let got = gpu.read_all(vec![(out.clone(), rows * toks)]).map_err(e)?.remove(0);
                        let d = diff(&want, &got[..want.len()]);
                        bad += (d > a.bound) as i32;
                        runs.push((us, s, d, built));
                    }
                }
            }
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            println!("{name} Q4_K {rows} x {} in {parts} parts, {toks} tokens", q.cols);
            for (us, s, d, built) in runs.iter().take(if a.only.is_empty() { 4 } else { 99 }) {
                println!("  {us:>7.1} us {:>4.0} GB/s  {:>2} rows a unit, {} groups{}  {d:.1e}  built in {built:.0} ms{}", bytes.len() as f64 / us / 1e3, s.rows, s.groups, if s.ahead { ", ahead" } else { "" }, if *d <= a.bound { "" } else { "  <-- FAIL" });
            }
        }
    }
    Ok(bad)
}

/// `--shapes --several N`: the dense Q8_0, Q6_K, F32 and BF16 matrices, N tokens at once, in every shape of `lb_q4_gpu::several`.
fn several_check(a: &Args, set: &GgufSet, gpu: &lb_q4_gpu::Gpu) -> Result<i32> {
    use lb_q4_gpu::spans::{spans, Job, Shape};
    let e = |s: String| anyhow::anyhow!(s);
    let (tab, n, mut bad) = (tables(gpu), a.several, 0);
    let mut seen = std::collections::BTreeSet::new();
    let mut names: Vec<String> = ["attn_qkv_gate", "ssm_out", "attn_q", "ssm_beta_alpha", "hc_attn_down_inject", "hc_attn_up", "ffn_gate_shexp", "ffn_down_shexp", "ffn_gate_inp", "indexer.k_proj", "indexer.q_proj", "ple_key", "ple_value"].iter().flat_map(|r| (0..40).map(move |il| format!("blk.{il}.{r}.weight"))).collect();
    names.push("output.weight".into());
    for name in names {
        let Ok(q) = lb_qwen4::matrix(set, &name) else { continue };
        if !name.contains(&a.only) || !seen.insert((format!("{:?}", q.ty), q.rows, q.cols)) {
            continue;
        }
        let m = IqMat::upload(gpu, q.ty, q.rows, q.cols, q.bytes).map_err(e)?;
        let (rows, cols, reps) = (q.rows, q.cols, if q.rows > 100_000 { (a.reps / 10).max(2) } else { a.reps });
        let (act, xscale) = if name.contains("hc") && name.contains("up") { (1, 0.25) } else { (0, 1.0) };
        let x = gpu.upload_f32(&rnd(n * cols, 4242));
        let (o1, o2) = (gpu.upload_f32(&vec![0f32; n * rows]), gpu.upload_f32(&vec![0f32; n * rows]));
        let timed = |f: &mut dyn FnMut()| -> Result<f64> {
            f();
            gpu.sync_recycle().map_err(e)?;
            let t = Instant::now();
            for _ in 0..reps {
                f();
            }
            gpu.sync_recycle().map_err(e)?;
            Ok(t.elapsed().as_secs_f64() * 1e6 / reps as f64)
        };
        let us_old = timed(&mut || if act == 1 { qmvn_silu(gpu, &tab, &m, n, &x, n * cols, 0, cols, &o1, n * rows, 0, rows, xscale) } else { qmvn(gpu, &tab, &m, n, &x, n * cols, 0, cols, &o1, n * rows, 0, rows) })?;
        let want = gpu.read_all(vec![(o1.clone(), n * rows)]).map_err(e)?.remove(0);
        let mut runs = Vec::new();
        for direct in [true, false] {
            for lanes in [4, 8, 16, 32, 64, 128] {
                for rr in [1, 2, 4] {
                    let s = Shape { lanes, rows: rr, direct };
                    let j = Job { x: &x, x_len: n * cols, x_off: 0, x_stride: cols, x_div: 1, out: &o2, out_len: n * rows, o_off: 0, o_stride: rows, nk: n, act, xscale, experts: None };
                    if !lb_q4_gpu::several::can(&m, &j, s) || !(1..=8).contains(&(spans(&m) / lanes)) {
                        continue;
                    }
                    let us = timed(&mut || lb_q4_gpu::several::launch(gpu, &m, &j, s))?;
                    let d = diff(&want, &gpu.read_all(vec![(o2.clone(), n * rows)]).map_err(e)?.remove(0));
                    bad += (d > a.bound) as i32;
                    runs.push((us, s, d));
                }
            }
        }
        runs.sort_by(|a, b| a.0.total_cmp(&b.0));
        println!("{name} {:?} {rows} x {cols}, {n} tokens: iq::qmvn {us_old:.1} us", q.ty);
        for (us, s, d) in runs.iter().take(6).chain(runs.iter().skip(6).filter(|r| r.2 > a.bound)) {
            println!("  {us:>7.1} us {:>5.2}x  {:>3} units a row, {} rows a unit, x {}  {d:.1e}{}", us_old / us, s.lanes, s.rows, if s.direct { "direct" } else { "shared" }, if *d <= a.bound { "" } else { "  <-- FAIL" });
        }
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
    if a.nibbles {
        let bad = nibbles_check(&a, &set, &gpu)?;
        println!("{}", if bad == 0 { "PASS" } else { "FAIL" });
        std::process::exit((bad > 0) as i32);
    }
    if a.shapes {
        // the other side of the comparison is the kernel for every format
        unsafe { std::env::set_var("LB_Q4_SPANS", "0") };
        let bad = if a.several > 1 { several_check(&a, &set, &gpu)? } else { shapes_check(&a, &set, &gpu)? };
        println!("{}", if bad == 0 { "all within the bound".into() } else { format!("{bad} FAILED") });
        std::process::exit((bad > 0) as i32)
    }
    if a.half {
        anyhow::ensure!(gpu.set_half_read(true), "this card has no fast half precision");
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
    println!("(dense: + ms of one launch of the kernels of `spans` for all tokens, and its largest difference)");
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
                let mut spans = None;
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
                        let g = Groups::classed(&gpu, &ids, 256);
                        iq_gemm_classes(&gpu, &tab, &m1, &g, stride, x_div, None, &x, nx * cols, 0, cols, &o2, nout * rows, 0, rows)
                    })?;
                } else {
                    let s = if silu { 0.25 } else { 1.0 };
                    t_old = time(&mut || if silu { qmvn_silu(&gpu, &tab, &m, n, &x, n * cols, 0, cols, &o1, n * rows, 0, rows, s) } else { qmvn(&gpu, &tab, &m, n, &x, n * cols, 0, cols, &o1, n * rows, 0, rows) })?;
                    t_new = time(&mut || iq_gemm(&gpu, &tab, &m, n, &x, n * cols, 0, cols, &o2, n * rows, 0, rows, silu as u32, s))?;
                    // (rows a multiple of 64 apart, as the engine lays them out)
                    let so = rows.next_multiple_of(64);
                    let o3 = gpu.upload_f32(&vec![0f32; n * so]);
                    let mut took = false;
                    let t = time(&mut || took = qmvn_spans(&gpu, &m, n, &x, n * cols, 0, cols, &o3, n * so, 0, so, silu as u32, s))?;
                    if took {
                        let v = gpu.read_all(vec![(o3, n * so)]).map_err(e)?.remove(0);
                        spans = Some((t, v.chunks_exact(so).flat_map(|r| r[..rows].to_vec()).collect::<Vec<f32>>()));
                    }
                }
                let v = gpu.read_all(vec![(o1, nout * rows), (o2, nout * rows)]).map_err(e)?;
                let d = diff(&v[0], &v[1]);
                let ok = d <= a.bound;
                bad += !ok as i32;
                let more = spans.map_or(String::new(), |(t, v3)| { let d = diff(&v[0], &v3); bad += (d > a.bound) as i32; format!("{t:>10.3} {d:>9.1e}{}", if d <= a.bound { "" } else { "  <-- FAIL" }) });
                println!("{:<26} {:>8} {:>12} {:>5} {:>10.3} {:>10.3} {:>6.1}x {:>9.1e}{}{more}", role, format!("{:?}", q.ty), format!("{rows} x {cols}"), n, t_old, t_new, t_old / t_new, d, if ok { "" } else { "  <-- FAIL" });
            }
        }
    }
    println!("{}", if bad == 0 { "all within the bound".into() } else { format!("{bad} FAILED") });
    std::process::exit((bad > 0) as i32)
}
