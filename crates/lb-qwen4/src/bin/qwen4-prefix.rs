//! `qwen4-prefix`: prefix reuse on the device path, measured on a two-turn chat. Turn 1 = system context + user message; its state is
//! checkpointed at the end of the prompt; the assistant answer is generated greedily. Turn 2 = the same context + user message, a (re-rendered)
//! shorter answer, a new user message. Turn 2 is run twice: from position 0, and from the checkpoint. The logits of its last position must agree.
use anyhow::Result;
use clap::Parser;
use lb_gguf::GgufSet;
use lb_qwen4::dev::{DevModel, Want};
use lb_qwen4::{argmax, Model};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// token files (u32 LE) concatenated into the shared context
    #[arg(long, value_delimiter = ',')]
    sys: Vec<PathBuf>,
    #[arg(long)]
    user1: PathBuf,
    #[arg(long)]
    user2: PathBuf,
    #[arg(long, default_value_t = 32)]
    gen: usize,
    #[arg(long, default_value_t = 10000)]
    budget_mb: usize,
}

fn rd(p: &PathBuf) -> Result<Vec<u32>> {
    Ok(std::fs::read(p)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn prompt(dev: &mut DevModel, toks: &[u32], from: usize) -> Result<Vec<f32>> {
    let nb = dev.batch_cap();
    let mut s = from;
    let mut last = Vec::new();
    while s < toks.len() {
        let e = (s + nb).min(toks.len());
        let w = if e == toks.len() { Want::Last } else { Want::None };
        last = dev.forward_batch(&toks[s..e], s, &toks[..e], w)?;
        s = e;
    }
    Ok(last)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    let gpu = lb_q4_gpu::Gpu::open().map_err(|e| anyhow::anyhow!(e))?;
    let mut dev = DevModel::new(&m, gpu, 2048, a.budget_mb)?;
    let mut sys = Vec::new();
    for f in &a.sys {
        sys.extend(rd(f)?);
    }
    let (u1, u2) = (rd(&a.user1)?, rd(&a.user2)?);
    let t1: Vec<u32> = [&sys[..], &u1[..]].concat();
    // warm-up (shader compile) on a throwaway sequence
    let _ = prompt(&mut dev, &t1[..t1.len().min(40)], 0)?;
    // turn 1
    let t = Instant::now();
    let mut logits = prompt(&mut dev, &t1, 0)?;
    let t_p1 = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let cp = dev.checkpoint(t1.len())?;
    let t_cp = t.elapsed().as_secs_f64();
    println!("turn 1: {} prompt tokens in {:.2}s ({:.1} tok/s); checkpoint of {} tokens: {:.2}s, {:.1} MB in host memory", t1.len(), t_p1, t1.len() as f64 / t_p1, cp.len, t_cp, cp.bytes() as f64 / 1e6);
    let mut seq = t1.clone();
    let mut ans = Vec::new();
    let t = Instant::now();
    for _ in 0..a.gen {
        let nx = argmax(&logits) as u32;
        ans.push(nx);
        seq.push(nx);
        logits = dev.forward(nx, seq.len() - 1, &seq)?;
    }
    println!("turn 1 answer: {} tokens in {:.2}s ({:.1} tok/s)", a.gen, t.elapsed().as_secs_f64(), a.gen as f64 / t.elapsed().as_secs_f64());
    // turn 2: context + user 1 + the first half of the answer (history re-rendered) + user 2
    let t2: Vec<u32> = [&t1[..], &ans[..a.gen / 2], &u2[..]].concat();
    let t = Instant::now();
    let l_full = prompt(&mut dev, &t2, 0)?;
    let t_full = t.elapsed().as_secs_f64();
    let t = Instant::now();
    dev.restore(&cp);
    let t_rs = t.elapsed().as_secs_f64();
    let l_res = prompt(&mut dev, &t2, cp.len)?;
    let t_res = t.elapsed().as_secs_f64();
    let maxd = l_full.iter().zip(&l_res).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("turn 2 ({} tokens, {} shared with the checkpoint):", t2.len(), cp.len);
    println!("  from position 0: {:.2}s ({:.1} tok/s)", t_full, t2.len() as f64 / t_full);
    println!("  from the checkpoint: restore {:.2}s + {} new tokens, {:.2}s in total ({:.1}x faster)", t_rs, t2.len() - cp.len, t_res, t_full / t_res);
    println!("  last-position logits: top-1 {} vs {}, max |dlogit| {:.5}", argmax(&l_full), argmax(&l_res), maxd);
    Ok(())
}
