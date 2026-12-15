//! `kimi-gpu-check`: device forward of kimi-linear against the CPU path's logits (teacher forced), then greedy decode speed.
//! `kimi-gpu-check --model GGUF --tokens a.u32,b.u32 --refs a.cpu.f32,b.cpu.f32 [--gen 32] [--expert-mb N] [--ring-mb N] [--res N] [--cap 2048]`
//! The device uses `LB_CUDA_DEVICE=N` (CUDA build) or `LB_WGPU_DEVICE=...` (Vulkan build).
use anyhow::{Context, Result};
use clap::Parser;
use lb_gguf::GgufSet;
use lb_kimi_linear::dev::{open_device, DevModel, ShardCfg};
use lb_kimi_linear::{argmax, Model};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long, value_delimiter = ',')]
    tokens: Vec<PathBuf>,
    #[arg(long, value_delimiter = ',')]
    refs: Vec<PathBuf>,
    /// write the device logits of sequence i to this prefix + i
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    gen: usize,
    /// one device per entry: `cuda:N`, `wgpu:SPEC`, or empty for the env default (one entry = the whole model on one device)
    #[arg(long, value_delimiter = ',', default_value = "")]
    devices: Vec<String>,
    /// first layer of every device after the first (e.g. `13` for two devices); default: split by layer count
    #[arg(long, value_delimiter = ',')]
    split: Vec<usize>,
    /// per device (one value = every device)
    #[arg(long, value_delimiter = ',', default_value = "11000")]
    expert_mb: Vec<usize>,
    #[arg(long, value_delimiter = ',', default_value = "1500")]
    ring_mb: Vec<usize>,
    #[arg(long, value_delimiter = ',')]
    res: Vec<usize>,
    /// run only the first N layers (timing of resident layers; the logits are meaningless then)
    #[arg(long)]
    only_layers: Option<usize>,
    #[arg(long, default_value_t = 2048)]
    cap: usize,
}

fn read_u32(p: &PathBuf) -> Result<Vec<u32>> {
    let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
    Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    let t0 = Instant::now();
    let nl = m.cfg.n_layer;
    let nd = a.devices.len();
    let mut bounds = vec![0usize];
    for i in 1..nd {
        bounds.push(a.split.get(i - 1).copied().unwrap_or(nl * i / nd));
    }
    bounds.push(nl);
    let pick = |v: &Vec<usize>, i: usize| *v.get(i).or(v.first()).unwrap();
    let cfg: Vec<ShardCfg> = (0..nd).map(|i| ShardCfg { layers: bounds[i]..bounds[i + 1], expert_mb: pick(&a.expert_mb, i), ring_mb: pick(&a.ring_mb, i), res_override: a.res.get(i).copied() }).collect();
    let gpus = a.devices.iter().map(|d| open_device(d)).collect::<Result<Vec<_>>>()?;
    let mut dm = DevModel::new_sharded(&m, gpus, a.cap, &cfg)?;
    dm.stop_after = a.only_layers;
    eprintln!("device model ready in {:.1}s", t0.elapsed().as_secs_f64());
    let vocab = m.cfg.vocab;
    let (mut tot_pos, mut tot_agree, mut maxd, mut sumd, mut cnt) = (0usize, 0usize, 0f32, 0f64, 0usize);
    let (mut pre_t, mut pre_n) = (0f64, 0usize);
    for (si, tp) in a.tokens.iter().enumerate() {
        let seq = read_u32(tp)?;
        let refl = match a.refs.get(si) {
            Some(r) => Some(std::fs::read(r)?),
            None => None,
        };
        let mut outf = match &a.out {
            Some(p) => Some(std::fs::File::create(format!("{}{}", p.display(), si))?),
            None => None,
        };
        dm.reset_stats();
        let ts = Instant::now();
        let mut agree = 0usize;
        let mut worst = Vec::new();
        let mut last: Vec<f32> = Vec::new();
        for (i, &t) in seq.iter().enumerate() {
            let l = dm.forward(t, i, true)?;
            if i + 1 == seq.len() {
                last = l.clone();
            }
            if let Some(f) = outf.as_mut() {
                for x in &l {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
            if let Some(rb) = &refl {
                let r: Vec<f32> = rb[i * vocab * 4..(i + 1) * vocab * 4].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                if argmax(&l) == argmax(&r) {
                    agree += 1;
                } else {
                    worst.push(i);
                }
                for (x, y) in l.iter().zip(&r) {
                    let d = (x - y).abs();
                    maxd = maxd.max(d);
                    sumd += d as f64;
                    cnt += 1;
                }
            }
        }
        let el = ts.elapsed().as_secs_f64();
        pre_t += el;
        pre_n += seq.len();
        tot_pos += seq.len();
        tot_agree += agree;
        let (h, mi, by, fs) = dm.expert_stats();
        println!("seq {si}: {} positions in {el:.1}s ({:.2} tok/s teacher-forced, one token at a time), top-1 vs CPU {agree}/{} misses at {worst:?}; ring hits {h} misses {mi} ({:.1} MB in, fill {fs:.1}s, readback {:.1}s, wait {:.1}s)", seq.len(), seq.len() as f64 / el, seq.len(), by as f64 / 1e6, dm.readback_s.get(), dm.wait_s.get());
        if a.gen > 0 {
            let mut s = seq.clone();
            let mut l = last.clone();
            dm.reset_stats();
            let tg = Instant::now();
            for _ in 0..a.gen {
                let nx = argmax(&l) as u32;
                s.push(nx);
                l = dm.forward(nx, s.len() - 1, true)?;
            }
            let el = tg.elapsed().as_secs_f64();
            let (h, mi, by, fs) = dm.expert_stats();
            println!("seq {si}: greedy decode {} tokens in {el:.1}s = {:.2} tok/s; ring hits {h} misses {mi} ({:.1} MB in, fill {fs:.1}s, readback {:.1}s, wait {:.1}s); ids {:?}", a.gen, a.gen as f64 / el, by as f64 / 1e6, dm.readback_s.get(), dm.wait_s.get(), &s[seq.len()..]);
            if let Some(p) = &a.out {
                let mut f = std::fs::File::create(format!("{}{}.seq", p.display(), si))?;
                for x in &s {
                    f.write_all(&x.to_le_bytes())?;
                }
            }
        }
    }
    if cnt > 0 {
        println!("total: {tot_pos} positions, top-1 vs CPU {tot_agree}/{tot_pos} ({:.2}%), max |dlogit| {maxd:.4}, mean |dlogit| {:.5}; teacher-forced {:.2} tok/s overall", 100.0 * tot_agree as f64 / tot_pos as f64, sumd / cnt as f64, pre_n as f64 / pre_t);
    }
    Ok(())
}
