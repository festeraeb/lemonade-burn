//! Atlas's latent DiT block stack on one device, split across several, or with block reloading
//! ("swap"), checked against the PyTorch reference written by `atlas_ref.py`.
use anyhow::{anyhow, Result};
use burn::tensor::{Device, Tensor, TensorData};
use clap::Parser;
use lb_diffusion::atlas::{AtlasBlock, HostAtlasBlock, Mapped};
use lb_diffusion::{device, to_vec};
use std::sync::{mpsc, Arc};
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Block weights (atlas_si_blocks.safetensors)
    #[arg(long)]
    weights: String,
    /// Reference (atlas_ref.safetensors: h_in, c, h_b0, h_last)
    #[arg(long)]
    reference: String,
    #[arg(long, default_value = "vulkan:0")]
    devices: String,
    /// whole | split | swap
    #[arg(long, default_value = "split")]
    mode: String,
    /// Blocks per group for split and swap
    #[arg(long, default_value_t = 4)]
    group: usize,
    /// Passes through the stack (1 = compare with the reference)
    #[arg(long, default_value_t = 1)]
    steps: usize,
    #[arg(long)]
    layers: usize,
    #[arg(long)]
    heads: usize,
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let devs: Vec<Device> = a.devices.split(',').map(device).collect::<Result<_>>()?;
    let t0 = Instant::now();
    let m = Mapped::open(&a.weights)?;
    let host: Vec<HostAtlasBlock> = (0..a.layers).map(|i| HostAtlasBlock::load(&m, i, a.heads)).collect::<Result<_>>()?;
    drop(m);
    let total: usize = host.iter().map(|h| h.bytes()).sum();
    println!("standing copy in host memory: {:.1}s; {} blocks, {:.2} GB; devices {}", t0.elapsed().as_secs_f32(), host.len(), total as f64 / 1e9, a.devices);
    let host = Arc::new(host);
    let rf = Mapped::open(&a.reference)?;
    let (hs, hin) = rf.tensor("h_in")?;
    let (cs, cv) = rf.tensor("c")?;
    let h0 = Tensor::<3>::from_data(TensorData::new(hin, [hs[0], hs[1], hs[2]]), &devs[0]);
    let c = Tensor::<2>::from_data(TensorData::new(cv, [cs[0], cs[1]]), &devs[0]);
    println!("tokens {} x dim {}", hs[1], hs[2]);

    let g = a.group.max(1);
    let groups: Vec<Vec<usize>> = (0..a.layers).collect::<Vec<_>>().chunks(g).map(|x| x.to_vec()).collect();
    let dev_of = |gi: usize| devs[if a.mode == "whole" { 0 } else { gi % devs.len() }].clone();
    let t1 = Instant::now();
    let resident: Vec<AtlasBlock> = if a.mode == "swap" { Vec::new() } else { host.iter().enumerate().map(|(i, hb)| hb.put(&dev_of(i / g))).collect() };
    if a.mode != "swap" {
        for d in &devs {
            d.sync().map_err(|e| anyhow!("sync {e:?}"))?;
        }
        println!("blocks placed on cards: {:.1}s", t1.elapsed().as_secs_f32());
    }

    let (mut waits, mut check) = (Vec::new(), Vec::new());
    let run0 = Instant::now();
    let mut h = h0.clone();
    for step in 0..a.steps {
        h = h0.clone();
        if a.mode == "swap" {
            let load = |gi: usize| -> mpsc::Receiver<Vec<AtlasBlock>> {
                let (tx, rx) = mpsc::channel();
                let (hs, idx, d) = (host.clone(), groups[gi].clone(), dev_of(gi));
                std::thread::spawn(move || {
                    let _ = tx.send(idx.iter().map(|&i| hs[i].put(&d)).collect());
                });
                rx
            };
            let mut next = Some(load(0));
            for gi in 0..groups.len() {
                let w0 = Instant::now();
                let blocks = next.take().unwrap().recv().map_err(|_| anyhow!("loader thread died"))?;
                waits.push(w0.elapsed().as_secs_f32());
                if gi + 1 < groups.len() {
                    next = Some(load(gi + 1));
                }
                for (j, blk) in blocks.iter().enumerate() {
                    h = blk.fwd(h, &c);
                    if step == 0 && gi == 0 && j == 0 {
                        check.push(("after block 0", maxdiff(&to_vec(h.clone())?, &rf.tensor("h_b0")?.1)));
                    }
                }
                let d = dev_of(gi);
                d.sync().map_err(|e| anyhow!("sync {e:?}"))?;
                drop(blocks);
                d.memory_cleanup();
            }
        } else {
            for (i, blk) in resident.iter().enumerate() {
                h = blk.fwd(h, &c);
                if step == 0 && i == 0 {
                    check.push(("after block 0", maxdiff(&to_vec(h.clone())?, &rf.tensor("h_b0")?.1)));
                }
            }
        }
        if step + 1 < a.steps {
            let _ = to_vec(h.clone())?; // finish this pass before the next one is timed
        }
    }
    let out = to_vec(h)?;
    println!("mode {} group {} passes {}: {:.2}s", a.mode, g, a.steps, run0.elapsed().as_secs_f32());
    let (_, want) = rf.tensor("h_last")?;
    let big = want.iter().fold(0f32, |m, x| m.max(x.abs()));
    for (name, d) in &check {
        println!("largest difference from PyTorch {name}: {d:.3e}");
    }
    println!("largest difference from PyTorch after the last block: {:.3e} (largest reference value {:.3})", maxdiff(&out, &want), big);
    if !waits.is_empty() {
        println!("swap: {} group loads, waited {:.2}s in total, longest {:.2}s", waits.len(), waits.iter().sum::<f32>(), waits.iter().cloned().fold(0.0, f32::max));
    }
    Ok(())
}
