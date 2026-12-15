//! Run the DiT on one device, split across several, or with block reloading ("swap"), and
//! check the answer against the PyTorch reference.
use anyhow::{anyhow, Result};
use burn::tensor::{Device, Tensor, TensorData};
use clap::Parser;
use lb_diffusion::{device, to_vec, Block, Cond, Ends, HostBlock, Weights};
use std::sync::mpsc;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    /// Weights (safetensors; several files comma separated)
    #[arg(long)]
    weights: String,
    /// Reference file from make_ref.py (x, t, y, out, h_in, h_b0, h_b27)
    #[arg(long)]
    reference: String,
    /// Devices, comma separated: cuda:0,cuda:1 or vulkan:0 or cuda:0,vulkan:1 ...
    #[arg(long, default_value = "vulkan:0")]
    devices: String,
    /// whole: all blocks on the first device. split: groups alternate devices, all resident.
    /// swap: only the running group and the next one are on cards; the idle card reloads.
    #[arg(long, default_value = "whole")]
    mode: String,
    /// Blocks per group for split and swap
    #[arg(long, default_value_t = 7)]
    group: usize,
    /// Repeat the pass this many times as a plain fixed-step loop (1 = compare with the reference)
    #[arg(long, default_value_t = 1)]
    steps: usize,
    /// Repeat the input this many times along the batch (a heavier load)
    #[arg(long, default_value_t = 1)]
    tile: usize,
    /// Folder for the state file written between groups in swap mode
    #[arg(long)]
    state_dir: Option<String>,
    /// Number of transformer blocks and attention heads
    #[arg(long, default_value_t = 28)]
    layers: usize,
    #[arg(long, default_value_t = 16)]
    heads: usize,
}

fn maxdiff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let devs: Vec<Device> = a.devices.split(',').map(device).collect::<Result<_>>()?;
    let t0 = Instant::now();
    let ws = Weights::open(&a.weights)?;
    let rf = Weights::open(&a.reference)?;
    let host: Vec<HostBlock> = (0..a.layers).map(|i| HostBlock::load(&ws, i, a.heads)).collect::<Result<_>>()?;
    let ends = Ends::load(&ws, &devs[0])?;
    drop(ws);
    let per_block = host[0].bytes();
    println!("weights in host memory: {:.1}s; {} blocks of {:.0} MB; devices {}", t0.elapsed().as_secs_f32(), host.len(), per_block as f64 / 1e6, a.devices);

    let (xs, x) = rf.get("x")?.clone();
    let (ts, ys) = (rf.get("t")?.1.clone(), rf.get("y")?.1.clone());
    let b0 = xs[0];
    let rep = |v: &Vec<f32>| -> Vec<f32> { (0..a.tile).flat_map(|_| v.iter().copied()).collect() };
    let batch = b0 * a.tile;
    let cond_at = |scale: f32| Cond::new(&rep(&ts).iter().map(|t| t * scale).collect::<Vec<_>>(), &rep(&ys).iter().map(|y| *y as usize).collect::<Vec<_>>());
    let mut lat = Tensor::<4>::from_data(TensorData::new(rep(&x), [batch, xs[1], xs[2], xs[3]]), &devs[0]);

    let groups: Vec<Vec<usize>> = (0..a.layers).collect::<Vec<_>>().chunks(a.group.max(1)).map(|c| c.to_vec()).collect();
    let dev_of = |g: usize| devs[if a.mode == "whole" { 0 } else { g % devs.len() }].clone();

    // resident blocks for whole and split
    let t1 = Instant::now();
    let resident: Vec<Option<Block>> = if a.mode == "swap" {
        (0..a.layers).map(|_| None).collect()
    } else {
        host.iter().enumerate().map(|(i, hb)| Some(hb.put(&dev_of(i / a.group.max(1))))).collect()
    };
    if a.mode != "swap" {
        println!("blocks placed on cards: {:.1}s", t1.elapsed().as_secs_f32());
    }

    let host = std::sync::Arc::new(host);
    let mut waits = Vec::new();
    let mut tparts = [0f32; 3];
    let mut check: Vec<(String, f32)> = Vec::new();
    let run0 = Instant::now();
    for step in 0..a.steps {
        let c = cond_at(1.0 - step as f32 / a.steps as f32);
        let mut h = ends.tokens(lat.clone());
        if step == 0 && a.steps == 1 && a.tile == 1 {
            check.push(("after patch embedding".into(), maxdiff(&to_vec(h.clone())?, &rf.get("h_in")?.1)));
        }
        if a.mode == "swap" {
            // A loader thread per group: group g+1 is copied to its card while group g computes.
            let load = |g: usize| -> mpsc::Receiver<Vec<Block>> {
                let (tx, rx) = mpsc::channel();
                // the loader reads the standing copy in place: no host-side copy of the group
                let (hs, idx, d) = (host.clone(), groups[g].clone(), dev_of(g));
                std::thread::spawn(move || {
                    let _ = tx.send(idx.iter().map(|&i| hs[i].put(&d)).collect());
                });
                rx
            };
            let mut next = Some(load(0));
            for g in 0..groups.len() {
                let w0 = Instant::now();
                let blocks = next.take().unwrap().recv().map_err(|_| anyhow!("loader thread died"))?;
                waits.push(w0.elapsed().as_secs_f32());
                if g + 1 < groups.len() {
                    next = Some(load(g + 1));
                }
                if let Some(dir) = &a.state_dir {
                    // the hand-off state: enough to pause here and resume on any device
                    let hv = to_vec(h.clone())?;
                    let path = format!("{dir}/dit_state_g{g}.f32");
                    std::thread::spawn(move || {
                        let bytes: Vec<u8> = hv.iter().flat_map(|f| f.to_le_bytes()).collect();
                        let _ = std::fs::write(path, bytes);
                    });
                }
                let tc = Instant::now();
                for blk in &blocks {
                    h = blk.fwd(h, &c);
                }
                tparts[0] += tc.elapsed().as_secs_f32();
                // Finish this group's work, drop its blocks, then hand the card's memory back.
                // Without `memory_cleanup` the pool keeps every dropped block: on two P100s the
                // cards filled to 16 GB by the third pass and the run died "out of device memory".
                let d = dev_of(g);
                let ts = Instant::now();
                d.sync().map_err(|e| anyhow!("sync {e:?}"))?;
                tparts[1] += ts.elapsed().as_secs_f32();
                let td = Instant::now();
                drop(blocks);
                d.memory_cleanup();
                tparts[2] += td.elapsed().as_secs_f32();
            }
        } else {
            for (i, blk) in resident.iter().enumerate() {
                h = blk.as_ref().unwrap().fwd(h, &c);
                if step == 0 && a.steps == 1 && a.tile == 1 && i == 0 {
                    check.push(("after block 0".into(), maxdiff(&to_vec(h.clone())?, &rf.get("h_b0")?.1)));
                }
            }
        }
        if step == 0 && a.steps == 1 && a.tile == 1 {
            check.push(("after block 27".into(), maxdiff(&to_vec(h.clone())?, &rf.get("h_b27")?.1)));
        }
        let out = ends.finish(h, &c);
        if a.steps == 1 {
            let o = to_vec(out)?;
            if a.tile == 1 {
                let r = &rf.get("out")?.1;
                check.push(("output".into(), maxdiff(&o, r)));
                println!("reference output largest value {:.3}", r.iter().fold(0f32, |m, v| m.max(v.abs())));
            }
        } else {
            let [b, _, hh, ww] = out.dims();
            let eps = out.slice([0..b, 0..xs[1], 0..hh, 0..ww]);
            lat = lat - eps / a.steps as f32;
        }
    }
    let fin = to_vec(lat)?;
    let secs = run0.elapsed().as_secs_f32();
    println!("mode {} group {} steps {} batch {}: {:.2}s", a.mode, a.group, a.steps, batch, secs);
    for (name, d) in &check {
        println!("largest difference from PyTorch {name}: {d:.3e}");
    }
    if !waits.is_empty() {
        let tot: f32 = waits.iter().sum();
        println!("swap: {} group loads, waited {:.2}s in total, longest {:.2}s", waits.len(), tot, waits.iter().cloned().fold(0.0, f32::max));
        println!("swap time: compute calls {:.2}s, sync {:.2}s, drop and cleanup {:.2}s", tparts[0], tparts[1], tparts[2]);
    }
    let sum: f64 = fin.iter().map(|v| *v as f64).sum();
    println!("final latent checksum {sum:.6} (compare across modes and devices)");
    Ok(())
}
