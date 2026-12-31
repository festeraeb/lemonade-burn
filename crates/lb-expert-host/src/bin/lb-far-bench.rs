//! What a routed expert costs that no card holds, by where its weights lie, on this machine with this model:
//!
//! 1. in this machine's RAM, computed here (`lb_expert_host::bank`: rows beside the socket that multiplies them);
//! 2. on this machine's disk, read past the page cache by several readers at once, computed here;
//! 3. in another machine's RAM (`--far`, an `lb-expert-host`), computed there: a few kilobytes go each way;
//! 4. in the other machine's RAM, the weights fetched over the link, computed here.
//! 5. half of the experts here, half in the other machine's RAM, both at the same time.
//!
//! ```text
//! lb-far-bench --model M-00001-of-00002.gguf --threads 24 --far tcp://10.0.10.61:7411 --far rdma://10.0.10.61:7412
//! ```
//! A cell is the time of one layer's visit: `k` experts for one token, another random choice every time. Printed: the median and the
//! 90th of 100, and the average (what a token pays), microseconds. Every way's answers are compared with way 1's.

use anyhow::{anyhow, bail, Result};
use clap::Parser;
use lb_expert_host::bank::{Job, Parts};
use lb_expert_host::rowbank::Store;
use lb_expert_host::placement::Wait;
use lb_expert_host::wire::RunReply;
use lb_expert_host::{HostClient, ModelExperts};
use std::fs::File;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(about = "An expert no card holds: here in RAM, on the disk, or in another machine's RAM")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// Threads that compute here, on all sockets together.
    #[arg(long, default_value_t = 24)]
    threads: usize,
    /// Experts copied into this machine's RAM for way 1 (taken evenly from all layers).
    #[arg(long, default_value_t = 600)]
    near: usize,
    /// Readers for the disk.
    #[arg(long, default_value_t = 16)]
    readers: usize,
    /// Bytes a reader asks for at a time.
    #[arg(long, default_value_t = 256 << 10)]
    piece: usize,
    /// Another machine's expert host; may be given more than once.
    #[arg(long)]
    far: Vec<String>,
    #[arg(long, default_value = "spin:200")]
    wait: String,
    /// Experts a visit.
    #[arg(long, default_value = "1,2,3,5,10")]
    k: String,
    /// Visits a cell.
    #[arg(long, default_value_t = 100)]
    rounds: usize,
    /// Leave the disk out.
    #[arg(long)]
    no_disk: bool,
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 20) as usize % n
    }
}

/// Memory that O_DIRECT takes: whole pages.
struct Pages {
    p: *mut u8,
    len: usize,
}
// SAFETY: readers write disjoint ranges, everybody reads afterwards
unsafe impl Send for Pages {}
unsafe impl Sync for Pages {}
impl Pages {
    fn new(len: usize) -> Self {
        let len = len.next_multiple_of(4096);
        // SAFETY: a plain aligned allocation, freed in `drop`
        let p = unsafe { std::alloc::alloc_zeroed(std::alloc::Layout::from_size_align(len, 4096).unwrap()) };
        assert!(!p.is_null());
        Pages { p, len }
    }
}
impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: as allocated in `new`
        unsafe { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.len, 4096).unwrap()) };
    }
}

/// The model's files opened past the page cache, with threads that wait for reads.
struct Disk {
    files: Vec<(usize, usize, File)>,
    buf: Pages,
}

impl Disk {
    /// Where these bytes of the mapping are: file and offset.
    fn at(&self, b: &[u8]) -> Result<(usize, usize)> {
        let p = b.as_ptr() as usize;
        self.files.iter().position(|f| p >= f.0 && p + b.len() <= f.0 + f.1).map(|i| (i, p - self.files[i].0)).ok_or_else(|| anyhow!("bytes outside the files"))
    }
    /// Read the parts; returns where in the buffer each begins.
    fn read(&self, parts: &[&[u8]], readers: usize, piece: usize) -> Result<Vec<usize>> {
        let (mut starts, mut jobs, mut end) = (Vec::new(), Vec::new(), 0usize);
        for b in parts {
            let (f, off) = self.at(b)?;
            let (a, z) = (off / 4096 * 4096, (off + b.len()).next_multiple_of(4096));
            starts.push(end + off - a);
            let mut o = a;
            while o < z {
                let n = piece.min(z - o);
                jobs.push((f, o, end + (o - a), n));
                o += n;
            }
            end += z - a;
        }
        if end > self.buf.len {
            bail!("the buffer is too small");
        }
        let (next, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
        std::thread::scope(|s| {
            for _ in 0..readers.min(jobs.len()) {
                s.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(f, off, at, n)) = jobs.get(i) else { return };
                    // SAFETY: this piece of the buffer belongs to this job
                    let dst = unsafe { std::slice::from_raw_parts_mut(self.buf.p.add(at), n) };
                    let mut got = 0;
                    while got < n {
                        match self.files[f].2.read_at(&mut dst[got..], (off + got) as u64) {
                            Ok(0) => break, // the end of a file that is not whole pages long
                            Ok(m) => got += m,
                            Err(_) => return failed.store(true, Ordering::Relaxed),
                        }
                    }
                });
            }
        });
        if failed.load(Ordering::Relaxed) {
            bail!("a read past the page cache failed");
        }
        Ok(starts)
    }
}

fn line(name: &str, cells: &[(f64, f64)]) {
    println!("{name:<58}{}", cells.iter().map(|(m, p)| format!("{m:>8.0} /{p:>6.0}")).collect::<String>());
}

fn main() -> Result<()> {
    let a = Args::parse();
    let ks: Vec<usize> = a.k.split(',').map(|v| v.trim().parse().map_err(|_| anyhow!("--k {v:?}"))).collect::<Result<_>>()?;
    let kmax = *ks.iter().max().ok_or_else(|| anyhow!("--k is empty"))?;
    let m = ModelExperts::open(&a.model)?;
    // a file may keep the experts of its layers in several types: the one most layers have
    let of = |l: usize| m.shape_of(l);
    let shape = (0..m.n_layer()).filter_map(of).max_by_key(|s| (0..m.n_layer()).filter(|&l| of(l) == Some(*s)).count()).ok_or_else(|| anyhow!("no expert layers"))?;
    let layers: Vec<usize> = (0..m.n_layer()).filter(|&l| of(l) == Some(shape)).collect();
    println!("{} expert layers of {}, an expert {:.2} MB ({} -> {} -> {}); {} threads here on {} sockets; vector code {:?}", layers.len(), m.n_expert, shape.bytes() as f64 / 1e6, m.d, m.n_ff, m.d, a.threads, lb_expert_host::bank::sockets().len(), lb_gguf::kern::simd());
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let input = |rng: &mut Rng| -> Vec<f32> { (0..m.d).map(|_| rng.below(2000) as f32 / 1000.0 - 1.0).collect() };

    // ---- way 1's experts
    let per = (a.near / layers.len()).clamp(kmax, m.n_expert);
    let mut bank = Store::new(shape, per * layers.len(), &lb_expert_host::bank::pool(a.threads, Duration::from_millis(5))).map_err(|e| anyhow!(e))?;
    let t = Instant::now();
    bank.fill(layers.iter().flat_map(|&l| (0..per).map(move |e| (l, e))).map(|(l, e)| ((l as u16, e as u16), m.parts(l, e).unwrap()))).map_err(|e| anyhow!(e))?;
    println!("{} experts copied into RAM in {:.1} s{}", bank.len(), t.elapsed().as_secs_f64(), bank.near_percent(64).map_or(String::new(), |p| format!(", {p:.0} % beside their socket")));
    println!("\nmicroseconds a visit, median / 90th of {}{:>20}{}", a.rounds, "experts a visit:", ks.iter().map(|k| format!("{k:>16}")).collect::<String>());

    // time a way: `f(layer, experts, x) -> outputs`; the outputs of a few visits are compared with the plain bank on the mapped bytes
    let mut time = |name: &str, held: &dyn Fn(usize, usize) -> bool, f: &mut dyn FnMut(usize, &[u16], &[f32]) -> Result<Vec<f32>>| -> Result<()> {
        let from: Vec<(usize, Vec<u16>)> = layers.iter().map(|&l| (l, (0..m.n_expert).filter(|&e| held(l, e)).map(|e| e as u16).collect::<Vec<_>>())).filter(|(_, v)| v.len() >= kmax).collect();
        if from.is_empty() {
            println!("{name:<58}(no layer with {kmax} experts there)");
            return Ok(());
        }
        let mut means: Vec<f64> = Vec::new();
        let (mut cells, mut worst) = (Vec::new(), 0f32);
        for &k in &ks {
            let mut us = Vec::with_capacity(a.rounds);
            for r in 0..a.rounds + 3 {
                let (l, es) = &from[rng.below(from.len())];
                let mut ids: Vec<u16> = Vec::new();
                while ids.len() < k {
                    let e = es[rng.below(es.len())];
                    if !ids.contains(&e) {
                        ids.push(e);
                    }
                }
                let x = input(&mut rng);
                let t = Instant::now();
                let y = f(*l, &ids, &x)?;
                // the first visits wake threads and connections
                if r >= 3 {
                    us.push(t.elapsed().as_secs_f64() * 1e6);
                }
                if r % 40 == 0 {
                    let jobs: Vec<Job<'_>> = ids.iter().map(|&e| Job { key: (u16::MAX, e), x: &x, bytes: m.parts(*l, e as usize) }).collect();
                    let want: Vec<f32> = bank.run(&jobs).map_err(|e| anyhow!(e))?.concat();
                    let top = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
                    if y.len() != want.len() {
                        bail!("{name}: {} values, wanted {}", y.len(), want.len());
                    }
                    worst = y.iter().zip(&want).fold(worst, |m, (a, b)| m.max((a - b).abs() / top));
                }
            }
            us.sort_by(|a, b| a.total_cmp(b));
            cells.push((us[us.len() / 2], us[us.len() * 9 / 10]));
            means.push(us.iter().sum::<f64>() / us.len() as f64);
        }
        line(name, &cells);
        println!("   on average: {}", means.iter().map(|v| format!("{v:.0}")).collect::<Vec<_>>().join(" / "));
        if worst > 1e-5 {
            bail!("{name}: answers differ by {worst:e}");
        }
        Ok(())
    };

    time("1. RAM here, computed here", &|_, e| e < per, &mut |l, ids, x| {
        let jobs: Vec<Job<'_>> = ids.iter().map(|&e| Job { key: (l as u16, e), x, bytes: None }).collect();
        Ok(bank.run(&jobs).map_err(|e| anyhow!(e))?.concat())
    })?;
    if !a.no_disk {
        let files = m.files.shards.iter().zip(&m.files.paths).map(|(g, p)| Ok((g.mapping().as_ptr() as usize, g.mapping().len(), std::fs::OpenOptions::new().read(true).custom_flags(libc::O_DIRECT).open(p)?))).collect::<Result<Vec<_>>>()?;
        let disk = Disk { files, buf: Pages::new((shape.bytes() + 6 * 4096) * kmax) };
        let mut read_us = vec![Vec::new(); kmax + 1];
        time("2. disk here (past the page cache), computed here", &|_, _| true, &mut |l, ids, x| {
            let parts: Vec<Parts<'_>> = ids.iter().map(|&e| m.parts(l, e as usize).unwrap()).collect();
            let flat: Vec<&[u8]> = parts.iter().flat_map(|p| p.iter().copied().filter(|b| !b.is_empty())).collect();
            let t = Instant::now();
            let at = disk.read(&flat, a.readers, a.piece)?;
            read_us[ids.len()].push(t.elapsed().as_secs_f64() * 1e6);
            let n = flat.len() / ids.len();
            // SAFETY: what was just read
            let piece = |i: usize| unsafe { std::slice::from_raw_parts(disk.buf.p.add(at[i]), flat[i].len()) };
            let jobs: Vec<Job<'_>> = ids.iter().enumerate().map(|(j, &e)| Job { key: (u16::MAX, e), x, bytes: Some(if n == 3 { [piece(3 * j), piece(3 * j + 1), piece(3 * j + 2)] } else { [&[], piece(2 * j), piece(2 * j + 1)] }) }).collect();
            Ok(bank.run(&jobs).map_err(|e| anyhow!(e))?.concat())
        })?;
        line("   of it, the reading", &ks.iter().map(|&k| { let v = &mut read_us[k]; v.sort_by(|a, b| a.total_cmp(b)); (v[v.len() / 2], v[v.len() * 9 / 10]) }).collect::<Vec<_>>());
    }
    let wait = Wait::parse(&a.wait).map_err(|e| anyhow!(e))?;
    for addr in &a.far {
        let mut c = match HostClient::connect(addr, wait, Duration::from_secs(5)) {
            Ok(c) => c,
            Err(e) => {
                println!("{addr}: no connection ({e})");
                continue;
            }
        };
        if c.info.fingerprint != m.fingerprint {
            bail!("{addr} has another model file");
        }
        let (held, kind, host) = (c.info.clone(), c.transport(), c.info.name.clone());
        let late = || Some(Instant::now() + Duration::from_secs(5));
        let mut there = vec![Vec::new(); kmax + 1];
        time(&format!("3. RAM of {host}, computed there ({kind})"), &|l, e| held.holds(l, e), &mut |l, ids, x| {
            let one: Vec<&[u32]> = vec![&[0]; ids.len()];
            match c.run(l as u16, ids, &one, x, 1, m.d, late())? {
                RunReply::Ok { y, host_ns, .. } => {
                    there[ids.len()].push(host_ns as f64 / 1e3);
                    Ok(y)
                }
                other => bail!("{other:?}"),
            }
        })?;
        line(&format!("   of it, {host} at work"), &ks.iter().map(|&k| { let v = &mut there[k]; v.sort_by(|a, b| a.total_cmp(b)); if v.is_empty() { (0.0, 0.0) } else { (v[v.len() / 2], v[v.len() * 9 / 10]) } }).collect::<Vec<_>>());
        time(&format!("4. RAM of {host}, weights fetched, computed here ({kind})"), &|l, e| held.holds(l, e), &mut |l, ids, x| {
            let b = c.bytes(l as u16, ids, late())?;
            let (g, u, d) = (shape.gate.map_or(0, |g| g.bytes()), shape.up.bytes(), shape.down.bytes());
            let one = g + u + d;
            if b.len() != one * ids.len() {
                bail!("{} bytes for {} experts", b.len(), ids.len());
            }
            let jobs: Vec<Job<'_>> = b.chunks_exact(one).zip(ids).map(|(b, &e)| Job { key: (u16::MAX, e), x, bytes: Some([&b[..g], &b[g..g + u], &b[g + u..]]) }).collect();
            Ok(bank.run(&jobs).map_err(|e| anyhow!(e))?.concat())
        })?;
        // 5: both ways take turns, visit by visit: the load of the machines changes from one second to the next
        let from: Vec<usize> = layers.iter().copied().filter(|&l| (0..per).filter(|&e| held.holds(l, e)).count() >= 2 * kmax).collect();
        if from.is_empty() {
            continue;
        }
        let mut dice = Rng(0x2545_f491_4f6c_dd1d);
        let (mut alone, mut both) = (Vec::new(), Vec::new());
        for &k in &ks {
            let (mut one, mut two) = (Vec::new(), Vec::new());
            for r in 0..a.rounds + 3 {
                let l = from[dice.below(from.len())];
                // other experts for each way: the second one would find the first one's still in the processor's cache
                let mut ids: Vec<u16> = Vec::new();
                while ids.len() < 2 * k {
                    let e = dice.below(per) as u16;
                    if !ids.contains(&e) && held.holds(l, e as usize) {
                        ids.push(e);
                    }
                }
                let (other, ids) = ids.split_at(k);
                let x = input(&mut dice);
                let mut here = |ids: &[u16]| -> Result<Vec<f32>> {
                    let jobs: Vec<Job<'_>> = ids.iter().map(|&e| Job { key: (l as u16, e), x: &x, bytes: None }).collect();
                    Ok(bank.run(&jobs).map_err(|e| anyhow!(e))?.concat())
                };
                let t = Instant::now();
                here(other)?;
                let first = t.elapsed().as_secs_f64() * 1e6;
                // the larger half stays here
                let (there, own) = ids.split_at(k / 2);
                let t = Instant::now();
                if !there.is_empty() {
                    c.send_run(l as u16, there, &vec![&[0u32][..]; there.len()], &x, 1, m.d)?;
                }
                let mine = here(own)?;
                let mut y = Vec::new();
                if !there.is_empty() {
                    match c.recv_run(late())? {
                        RunReply::Ok { y: far, .. } => y = far,
                        other => bail!("{other:?}"),
                    }
                }
                let second = t.elapsed().as_secs_f64() * 1e6;
                y.extend(mine);
                if r >= 3 {
                    one.push(first);
                    two.push(second);
                }
                let want = here(ids)?;
                let top = want.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
                if y.len() != want.len() || y.iter().zip(&want).any(|(a, b)| (a - b).abs() / top > 1e-5) {
                    bail!("half here, half on {host}: another answer");
                }
            }
            alone.push(one);
            both.push(two);
        }
        for (name, v) in [("5. taking turns: all in RAM here".to_string(), &mut alone), (format!("   and half here, half on {host} at once ({kind})"), &mut both)] {
            let mean = v.iter().map(|v| format!("{:.0}", v.iter().sum::<f64>() / v.len() as f64)).collect::<Vec<_>>().join(" / ");
            line(&name, &v.iter_mut().map(|v| { v.sort_by(|a, b| a.total_cmp(b)); (v[v.len() / 2], v[v.len() * 9 / 10]) }).collect::<Vec<_>>());
            println!("   on average: {mean}");
        }
    }
    println!("\nevery way gave way 1's answers (within 1e-5)");
    Ok(())
}
