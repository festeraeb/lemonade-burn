//! Holds one tensor of a GGUF file in a card's memory and hands out its rows (see the library for the wire format).
//!
//! `lb-table-host --model FILE --device bus:0000:3d:00.0 --listen 127.0.0.1:8190 [--check 20000]`
use anyhow::{anyhow, bail, Context, Result};
use clap::Parser;
use lb_gguf::{GgufSet, QuantMat};
use lb_table_host::{MAGIC, MAX_ROWS};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Parser)]
struct Args {
    /// GGUF file (the first one of a split set)
    #[arg(long)]
    model: std::path::PathBuf,
    /// Tensor to hold
    #[arg(long, default_value = "per_layer_token_embd.weight")]
    tensor: String,
    /// Card: `bus:<pci id>`
    #[arg(long)]
    device: String,
    #[arg(long, default_value = "127.0.0.1:8190")]
    listen: String,
    /// Compare this many rows, spread over the table, with the file before serving
    #[arg(long, default_value_t = 20000)]
    check: usize,
    /// Size of one buffer on the card
    #[arg(long, default_value_t = 1024)]
    chunk_mb: usize,
    /// Largest number of engines at once
    #[arg(long, default_value_t = 8)]
    clients: usize,
}

struct Card {
    dev: wgpu::Device,
    q: wgpu::Queue,
    chunks: Vec<wgpu::Buffer>,
    rows_per_chunk: usize,
    rows: usize,
    row_bytes: usize,
    stage: wgpu::Buffer,
}

impl Card {
    fn open(spec: &str, stage_bytes: u64, chunk: u64) -> Result<(wgpu::Device, wgpu::Queue, wgpu::Buffer)> {
        let want = spec.strip_prefix("bus:").ok_or_else(|| anyhow!("--device {spec:?}: use bus:<pci id>"))?.to_ascii_lowercase();
        let inst = wgpu::Instance::new(wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..wgpu::InstanceDescriptor::new_without_display_handle() });
        let all = pollster::block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN));
        let seen: Vec<String> = all.iter().map(|a| a.get_info()).map(|i| format!("{} [{}]", i.name, i.device_pci_bus_id)).collect();
        let a = all.into_iter().find(|a| a.get_info().device_pci_bus_id.to_ascii_lowercase() == want).ok_or_else(|| anyhow!("no card at {want} ({})", seen.join("; ")))?;
        let mut limits = wgpu::Limits::default();
        limits.max_buffer_size = chunk.max(stage_bytes);
        if limits.max_buffer_size > a.limits().max_buffer_size {
            bail!("the card allows buffers up to {} bytes, use a smaller --chunk-mb", a.limits().max_buffer_size);
        }
        eprintln!("table host: {}", a.get_info().name);
        let (dev, q) = pollster::block_on(a.request_device(&wgpu::DeviceDescriptor { label: Some("table"), required_limits: limits, ..Default::default() }))?;
        let stage = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("stage"), size: stage_bytes, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        Ok((dev, q, stage))
    }

    fn wait(dev: &wgpu::Device) -> Result<()> {
        dev.poll(wgpu::PollType::wait_indefinitely()).map_err(|e| anyhow!("card: {e:?}"))?;
        Ok(())
    }

    fn load(spec: &str, table: &[u8], rows: usize, row_bytes: usize, chunk_mb: usize) -> Result<Self> {
        if row_bytes % 4 != 0 {
            bail!("rows of {row_bytes} bytes: copies on the card need a multiple of 4");
        }
        let rows_per_chunk = (chunk_mb << 20) / row_bytes;
        let (dev, q, stage) = Self::open(spec, (MAX_ROWS * row_bytes) as u64, (rows_per_chunk * row_bytes) as u64)?;
        let mut chunks = Vec::new();
        for part in table.chunks(rows_per_chunk * row_bytes) {
            let scope = dev.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let b = dev.create_buffer(&wgpu::BufferDescriptor { label: Some("rows"), size: part.len() as u64, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
            if let Some(e) = pollster::block_on(scope.pop()) {
                bail!("the table does not fit on the card (after {} MB): {e}", chunks.len() * chunk_mb);
            }
            for (i, p) in part.chunks(64 << 20).enumerate() {
                q.write_buffer(&b, (i * (64 << 20)) as u64, p);
                q.submit([]);
                Self::wait(&dev)?;
            }
            chunks.push(b);
        }
        Ok(Self { dev, q, chunks, rows_per_chunk, rows, row_bytes, stage })
    }

    fn read(&self, rows: &[u64], out: &mut Vec<u8>) -> Result<()> {
        let rb = self.row_bytes as u64;
        let mut enc = self.dev.create_command_encoder(&Default::default());
        for (i, &r) in rows.iter().enumerate() {
            let r = r as usize;
            enc.copy_buffer_to_buffer(&self.chunks[r / self.rows_per_chunk], (r % self.rows_per_chunk) as u64 * rb, &self.stage, i as u64 * rb, rb);
        }
        self.q.submit([enc.finish()]);
        let n = rows.len() as u64 * rb;
        let (tx, rx) = std::sync::mpsc::channel();
        self.stage.slice(..n).map_async(wgpu::MapMode::Read, move |r| drop(tx.send(r)));
        Self::wait(&self.dev)?;
        rx.recv()??;
        out.clear();
        out.extend_from_slice(&self.stage.slice(..n).get_mapped_range()?);
        self.stage.unmap();
        Ok(())
    }
}

#[derive(Default)]
struct Count {
    requests: AtomicU64,
    rows: AtomicU64,
    micros: AtomicU64,
}

fn serve(mut s: TcpStream, card: &Mutex<Card>, n: &Count) -> Result<()> {
    s.set_nodelay(true)?;
    let (rows, rb) = {
        let c = card.lock().unwrap();
        (c.rows as u64, c.row_bytes as u64)
    };
    for v in [MAGIC, rows, rb] {
        s.write_all(&v.to_le_bytes())?;
    }
    let (mut head, mut body, mut out) = ([0u8; 4], Vec::new(), Vec::new());
    loop {
        if s.read_exact(&mut head).is_err() {
            return Ok(()); // the engine went away
        }
        let k = u32::from_le_bytes(head) as usize;
        if k == 0 || k > MAX_ROWS {
            bail!("a request for {k} rows");
        }
        body.resize(k * 8, 0);
        s.read_exact(&mut body)?;
        let want: Vec<u64> = body.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect();
        if let Some(r) = want.iter().find(|&&r| r >= rows) {
            bail!("row {r} of {rows}");
        }
        let t = Instant::now();
        card.lock().unwrap().read(&want, &mut out)?;
        n.micros.fetch_add(t.elapsed().as_micros() as u64, Relaxed);
        n.requests.fetch_add(1, Relaxed);
        n.rows.fetch_add(k as u64, Relaxed);
        s.write_all(&out)?;
    }
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).with_context(|| a.model.display().to_string())?;
    let name = a.tensor;
    let (f, t) = g.find(&name).ok_or_else(|| anyhow!("no tensor {name} in the file"))?;
    if t.dims.len() != 2 {
        bail!("{name} has {} dimensions, a table has 2", t.dims.len());
    }
    let m = QuantMat::new(t.ty, t.dims[1] as usize, t.dims[0] as usize, f.tensor_bytes(t));
    let rb = m.row_bytes();
    let t = Instant::now();
    let card = Card::load(&a.device, m.bytes, m.rows, rb, a.chunk_mb)?;
    eprintln!("table host: {name}: {} rows of {rb} bytes ({} bytes, {:?}) on {} in {:.1}s", m.rows, m.bytes.len(), m.ty, a.device, t.elapsed().as_secs_f64());
    // A multiplier prime to any table size near this one walks over all of it.
    let step = (m.rows as u64 / 2 * 2 + 1).wrapping_mul(0x9E37_79B9) % m.rows as u64;
    let probe: Vec<u64> = (0..a.check as u64).map(|i| (i as u128 * step as u128 % m.rows as u128) as u64).chain([0, m.rows as u64 - 1]).collect();
    let mut out = Vec::new();
    for size in [16usize, 4096] {
        let (mut wrong, mut calls, t) = (0, 0, Instant::now());
        for w in probe.chunks(size) {
            card.read(w, &mut out)?;
            calls += 1;
            wrong += w.iter().zip(out.chunks(rb)).filter(|(&r, got)| *got != m.row(r as usize)).count();
        }
        eprintln!("table host: check, {} rows in requests of {size}: {wrong} differ from the file, {:.3} ms a request", probe.len(), t.elapsed().as_secs_f64() * 1e3 / calls as f64);
        if wrong > 0 {
            bail!("the card does not give back what the file holds");
        }
    }
    drop(g); // the file is not needed any more: its pages may leave the RAM
    let l = TcpListener::bind(&a.listen).with_context(|| a.listen.clone())?;
    let (card, n) = (Arc::new(Mutex::new(card)), Arc::new(Count::default()));
    eprintln!("table host: listening on {}", a.listen);
    let live = Arc::new(());
    let nn = n.clone();
    std::thread::spawn(move || {
        let mut last = (0, 0, 0);
        loop {
            std::thread::sleep(Duration::from_secs(30));
            let now = (nn.requests.load(Relaxed), nn.rows.load(Relaxed), nn.micros.load(Relaxed));
            if now.0 > last.0 {
                let k = now.0 - last.0;
                eprintln!("table host: 30 s: {k} requests, {} rows, {:.3} ms a request on the card", now.1 - last.1, (now.2 - last.2) as f64 / 1e3 / k as f64);
            }
            last = now;
        }
    });
    for s in l.incoming() {
        let s = s?;
        if Arc::strong_count(&live) > a.clients {
            continue; // dropped: the engine then reads the file itself
        }
        let (card, n, mark) = (card.clone(), n.clone(), live.clone());
        std::thread::spawn(move || {
            if let Err(e) = serve(s, &card, &n) {
                eprintln!("table host: a connection closed: {e:#}");
            }
            drop(mark);
        });
    }
    Ok(())
}
