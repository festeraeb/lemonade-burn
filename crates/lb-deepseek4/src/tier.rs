//! `lb-deepseek4` tier module: disk-backed expert tier + Nauti-Strata `SXH2` wire-v2 client.
//!
//! Provides:
//!  * [`DiskExpertTier`] — a positioned-I/O (pread/pwrite) expert store that can be shared
//!    between peer Burn engine processes via a common file (e.g. `/dev/shm` or Optane/NVMe).
//!  * [`RemoteExpertClient`] — a `SXH2` wire-v2 helper client over `TcpStream`.
//!
//! No `memmap2` dependency is used; all disk access goes through
//! `std::os::unix::fs::FileExt::{read_exact_at, write_all_at}`.

use anyhow::{anyhow, bail, Context, Result};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

// ---------------------------------------------------------------------------
// Disk expert tier
// ---------------------------------------------------------------------------

/// Magic header for the on-disk tier file.
const TIER_MAGIC: &[u8; 8] = b"LBDS4T1\0";

/// On-disk record header: `(u32 layer, u32 expert, u64 offset, u64 len)`.
const RECORD_BYTES: usize = 4 + 4 + 8 + 8;

/// A disk-backed expert tier using positioned file I/O.
///
/// The file layout is:
/// - `TIER_MAGIC` (8 bytes) + `count` (`u32` LE, 4 bytes)
/// - `count` index records of `(u32 layer, u32 expert, u64 offset, u64 len)` (24 bytes each)
/// - contiguous packed expert payloads (`gate | up | down`)
pub struct DiskExpertTier {
    file: File,
    index: HashMap<(usize, usize), (u64, usize)>,
    path: PathBuf,
    budget_bytes: usize,
}

impl DiskExpertTier {
    /// Read `LB_DS4_TIER_PATH` and `LB_DS4_TIER_MB` (default `8192` MiB when path is set).
    pub fn from_env_cfg() -> Option<(PathBuf, usize)> {
        let p = std::env::var("LB_DS4_TIER_PATH")
            .ok()
            .filter(|s| !s.is_empty())?;
        let mb = std::env::var("LB_DS4_TIER_MB")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(8192);
        Some((PathBuf::from(p), mb))
    }

    /// Open an existing shared tier file if its header matches `>= 90%` of `candidates`,
    /// or build a new one up to `budget_mb`.
    pub fn open_or_build(
        path: &Path,
        budget_mb: usize,
        candidates: &[(usize, usize)],
        expert_bytes: impl Fn(usize, usize) -> Option<Vec<u8>>,
    ) -> Result<Self> {
        let budget_bytes = budget_mb.saturating_mul(1024 * 1024);
        if path.exists() {
            if let Ok(existing) = Self::try_open_existing(path, budget_bytes, candidates) {
                return Ok(existing);
            }
        }

        let mut chosen: Vec<(usize, usize, Vec<u8>)> = Vec::new();
        let mut payload_bytes = 0usize;
        for &(layer, expert) in candidates {
            if let Some(bytes) = expert_bytes(layer, expert) {
                if payload_bytes + bytes.len() > budget_bytes && !chosen.is_empty() {
                    break;
                }
                if bytes.len() <= budget_bytes {
                    payload_bytes += bytes.len();
                    chosen.push((layer, expert, bytes));
                }
            }
        }

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let tmp = path.with_extension("tmp");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)
                .with_context(|| format!("create tier temp {}", tmp.display()))?;

            let count = chosen.len() as u32;
            f.write_all(TIER_MAGIC)?;
            f.write_all(&count.to_le_bytes())?;

            let header_bytes = (TIER_MAGIC.len() + 4 + chosen.len() * RECORD_BYTES) as u64;
            let mut offset = header_bytes;
            for (layer, expert, bytes) in &chosen {
                f.write_all(&(*layer as u32).to_le_bytes())?;
                f.write_all(&(*expert as u32).to_le_bytes())?;
                f.write_all(&offset.to_le_bytes())?;
                f.write_all(&(bytes.len() as u64).to_le_bytes())?;
                offset += bytes.len() as u64;
            }
            for (_, _, bytes) in &chosen {
                f.write_all(bytes)?;
            }
            f.flush()?;
        }
        std::fs::rename(&tmp, path)?;
        Self::try_open_existing(path, budget_bytes, &[])
    }

    fn try_open_existing(
        path: &Path,
        budget_bytes: usize,
        candidates: &[(usize, usize)],
    ) -> Result<Self> {
        let mut f = OpenOptions::new()
            .read(true)
            .open(path)
            .with_context(|| format!("open tier {}", path.display()))?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != TIER_MAGIC {
            bail!("invalid tier magic in {}", path.display());
        }
        let mut cnt_buf = [0u8; 4];
        f.read_exact(&mut cnt_buf)?;
        let count = u32::from_le_bytes(cnt_buf) as usize;
        let mut rec_bytes = vec![0u8; count * RECORD_BYTES];
        f.read_exact(&mut rec_bytes)?;

        let mut index = HashMap::with_capacity(count);
        for chunk in rec_bytes.chunks_exact(RECORD_BYTES) {
            let layer = u32::from_le_bytes(chunk[0..4].try_into().unwrap()) as usize;
            let expert = u32::from_le_bytes(chunk[4..8].try_into().unwrap()) as usize;
            let offset = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let len = u64::from_le_bytes(chunk[16..24].try_into().unwrap()) as usize;
            index.insert((layer, expert), (offset, len));
        }

        if !candidates.is_empty() {
            let hits = candidates
                .iter()
                .filter(|&&(l, e)| index.contains_key(&(l, e)))
                .count();
            if hits * 10 < candidates.len() * 9 {
                bail!("tier {} drifted ({hits}/{} hits)", path.display(), candidates.len());
            }
        }

        Ok(Self {
            file: f,
            index,
            path: path.to_path_buf(),
            budget_bytes,
        })
    }

    /// Read a cached expert payload via positioned `pread`. Returns `Ok(false)` on miss.
    pub fn read_expert(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<bool> {
        let Some(&(offset, len)) = self.index.get(&(layer, expert)) else {
            return Ok(false);
        };
        if dst.len() < len {
            bail!("dst buffer {} < expert len {len}", dst.len());
        }
        self.file.read_exact_at(&mut dst[..len], offset)?;
        Ok(true)
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn contains(&self, layer: usize, expert: usize) -> bool {
        self.index.contains_key(&(layer, expert))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }
}

// ---------------------------------------------------------------------------
// Nauti-Strata SXH2 wire-v2 helper client
// ---------------------------------------------------------------------------

pub const SXH2_MAGIC: u32 = 0x32485853; // "SXH2"
pub const K_HELLO: u32 = 1;
pub const K_HOLD: u32 = 2;
pub const K_COMPUTE: u32 = 3;
pub const K_RELEASE: u32 = 4;
pub const K_RDMA: u32 = 5;
pub const K_OK: u32 = 8;
pub const K_ERR: u32 = 9;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireHead {
    pub magic: u32,
    pub msg_type: u32,
    pub bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireHello {
    pub model_key: u64,
    pub n_expert: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireHelloOk {
    pub devices: u32,
    pub flags: u32,
    pub capacity: u64,
    pub ram_capacity: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WirePair {
    pub layer: i32,
    pub expert: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WireHeld {
    pub layer: i32,
    pub expert: i32,
    pub kind: u32,
    pub reserved: u32,
    pub addr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireComputeHead {
    pub layer: i32,
    pub rows: i32,
    pub limit: f32,
    pub flags: u32,
    pub n: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireEntry {
    pub expert: i32,
    pub row: i32,
    pub weight: f32,
}

fn as_bytes<T: Copy>(v: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((v as *const T) as *const u8, std::mem::size_of::<T>()) }
}

fn slice_as_bytes<T: Copy>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn from_bytes<T: Copy>(b: &[u8]) -> Result<T> {
    if b.len() != std::mem::size_of::<T>() {
        bail!("wire size mismatch: got {}, want {}", b.len(), std::mem::size_of::<T>());
    }
    let mut out = std::mem::MaybeUninit::<T>::uninit();
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), out.as_mut_ptr() as *mut u8, b.len());
        Ok(out.assume_init())
    }
}

pub struct RemoteExpertClient {
    stream: TcpStream,
}

impl RemoteExpertClient {
    pub fn connect(addr: &str, timeout: Duration, hello: WireHello) -> Result<(Self, WireHelloOk)> {
        let sa: SocketAddr = addr.parse().with_context(|| format!("parse helper addr {addr}"))?;
        let stream = TcpStream::connect_timeout(&sa, timeout)?;
        stream.set_read_timeout(Some(timeout))?;
        stream.set_write_timeout(Some(timeout))?;
        let mut client = Self { stream };
        client.send_frame(K_HELLO, as_bytes(&hello))?;
        let (ty, payload) = client.recv_frame()?;
        if ty != K_OK {
            bail!("helper hello rejected (type={ty}): {}", String::from_utf8_lossy(&payload));
        }
        let ok: WireHelloOk = from_bytes(&payload)?;
        Ok((client, ok))
    }

    pub fn hold(&mut self, where_flag: u32, pairs: &[WirePair]) -> Result<Vec<WireHeld>> {
        let mut payload = Vec::with_capacity(8 + std::mem::size_of_val(pairs));
        payload.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
        payload.extend_from_slice(&where_flag.to_le_bytes());
        payload.extend_from_slice(slice_as_bytes(pairs));
        self.send_frame(K_HOLD, &payload)?;
        let (ty, resp) = self.recv_frame()?;
        if ty != K_OK {
            bail!("helper hold failed (type={ty}): {}", String::from_utf8_lossy(&resp));
        }
        if resp.len() < 4 {
            bail!("helper hold response too short");
        }
        let n = u32::from_le_bytes(resp[0..4].try_into().unwrap()) as usize;
        let rec_sz = std::mem::size_of::<WireHeld>();
        if resp.len() != 4 + n * rec_sz {
            bail!("helper hold response len mismatch");
        }
        let mut out = Vec::with_capacity(n);
        for chunk in resp[4..].chunks_exact(rec_sz) {
            out.push(from_bytes::<WireHeld>(chunk)?);
        }
        Ok(out)
    }

    pub fn compute(
        &mut self,
        layer: i32,
        limit: f32,
        input_f32: &[f32],
        entries: &[WireEntry],
        n_embd: usize,
    ) -> Result<Vec<f32>> {
        let rows = if n_embd == 0 { 0 } else { input_f32.len() / n_embd };
        let head = WireComputeHead {
            layer,
            rows: rows as i32,
            limit,
            flags: 0,
            n: entries.len() as u32,
            reserved: 0,
        };
        let mut payload = Vec::with_capacity(
            std::mem::size_of::<WireComputeHead>()
                + std::mem::size_of_val(input_f32)
                + std::mem::size_of_val(entries),
        );
        payload.extend_from_slice(as_bytes(&head));
        payload.extend_from_slice(slice_as_bytes(input_f32));
        payload.extend_from_slice(slice_as_bytes(entries));
        self.send_frame(K_COMPUTE, &payload)?;
        let (ty, resp) = self.recv_frame()?;
        if ty != K_OK {
            bail!("helper compute failed (type={ty}): {}", String::from_utf8_lossy(&resp));
        }
        if resp.len() != rows * n_embd * 4 {
            bail!("helper compute output size {} != {}", resp.len(), rows * n_embd * 4);
        }
        let mut out = Vec::with_capacity(rows * n_embd);
        for c in resp.chunks_exact(4) {
            out.push(f32::from_le_bytes(c.try_into().unwrap()));
        }
        Ok(out)
    }

    fn send_frame(&mut self, msg_type: u32, payload: &[u8]) -> Result<()> {
        let head = WireHead {
            magic: SXH2_MAGIC,
            msg_type,
            bytes: payload.len() as u64,
        };
        self.stream.write_all(as_bytes(&head))?;
        if !payload.is_empty() {
            self.stream.write_all(payload)?;
        }
        self.stream.flush()?;
        Ok(())
    }

    fn recv_frame(&mut self) -> Result<(u32, Vec<u8>)> {
        let mut hbuf = [0u8; std::mem::size_of::<WireHead>()];
        self.stream.read_exact(&mut hbuf)?;
        let head: WireHead = from_bytes(&hbuf)?;
        if head.magic != SXH2_MAGIC {
            return Err(anyhow!("bad SXH2 magic: 0x{:08x}", head.magic));
        }
        let mut payload = vec![0u8; head.bytes as usize];
        if !payload.is_empty() {
            self.stream.read_exact(&mut payload)?;
        }
        Ok((head.msg_type, payload))
    }
}

// Keep unused imports clean if needed
#[allow(dead_code)]
fn _seek_helper(f: &mut File, off: u64) -> Result<()> {
    f.seek(SeekFrom::Start(off))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_struct_sizes_match_expert_wire_hpp() {
        assert_eq!(std::mem::size_of::<WireHead>(), 16);
        assert_eq!(std::mem::size_of::<WireHello>(), 24);
        assert_eq!(std::mem::size_of::<WireHelloOk>(), 24);
        assert_eq!(std::mem::size_of::<WirePair>(), 8);
        assert_eq!(std::mem::size_of::<WireHeld>(), 24);
        assert_eq!(std::mem::size_of::<WireComputeHead>(), 24);
        assert_eq!(std::mem::size_of::<WireEntry>(), 12);
    }

    #[test]
    fn disk_expert_tier_roundtrip_and_shared_reuse() {
        let dir = std::env::temp_dir().join(format!("lb_ds4_tier_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let path = dir.join("shared.tier");
        let candidates = vec![(0, 1), (0, 2), (20, 7)];

        let tier_a = DiskExpertTier::open_or_build(&path, 4, &candidates, |l, e| {
            Some(vec![(l as u8).wrapping_add(e as u8); 1024])
        })
        .expect("build tier");
        assert_eq!(tier_a.len(), 3);
        assert!(tier_a.contains(20, 7));

        // Peer engine opens the exact same shared file without rewriting
        let tier_b = DiskExpertTier::open_or_build(&path, 4, &candidates, |_, _| {
            panic!("should reuse existing shared tier instead of rebuilding")
        })
        .expect("reuse tier");
        let mut buf = vec![0u8; 1024];
        assert!(tier_b.read_expert(20, 7, &mut buf).unwrap());
        assert!(buf.iter().all(|&b| b == 27));
        assert!(!tier_b.read_expert(1, 99, &mut buf).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
