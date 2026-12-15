//! Saved reads: the state of a sequence after a prompt has been read, kept as a file, so that the next request that starts with the
//! same tokens (in this process, after a restart, on another card or on another node that sees the folder) loads the file instead
//! of reading those tokens again. It is the disk tier under the in-memory prompt cache of `Session`, and it is there for the time
//! to the first token: on the 1,983-token test prompt a P100 took 32.8 s to read and 0.9 s to load (docs/QWEN4.md, round 8).
//!
//! This file knows nothing about any model. A decoder that can write its state (`Decoder::save_checkpoint` / `load_checkpoint`,
//! `state_identity`) gets saved reads; the others are unchanged.
//!
//! **Folder** `LB_SAVED_READS_DIR` (unset: off). One file a saved read:
//! `<identity hash>-<tokens, 9 digits>-<hash of the tokens>.lbsr`, so the longest saved start of a prompt is found from the file
//! names alone, with no index file to keep in step between processes. A file is written under a temporary name, synced, checked for
//! its size and renamed, so a reader never sees half a file (a write to a share can be cut short without an error).
//!
//! **File** `LBSR0001`, the identity string, the token ids, then the decoder's state. The tokens are compared with the prompt before
//! the state is used: the hash in the name only finds candidates.
//!
//! **Knobs** (environment; all optional):
//! - `LB_SAVED_READS_MIN` tokens a save or a load must cover to be worth a file (default 256).
//! - `LB_SAVED_READS_ENC` how the K/V part is stored: `f32` (exact), `f16`, `q8`, or `auto` (default: f32 up to 8,192 tokens, f16
//!   above; q8 only when asked for: it changed the text after some tens of tokens in one test).
//! - `LB_SAVED_READS_MAX_GB` size of the folder (default 16); the files used longest ago go first.
//! - `LB_SAVED_READS_EVERY_S` seconds of reading between resume points of one long read (default 120; 0 = none), so a read of
//!   hours survives a restart.
//!
//! **When is a file loaded?** When it covers at least `MIN` tokens more than memory already holds and loading is expected to be
//! faster than reading: tokens / (this process's measured reading speed) against bytes / (its measured loading speed). Until both
//! have been measured once the file is loaded.

use std::cell::Cell;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

const MAGIC: &[u8; 8] = b"LBSR0001";
const EXT: &str = "lbsr";

/// FNV-1a, 64 bit, over the little-endian bytes of the tokens; `h` carries on from a shorter prefix.
fn fnv_tokens(mut h: u64, toks: &[u32]) -> u64 {
    for t in toks {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h
}

const FNV0: u64 = 0xCBF2_9CE4_8422_2325;

fn fnv_bytes(b: &[u8]) -> u64 {
    b.iter().fold(FNV0, |h, &x| (h ^ x as u64).wrapping_mul(0x0000_0100_0000_01B3))
}

/// A saved read found for a prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct Found {
    /// tokens it covers
    pub n: usize,
    pub path: PathBuf,
    pub bytes: u64,
}

/// What one request took from the store, for the reply's `timings` (states are written after the reply; the log names them).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Used {
    /// tokens restored from a file (0: none)
    pub loaded_tokens: usize,
    pub load_s: f64,
}

pub struct Store {
    dir: PathBuf,
    identity: String,
    id_hash: u64,
    pub min_tokens: usize,
    enc: String,
    max_bytes: u64,
    pub every_s: f64,
    /// measured by this process: tokens a second read, bytes a second loaded (0 = not yet)
    read_tps: Cell<f64>,
    load_bps: Cell<f64>,
}

fn env_num<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

impl Store {
    /// The store named by the environment for a decoder with this identity. `None`: no folder set, the decoder has no identity
    /// (it cannot write its state), or the folder cannot be made.
    pub fn from_env(identity: Option<String>) -> Option<Store> {
        let dir = PathBuf::from(std::env::var("LB_SAVED_READS_DIR").ok().filter(|d| !d.trim().is_empty())?);
        let identity = identity?;
        let s = Store::new(dir, identity, env_num("LB_SAVED_READS_MIN", 256usize), std::env::var("LB_SAVED_READS_ENC").unwrap_or_else(|_| "auto".into()), (env_num("LB_SAVED_READS_MAX_GB", 16.0f64) * 1e9) as u64, env_num("LB_SAVED_READS_EVERY_S", 120.0f64));
        match s {
            Ok(s) => {
                eprintln!("lemonade-burn-server: saved reads in {} (identity {:016x}, at least {} tokens, K/V {}, folder up to {:.1} GB)", s.dir.display(), s.id_hash, s.min_tokens, s.enc, s.max_bytes as f64 / 1e9);
                Some(s)
            }
            Err(e) => {
                eprintln!("lemonade-burn-server: saved reads are off: {e}");
                None
            }
        }
    }

    pub fn new(dir: PathBuf, identity: String, min_tokens: usize, enc: String, max_bytes: u64, every_s: f64) -> io::Result<Store> {
        fs::create_dir_all(&dir)?;
        if !matches!(enc.as_str(), "auto" | "f32" | "f16" | "q8") {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("LB_SAVED_READS_ENC={enc}: use auto, f32, f16 or q8")));
        }
        let id_hash = fnv_bytes(identity.as_bytes());
        Ok(Store { dir, identity, id_hash, min_tokens: min_tokens.max(1), enc, max_bytes, every_s, read_tps: Cell::new(0.0), load_bps: Cell::new(0.0) })
    }

    /// How the K/V part of a state of `n` tokens is stored.
    pub fn enc_for(&self, n: usize) -> &str {
        match self.enc.as_str() {
            "auto" => {
                if n <= 8192 {
                    "f32"
                } else {
                    "f16"
                }
            }
            e => e,
        }
    }

    fn name(&self, n: usize, tok_hash: u64) -> String {
        format!("{:016x}-{:09}-{:016x}.{EXT}", self.id_hash, n, tok_hash)
    }

    /// (tokens, token hash, path, bytes, last use) of every saved read of this identity.
    fn entries(&self) -> Vec<(usize, u64, PathBuf, u64, SystemTime)> {
        let mut out = Vec::new();
        let Ok(rd) = fs::read_dir(&self.dir) else { return out };
        let want = format!("{:016x}-", self.id_hash);
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(&format!(".{EXT}")) else { continue };
            let Some(rest) = stem.strip_prefix(&want) else { continue };
            let mut it = rest.split('-');
            let (Some(n), Some(h), None) = (it.next().and_then(|v| v.parse::<usize>().ok()), it.next().and_then(|v| u64::from_str_radix(v, 16).ok()), it.next()) else { continue };
            let Ok(md) = e.metadata() else { continue };
            out.push((n, h, e.path(), md.len(), md.modified().unwrap_or(SystemTime::UNIX_EPOCH)));
        }
        out
    }

    /// The longest saved read that is a start of `prompt`, covers more than `more_than` tokens and leaves at least one token to
    /// run (the last prompt token's logits start the answer). Found from the file names; the tokens are checked on load.
    pub fn find(&self, prompt: &[u32], more_than: usize) -> Option<Found> {
        let limit = prompt.len().saturating_sub(1);
        let mut cands: Vec<(usize, u64, PathBuf, u64)> = self.entries().into_iter().filter(|e| e.0 > more_than && e.0 <= limit).map(|e| (e.0, e.1, e.2, e.3)).collect();
        if cands.is_empty() {
            return None;
        }
        cands.sort_by_key(|c| c.0);
        let (mut h, mut at) = (FNV0, 0usize);
        let mut best = None;
        for (n, th, path, bytes) in cands {
            h = fnv_tokens(h, &prompt[at..n]);
            at = n;
            if h == th {
                best = Some(Found { n, path, bytes });
            }
        }
        best
    }

    /// Is a state of exactly these tokens already saved?
    pub fn has(&self, tokens: &[u32]) -> bool {
        self.dir.join(self.name(tokens.len(), fnv_tokens(FNV0, tokens))).is_file()
    }

    /// Whether loading `f` beats reading the `gain` tokens it saves (see the module text).
    pub fn worth_loading(&self, gain: usize, bytes: u64) -> bool {
        if gain < self.min_tokens {
            return false;
        }
        let (tps, bps) = (self.read_tps.get(), self.load_bps.get());
        if tps <= 0.0 || bps <= 0.0 {
            return true;
        }
        bytes as f64 / bps < gain as f64 / tps
    }

    /// This process read `tokens` in `secs` (only reads long enough to mean something are counted).
    pub fn note_read(&self, tokens: usize, secs: f64) {
        if tokens >= 64 && secs > 0.05 {
            let v = tokens as f64 / secs;
            self.read_tps.set(if self.read_tps.get() > 0.0 { 0.5 * self.read_tps.get() + 0.5 * v } else { v });
        }
    }

    fn note_load(&self, bytes: u64, secs: f64) {
        if secs > 0.0 {
            let v = bytes as f64 / secs;
            self.load_bps.set(if self.load_bps.get() > 0.0 { 0.5 * self.load_bps.get() + 0.5 * v } else { v });
        }
    }

    /// (tokens a second read, bytes a second loaded) as measured so far; 0 = not yet.
    pub fn rates(&self) -> (f64, f64) {
        (self.read_tps.get(), self.load_bps.get())
    }

    /// Tokens between resume points of a long read: `every_s` of reading at the measured speed, in whole thousands, at least
    /// 2,048. `None`: resume points are off, or no reading speed has been measured yet.
    pub fn resume_step(&self) -> Option<usize> {
        if self.every_s <= 0.0 || self.read_tps.get() <= 0.0 {
            return None;
        }
        Some((((self.every_s * self.read_tps.get()) as usize) / 1024 * 1024).max(2048))
    }

    /// Open a found file, check that it is ours and that its tokens are the start of `prompt`, and hand the state part to `load`
    /// (the decoder). `None`: the file is not usable (it is then left alone, or removed when it is damaged).
    pub fn load<C>(&self, f: &Found, prompt: &[u32], load: impl FnOnce(&mut dyn Read, &[u32]) -> Option<C>) -> Option<(C, f64)> {
        let t = Instant::now();
        let res = (|| -> io::Result<Option<C>> {
            let mut r = BufReader::with_capacity(1 << 20, fs::File::open(&f.path)?);
            let bad = |m: &str| io::Error::new(io::ErrorKind::InvalidData, m.to_string());
            let mut magic = [0u8; 8];
            r.read_exact(&mut magic)?;
            if &magic != MAGIC {
                return Err(bad("not a saved read"));
            }
            let mut b4 = [0u8; 4];
            let mut b8 = [0u8; 8];
            r.read_exact(&mut b4)?;
            let il = u32::from_le_bytes(b4) as usize;
            if il > 4096 {
                return Err(bad("identity too long"));
            }
            let mut id = vec![0u8; il];
            r.read_exact(&mut id)?;
            if id != self.identity.as_bytes() {
                return Ok(None); // another model's file under the same hash: not ours
            }
            r.read_exact(&mut b8)?;
            let n = u64::from_le_bytes(b8) as usize;
            if n != f.n || n > prompt.len() {
                return Err(bad("token count does not match the file name"));
            }
            let mut tb = vec![0u8; n * 4];
            r.read_exact(&mut tb)?;
            if tb.chunks_exact(4).zip(prompt).any(|(c, &p)| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) != p) {
                return Ok(None); // same hash, other tokens
            }
            Ok(load(&mut r, &prompt[..n]))
        })();
        match res {
            Ok(Some(c)) => {
                let s = t.elapsed().as_secs_f64();
                self.note_load(f.bytes, s);
                // last use = now: the files used longest ago are the first to go
                let _ = fs::File::options().append(true).open(&f.path).and_then(|fh| fh.set_modified(SystemTime::now()));
                Some((c, s))
            }
            Ok(None) => None,
            Err(e) => {
                eprintln!("lemonade-burn-server: saved read {} is damaged ({e}); removed", f.path.display());
                let _ = fs::remove_file(&f.path);
                None
            }
        }
    }

    /// Write the state of `tokens`; `write` (the decoder) writes the state part and says whether it could. Returns the file and
    /// its size, or `None` when the state is already saved or the decoder cannot write it. The folder is trimmed afterwards.
    pub fn save(&self, tokens: &[u32], write: impl FnOnce(&mut dyn Write, &str) -> io::Result<bool>) -> io::Result<Option<(PathBuf, u64)>> {
        let name = self.name(tokens.len(), fnv_tokens(FNV0, tokens));
        let path = self.dir.join(&name);
        if path.is_file() {
            let _ = fs::File::options().append(true).open(&path).and_then(|fh| fh.set_modified(SystemTime::now()));
            return Ok(None);
        }
        let tmp = self.dir.join(format!(".{name}.tmp.{}", std::process::id()));
        let res = (|| -> io::Result<Option<u64>> {
            let fh = fs::File::create(&tmp)?;
            let mut w = CountWrite { w: BufWriter::with_capacity(1 << 20, fh), n: 0 };
            w.write_all(MAGIC)?;
            w.write_all(&(self.identity.len() as u32).to_le_bytes())?;
            w.write_all(self.identity.as_bytes())?;
            w.write_all(&(tokens.len() as u64).to_le_bytes())?;
            for t in tokens {
                w.write_all(&t.to_le_bytes())?;
            }
            if !write(&mut w, self.enc_for(tokens.len()))? {
                return Ok(None);
            }
            w.flush()?;
            let written = w.n;
            let fh = w.w.into_inner().map_err(|e| e.into_error())?;
            fh.sync_all()?;
            let on_disk = fs::metadata(&tmp)?.len();
            if on_disk != written {
                return Err(io::Error::other(format!("wrote {written} bytes, the file has {on_disk}")));
            }
            Ok(Some(written))
        })();
        match res {
            Ok(Some(bytes)) => {
                fs::rename(&tmp, &path)?;
                self.trim(Some(&path));
                Ok(Some((path, bytes)))
            }
            Ok(None) => {
                let _ = fs::remove_file(&tmp);
                Ok(None)
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp);
                Err(e)
            }
        }
    }

    /// Remove a saved read of exactly these tokens (a resume point that a later, longer state replaced).
    pub fn remove(&self, tokens: &[u32]) {
        let _ = fs::remove_file(self.dir.join(self.name(tokens.len(), fnv_tokens(FNV0, tokens))));
    }

    /// Keep the folder under its size: the files used longest ago go first, never `keep`. Temporary files older than an hour
    /// (a writer that died) go too. Counts every identity's files: the folder is one budget.
    pub fn trim(&self, keep: Option<&Path>) {
        let Ok(rd) = fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
        for e in rd.flatten() {
            let p = e.path();
            let Ok(md) = e.metadata() else { continue };
            let name = e.file_name().to_string_lossy().into_owned();
            let mt = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
            if name.starts_with('.') && name.contains(".tmp.") {
                if mt.elapsed().map(|d| d > Duration::from_secs(3600)).unwrap_or(false) {
                    let _ = fs::remove_file(&p);
                }
                continue;
            }
            if p.extension().and_then(|x| x.to_str()) == Some(EXT) {
                files.push((mt, md.len(), p));
            }
        }
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        files.sort();
        for (_, bytes, p) in files {
            if total <= self.max_bytes {
                break;
            }
            if Some(p.as_path()) == keep {
                continue;
            }
            if fs::remove_file(&p).is_ok() {
                total -= bytes;
            }
        }
    }

    /// The longest start `prompt` shares with the tokens of any saved read of this identity (the `look` most recently used are
    /// read): where two prompts part is where a state is worth keeping, because the next prompt will probably part there too.
    pub fn longest_shared_start(&self, prompt: &[u32], look: usize) -> usize {
        let mut es = self.entries();
        es.sort_by_key(|e| std::cmp::Reverse(e.4));
        let mut best = 0usize;
        for (n, _, path, _, _) in es.into_iter().take(look) {
            if n <= best {
                continue; // cannot share more than its own length
            }
            let Ok(toks) = self.read_tokens(&path, n.min(prompt.len())) else { continue };
            let c = toks.iter().zip(prompt).take_while(|(a, b)| a == b).count();
            best = best.max(c);
        }
        best
    }

    /// The first `upto` tokens recorded in a saved read (empty when it is another identity's file).
    fn read_tokens(&self, path: &Path, upto: usize) -> io::Result<Vec<u32>> {
        let mut r = BufReader::new(fs::File::open(path)?);
        let mut head = [0u8; 12];
        r.read_exact(&mut head)?;
        if &head[..8] != MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "not a saved read"));
        }
        let il = u32::from_le_bytes([head[8], head[9], head[10], head[11]]) as usize;
        let mut id = vec![0u8; il.min(4096)];
        r.read_exact(&mut id)?;
        if id != self.identity.as_bytes() {
            return Ok(Vec::new());
        }
        let mut b8 = [0u8; 8];
        r.read_exact(&mut b8)?;
        let n = (u64::from_le_bytes(b8) as usize).min(upto);
        let mut tb = vec![0u8; n * 4];
        r.read_exact(&mut tb)?;
        Ok(tb.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

struct CountWrite<W: Write> {
    w: W,
    n: u64,
}

impl<W: Write> Write for CountWrite<W> {
    fn write(&mut self, b: &[u8]) -> io::Result<usize> {
        let k = self.w.write(b)?;
        self.n += k as u64;
        Ok(k)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.w.flush()
    }
}

/// Where a prompt's read stops to keep a state, ascending, each inside `(have, len)`: resume points every `step` tokens
/// (`None`: none; none within half a step of the end, where the final state follows anyway), the point where this prompt parts from one seen before (`shared`, when reaching it
/// takes at least `min` tokens of reading and it lies before the last stop; what follows it may be short: a question after a
/// document usually is), and `cut` (the prompt's end less its tail; `None` when the unread part is too short for one).
/// Each entry says whether it is a resume point only (dropped once the read is done).
pub fn stops(have: usize, len: usize, cut: Option<usize>, shared: usize, step: Option<usize>, min: usize) -> Vec<(usize, bool)> {
    let last = cut.unwrap_or(len.saturating_sub(1));
    let mut out: Vec<(usize, bool)> = Vec::new();
    if let Some(step) = step.filter(|s| *s > 0) {
        let mut p = (have / step + 1) * step;
        while p + step / 2 < last {
            out.push((p, true));
            p += step;
        }
    }
    if shared >= have + min && shared < last {
        out.retain(|(p, _)| p.abs_diff(shared) >= min);
        out.push((shared, false));
    }
    if let Some(c) = cut.filter(|c| *c > have) {
        out.retain(|(p, _)| *p < c);
        out.push((c, false));
    }
    out.sort();
    out.dedup_by_key(|e| e.0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(tag: &str, max_bytes: u64) -> Store {
        let dir = std::env::temp_dir().join(format!("lbsr-test-{}-{tag}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Store::new(dir, "model-a|v1".into(), 4, "auto".into(), max_bytes, 0.0).unwrap()
    }

    fn put(s: &Store, toks: &[u32], payload: &[u8]) -> Option<(PathBuf, u64)> {
        s.save(toks, |w, _| w.write_all(payload).map(|_| true)).unwrap()
    }

    fn get(s: &Store, f: &Found, prompt: &[u32]) -> Option<Vec<u8>> {
        s.load(f, prompt, |r, toks| {
            assert_eq!(toks.len(), f.n);
            let mut v = Vec::new();
            r.read_to_end(&mut v).ok().map(|_| v)
        })
        .map(|x| x.0)
    }

    #[test]
    fn the_longest_saved_start_is_found_and_its_state_comes_back() {
        let s = store("find", u64::MAX);
        let p: Vec<u32> = (0..100).collect();
        put(&s, &p[..10], b"ten").unwrap();
        put(&s, &p[..40], b"forty").unwrap();
        let mut other = p[..60].to_vec();
        other[55] = 9999; // same length class, other tokens
        put(&s, &other, b"other").unwrap();
        let f = s.find(&p, 0).unwrap();
        assert_eq!(f.n, 40);
        assert_eq!(get(&s, &f, &p).unwrap(), b"forty");
        // memory already holds 40: nothing longer on disk
        assert!(s.find(&p, 40).is_none());
        // a prompt that IS a saved state still needs one token to run: the next shorter one is used
        assert_eq!(s.find(&p[..40], 0).unwrap().n, 10);
        // already saved: nothing written twice
        assert!(put(&s, &p[..40], b"again").is_none());
        assert!(s.has(&p[..40]) && !s.has(&p[..41]));
    }

    #[test]
    fn another_models_file_and_a_damaged_file_are_not_used() {
        let s = store("ident", u64::MAX);
        let p: Vec<u32> = (0..50).collect();
        let (path, _) = put(&s, &p[..20], b"state").unwrap();
        // the same folder seen by another model: other identity, other file names
        let other = Store::new(s.dir.clone(), "model-b|v1".into(), 4, "auto".into(), u64::MAX, 0.0).unwrap();
        assert!(other.find(&p, 0).is_none());
        // a file whose name matches but whose identity inside does not (a hash collision, or a renamed file)
        let forged = other.dir.join(other.name(20, fnv_tokens(FNV0, &p[..20])));
        fs::copy(&path, &forged).unwrap();
        let f = other.find(&p, 0).unwrap();
        assert!(get(&other, &f, &p).is_none());
        assert!(forged.is_file(), "not ours is left alone");
        // cut short: removed, not used
        let bytes = fs::read(&path).unwrap();
        fs::write(&path, &bytes[..30]).unwrap();
        let f = s.find(&p, 0).unwrap();
        assert!(get(&s, &f, &p).is_none());
        assert!(!path.exists());
    }

    #[test]
    fn same_name_other_tokens_is_refused() {
        let s = store("tokens", u64::MAX);
        let p: Vec<u32> = (0..30).collect();
        let (path, _) = put(&s, &p[..12], b"state").unwrap();
        let mut q = p.clone();
        q[3] = 777;
        // pretend the hashes collided: the file sits under the name the other prompt would look for
        let fake = s.dir.join(s.name(12, fnv_tokens(FNV0, &q[..12])));
        fs::rename(&path, &fake).unwrap();
        let f = s.find(&q, 0).unwrap();
        assert!(get(&s, &f, &q).is_none());
    }

    #[test]
    fn the_folder_stays_under_its_size_and_the_oldest_go_first() {
        let s = store("trim", 0); // header 8 + 4 + 10 + 8 + 4n bytes, plus the payload
        let p: Vec<u32> = (0..64).collect();
        let big = vec![7u8; 1000];
        let s = Store { max_bytes: 2500, ..s };
        let (a, _) = put(&s, &p[..8], &big).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let (b, _) = put(&s, &p[..16], &big).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        // using the first one makes the second the oldest
        let f = s.find(&p[..9], 0).unwrap();
        assert_eq!(f.n, 8);
        get(&s, &f, &p).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let (c, _) = put(&s, &p[..24], &big).unwrap();
        assert!(a.exists() && c.exists() && !b.exists());
    }

    #[test]
    fn loading_must_beat_reading() {
        let s = store("worth", u64::MAX);
        assert!(!s.worth_loading(3, 10), "under the minimum");
        assert!(s.worth_loading(1000, 1 << 30), "nothing measured yet: load");
        s.note_read(1000, 20.0); // 50 tokens a second
        assert!(s.worth_loading(1000, 1 << 30), "loading speed not measured yet: load");
        s.note_load(100_000_000, 1.0); // 100 MB a second
        assert!(s.worth_loading(2000, 150_000_000), "1.5 s to load against 40 s to read");
        assert!(!s.worth_loading(50, 150_000_000), "1.5 s to load against 1 s to read");
        assert_eq!(s.rates(), (50.0, 100_000_000.0));
        // 120 s of reading at 50 tokens a second = 6,000 tokens, in whole thousands of 1,024
        let s = Store { every_s: 120.0, ..s };
        assert_eq!(s.resume_step(), Some(5120));
    }

    #[test]
    fn the_shared_start_with_a_saved_read_is_found() {
        let s = store("shared", u64::MAX);
        let doc: Vec<u32> = (1000..1300).collect();
        let q1: Vec<u32> = doc.iter().cloned().chain(5000..5040).collect();
        let q2: Vec<u32> = doc.iter().cloned().chain(6000..6025).collect();
        put(&s, &q1[..330], b"x").unwrap();
        assert_eq!(s.longest_shared_start(&q2, 8), 300);
        assert_eq!(s.longest_shared_start(&[1, 2, 3], 8), 0);
    }

    #[test]
    fn stops_of_a_read() {
        // 20,000 tokens, nothing held, tail cut at 19,968, a prompt seen before parted at 6,000, resume points every 4,096
        assert_eq!(stops(0, 20000, Some(19968), 6000, Some(4096), 256), [(4096, true), (6000, false), (8192, true), (12288, true), (16384, true), (19968, false)]);
        // no resume point within half a step of the end: 8,192 is 1,776 tokens before the cut, the final state follows anyway
        assert_eq!(stops(0, 10000, Some(9968), 6000, Some(4096), 256), [(4096, true), (6000, false), (9968, false)]);
        assert_eq!(stops(0, 9000, Some(8968), 0, Some(4096), 256), [(4096, true), (8968, false)]);
        // a resume point next to the shared point is dropped
        assert_eq!(stops(0, 20000, Some(19968), 4000, Some(4096), 256), [(4000, false), (8192, true), (12288, true), (16384, true), (19968, false)]);
        // a read that goes on from 5,000 tokens already held: the next resume point is the next multiple of the step
        assert_eq!(stops(5000, 20000, Some(19968), 0, Some(4096), 256), [(8192, true), (12288, true), (16384, true), (19968, false)]);
        // already held up to 6,000: the shared point is behind us
        assert_eq!(stops(6000, 10000, Some(9968), 6000, None, 256), [(9968, false)]);
        // a shared point too close to what is held is not worth a stop
        assert_eq!(stops(5900, 10000, Some(9968), 6000, None, 256), [(9968, false)]);
        // a document of 6,000 tokens and a question of 100: the state at 6,000 is the one the next question can start from
        // (the state at the cut holds part of this question), so the read stops there although little follows
        assert_eq!(stops(0, 6100, Some(6068), 6000, None, 256), [(6000, false), (6068, false)]);
        // the shared point at or past the cut: the cut state already serves
        assert_eq!(stops(0, 6100, Some(6068), 6068, None, 256), [(6068, false)]);
        assert_eq!(stops(0, 6100, Some(6068), 6090, None, 256), [(6068, false)]);
        // short unread part: no cut, no stops
        assert!(stops(90, 100, None, 0, Some(4096), 256).is_empty());
    }
}
