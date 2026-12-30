//! Memory that several processes of one machine use together, without a file on a disk and without anybody who has to clean up.
//!
//! The memory is a `memfd`: it lives as long as one process has it open and is gone with the last one, also after a crash. The others find it
//! through a small text file (the door): a line a process, `pid descriptor token`, and the memory is `/proc/PID/fd/DESCRIPTOR`. Who comes
//! holds the door's lock until the memory is filled, so a second engine that starts at the same moment waits for the first one's copy
//! instead of making its own. A line whose process is gone, or whose memory does not begin with the line's token, is dropped.

use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

/// Bytes before the first arena: the token and what the memory holds.
pub const HEAD: usize = 2 << 20;
const MAGIC: &[u8; 8] = b"lbshare1";

/// A stretch of the shared memory.
pub struct Part {
    pub file: Arc<File>,
    pub at: usize,
    /// this process made the memory and may write
    pub mine: bool,
}

pub struct Door {
    list: File,
    /// lines of the others that still have the memory
    lines: Vec<String>,
    pub memory: Arc<File>,
    pub mine: bool,
    /// processes (or other users in this one) that have it
    pub others: usize,
    head: Vec<u8>,
    token: String,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

impl Door {
    /// `said`: what the memory holds and how; `len`: its bytes. Waits while another process is filling it.
    pub fn open(path: &Path, said: &[u8], len: usize) -> Result<Self, String> {
        let bad = |what: &str, e: std::io::Error| format!("shared memory, {what} {}: {e}", path.display());
        let mut list = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(path).map_err(|e| bad("the file", e))?;
        // SAFETY: a lock on our own descriptor; it goes when the file is closed
        while unsafe { libc::flock(list.as_raw_fd(), libc::LOCK_EX) } != 0 {
            let e = std::io::Error::last_os_error();
            if e.kind() != std::io::ErrorKind::Interrupted {
                return Err(bad("the lock of", e));
            }
        }
        let mut text = String::new();
        list.read_to_string(&mut text).map_err(|e| bad("reading", e))?;
        let says: [u8; 32] = Sha256::digest(said).into();
        let (mut lines, mut found, mut other_model) = (Vec::new(), None, false);
        for line in text.lines() {
            let f: Vec<&str> = line.split_whitespace().collect();
            let [pid, fd, token] = f[..] else { continue };
            if pid.parse::<u32>().is_err() || fd.parse::<u32>().is_err() {
                continue;
            }
            let Ok(m) = File::open(format!("/proc/{pid}/fd/{fd}")) else { continue };
            let mut head = [0u8; 56];
            // a number can have been given to another process or file since: the token says that it is this memory
            if m.read_exact_at(&mut head, 0).is_err() || &head[..8] != MAGIC || hex(&head[8..24]) != token {
                continue;
            }
            if head[24..] != says || m.metadata().map_or(true, |d| d.len() != len as u64) {
                other_model = true;
                continue;
            }
            lines.push(line.to_string());
            found.get_or_insert((m, token.to_string()));
        }
        if other_model {
            return Err(format!("shared memory {}: a running engine has other experts under this name (another model, another draft file or other processors)", path.display()));
        }
        let others = lines.len();
        if let Some((m, token)) = found {
            return Ok(Door { list, lines, memory: Arc::new(m), mine: false, others, head: Vec::new(), token });
        }
        // SAFETY: a new descriptor that nobody else owns
        let memory = unsafe {
            let fd = libc::memfd_create(c"lb-experts".as_ptr(), libc::MFD_CLOEXEC);
            if fd < 0 {
                return Err(bad("memory for", std::io::Error::last_os_error()));
            }
            File::from_raw_fd(fd)
        };
        memory.set_len(len as u64).map_err(|e| bad("memory for", e))?;
        let mut token = [0u8; 16];
        File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut token)).map_err(|e| bad("a token for", e))?;
        let head = [&MAGIC[..], &token[..], &says[..]].concat();
        Ok(Door { list, lines, memory: Arc::new(memory), mine: true, others, head, token: hex(&token) })
    }

    /// The memory is filled: say where it is, and let the next one in (when this value goes).
    pub fn ready(&mut self) -> Result<(), String> {
        let bad = |e: std::io::Error| format!("shared memory: {e}");
        if self.mine {
            self.memory.write_all_at(&self.head, 0).map_err(bad)?;
        }
        self.lines.push(format!("{} {} {}", std::process::id(), self.memory.as_raw_fd(), self.token));
        self.list.set_len(0).and_then(|()| self.list.seek(SeekFrom::Start(0))).map_err(bad)?;
        self.list.write_all((self.lines.join("\n") + "\n").as_bytes()).map_err(bad)
    }
}
