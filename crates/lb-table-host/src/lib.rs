//! Wire format and client of the table host.
//!
//! On connect the host sends `MAGIC, rows, row_bytes` (three u64, little endian). A request is a u32 count and that many u64 row
//! numbers; the answer is the rows' bytes in the order asked. A count over [`MAX_ROWS`] or a row outside the table closes the connection.

use anyhow::{bail, Context, Result};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::time::Duration;

pub const MAGIC: u64 = 0x3130_6c62_6174_626c; // "lbtabl01"
/// Rows in one request (a batch of 256 tokens asks for 4096).
pub const MAX_ROWS: usize = 16384;

pub struct TableClient {
    s: TcpStream,
    rows: usize,
    row_bytes: usize,
    req: Vec<u8>,
}

impl TableClient {
    /// Connect to `host:port` (an optional `tcp:` in front) and check the shape of the table there.
    pub fn connect(addr: &str, rows: usize, row_bytes: usize) -> Result<Self> {
        let addr = addr.strip_prefix("tcp:").unwrap_or(addr);
        let mut s = TcpStream::connect(addr).with_context(|| format!("table host {addr}"))?;
        s.set_nodelay(true)?;
        // A card that hangs must not hang the engine with it.
        s.set_read_timeout(Some(Duration::from_secs(10)))?;
        s.set_write_timeout(Some(Duration::from_secs(10)))?;
        let mut h = [0u8; 24];
        s.read_exact(&mut h)?;
        let u = |i: usize| u64::from_le_bytes(h[i * 8..i * 8 + 8].try_into().unwrap());
        if u(0) != MAGIC {
            bail!("{addr} is not a table host");
        }
        if (u(1) as usize, u(2) as usize) != (rows, row_bytes) {
            bail!("the table at {addr} has {} rows of {} bytes, the model needs {rows} of {row_bytes}", u(1), u(2));
        }
        Ok(Self { s, rows, row_bytes, req: Vec::new() })
    }

    /// The bytes of `want`, one row after the other, into `out`.
    pub fn fetch(&mut self, want: &[usize], out: &mut Vec<u8>) -> Result<()> {
        out.resize(want.len() * self.row_bytes, 0);
        for (rows, dst) in want.chunks(MAX_ROWS).zip(out.chunks_mut(MAX_ROWS * self.row_bytes)) {
            self.req.clear();
            self.req.extend_from_slice(&(rows.len() as u32).to_le_bytes());
            for &r in rows {
                if r >= self.rows {
                    bail!("row {r} of {}", self.rows);
                }
                self.req.extend_from_slice(&(r as u64).to_le_bytes());
            }
            self.s.write_all(&self.req)?;
            self.s.read_exact(dst)?;
        }
        Ok(())
    }
}
