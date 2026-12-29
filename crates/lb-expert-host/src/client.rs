//! The trunk's end of one host connection: hello, then `Run` requests. Sending and receiving
//! are separate calls so a trunk can send to several hosts, do its own work, and then collect.

use crate::placement::Wait;
use crate::transport::{self, Conn};
use crate::wire::{self, HostInfo, Kind, RunReply};
use std::collections::VecDeque;
use std::io;
use std::time::{Duration, Instant};

pub struct HostClient {
    conn: Box<dyn Conn>,
    seq: u64,
    /// requests sent and not answered yet, in order: the host answers in that order
    under_way: VecDeque<u64>,
    pub info: HostInfo,
    out: Vec<u8>,
    buf: Vec<u8>,
}

fn invalid(e: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e.to_string())
}

impl HostClient {
    /// Connect and say hello. `timeout` bounds the connect and the hello reply.
    pub fn connect(addr: &str, wait: Wait, timeout: Duration) -> io::Result<Self> {
        let mut conn = transport::connect(addr, wait, timeout)?;
        let (mut out, mut buf) = (Vec::new(), Vec::new());
        wire::encode_simple(&mut out, Kind::Hello, 0);
        conn.send(&out)?;
        conn.recv(&mut buf, Some(Instant::now() + timeout))?;
        let info = match wire::peek(&buf).map_err(invalid)? {
            (Kind::HelloOk, _) => wire::decode_hello_ok(&buf).map_err(invalid)?,
            (Kind::Error, _) => return Err(invalid(wire::decode_error(&buf))),
            (k, _) => return Err(invalid(format!("{k:?} in reply to Hello"))),
        };
        Ok(Self { conn, seq: 0, under_way: VecDeque::new(), info, out, buf })
    }

    pub fn transport(&self) -> &'static str {
        self.conn.kind()
    }

    /// Ask the host again what it holds (after a placement reload).
    pub fn refresh(&mut self, timeout: Duration) -> io::Result<()> {
        self.seq += 1;
        wire::encode_simple(&mut self.out, Kind::Hello, self.seq);
        self.conn.send(&self.out)?;
        self.conn.recv(&mut self.buf, Some(Instant::now() + timeout))?;
        match wire::peek(&self.buf).map_err(invalid)? {
            (Kind::HelloOk, s) if s == self.seq => {
                self.info = wire::decode_hello_ok(&self.buf).map_err(invalid)?;
                Ok(())
            }
            (k, s) => Err(invalid(format!("{k:?} seq {s} in reply to Hello seq {}", self.seq))),
        }
    }

    /// Send a `Run`; the reply is collected with [`HostClient::recv_run`]. Several may be sent before the first reply is read.
    pub fn send_run(&mut self, layer: u16, ids: &[u16], groups: &[&[u32]], x: &[f32], m: usize, d: usize) -> io::Result<()> {
        self.seq += 1;
        wire::encode_run(&mut self.out, self.seq, layer, ids, groups, x, m, d);
        self.under_way.push_back(self.seq);
        self.conn.send(&self.out)
    }

    /// The next frame, which has to be the answer to the oldest request that has none.
    fn answer(&mut self, deadline: Option<Instant>) -> io::Result<()> {
        let want = self.under_way.pop_front().ok_or_else(|| invalid("no request is waiting for an answer"))?;
        self.conn.recv(&mut self.buf, deadline)?;
        let (_, seq) = wire::peek(&self.buf).map_err(invalid)?;
        if seq != want {
            return Err(invalid(format!("reply seq {seq}, expected {want}")));
        }
        Ok(())
    }

    /// The reply to the oldest `send_run` that has none yet. `TimedOut` when `deadline` passes: the connection is
    /// then unusable and must be dropped.
    pub fn recv_run(&mut self, deadline: Option<Instant>) -> io::Result<RunReply> {
        self.answer(deadline)?;
        wire::decode_run_reply(&self.buf).map_err(invalid)
    }

    /// The weights of `ids`, one expert after the other as the file has them; they stay valid until the next call.
    pub fn bytes(&mut self, layer: u16, ids: &[u16], deadline: Option<Instant>) -> io::Result<&[u8]> {
        self.seq += 1;
        wire::encode_bytes(&mut self.out, self.seq, layer, ids);
        self.under_way.push_back(self.seq);
        self.conn.send(&self.out)?;
        self.answer(deadline)?;
        wire::check_bytes_reply(&self.buf).map_err(invalid)?;
        Ok(&self.buf[wire::BYTES_AT..])
    }

    /// One request, one reply.
    pub fn run(&mut self, layer: u16, ids: &[u16], groups: &[&[u32]], x: &[f32], m: usize, d: usize, deadline: Option<Instant>) -> io::Result<RunReply> {
        self.send_run(layer, ids, groups, x, m, d)?;
        self.recv_run(deadline)
    }
}
