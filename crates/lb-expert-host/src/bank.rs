//! Experts in this machine's memory, every expert shared out over its processors (sockets): each socket keeps its share in the memory
//! beside it and computes it with its own threads.
//!
//! An expert is computed in the time its bytes take to come out of memory (3.34 MB for a `nemochonk` one), so what counts is that
//! the bytes come from the near memory of whoever multiplies them, and from all of the machine's memory channels at once. The same idea
//! serves the ternary models (`lb_ternary::numa`); here the threads spin between two layers of a token ([`crate::spin`]) instead of
//! sleeping, because an expert takes less time than waking a thread.
//!
//! An expert is cut by its hidden units, not by the rows of its two products: a piece is 128 units, their rows of `up` and their columns
//! of `down`, one behind the other in memory. Whoever takes a piece makes 128 hidden values and uses them himself; what the pieces give is
//! added up at the end. Cut by rows, every thread had to read all 4096 hidden values that the others had just written, all at the same
//! moment: on two Gold 6148 one expert took 244 us with 8 threads and 500 to 970 with 24, nine tenths of it waiting for those lines; cut
//! by hidden units 160 and 97 (c4, 2026-12-29).
//!
//! * [`Bank::new`] makes room; [`Bank::fill`] copies experts in, each socket's pieces into memory bound to that socket.
//! * [`Bank::run`] computes experts, several at once for different inputs. An expert the bank does not hold can be given as bytes that lie
//!   somewhere else (the mapped file, or what was just read from a disk), in the file's order: every thread takes pieces of it.
//!
//! Two kinds of expert: `down(relu_sqr(up x))` and `down(silu(gate x) * up x)`. Exact f32; any weight type `lb-gguf` can read
//! (vector code for Q8_0 and MXFP4 in `lb_gguf::kern`, for the K-quants in `lb_gguf::kernels_k`). The same inputs give the same bits
//! whatever the number of threads: the pieces are added in a fixed order.
//!
//! In a block of a text several tokens want the same expert. Its rows then come out of memory and are unpacked once for up to 32 of them
//! (`kern::rows_mul_at`): what an expert costs is mostly that, not the multiplying.

use crate::shared;
use crate::spin::SpinPool;
use lb_gguf::kern::{self, Rows, Simd};
use lb_gguf::kernels_k::{dot_row, k_level, ActF32};
use lb_gguf::{GgmlType, QuantMat};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What stands between the two products of an expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    /// `silu(gate x) * up x`
    SwiGlu,
    /// `relu(limit * tanh(up x / limit))^2`; no clamp when the limit is 0
    ReluSqr(f32),
}

/// One matrix of one expert.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mat {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
}

impl Mat {
    fn row_bytes(&self) -> usize {
        self.ty.row_bytes(self.cols).expect("whole blocks")
    }
    pub fn bytes(&self) -> usize {
        self.rows * self.row_bytes()
    }
}

/// The experts of a model: all of one shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    /// only with [`Act::SwiGlu`]
    pub gate: Option<Mat>,
    pub up: Mat,
    pub down: Mat,
    pub act: Act,
}

impl Shape {
    /// Bytes of one expert.
    pub fn bytes(&self) -> usize {
        self.gate.map_or(0, |g| g.bytes()) + self.up.bytes() + self.down.bytes()
    }
    pub(crate) fn check(&self) -> Result<(), String> {
        let ok = self.up.rows == self.down.cols && self.gate.map_or(true, |g| g.rows == self.up.rows && g.cols == self.up.cols) && (self.gate.is_some() == (self.act == Act::SwiGlu));
        ok.then_some(()).ok_or_else(|| format!("not an expert: {self:?}"))
    }
}

/// An expert's bytes: gate (empty without one), up, down.
pub type Parts<'a> = [&'a [u8]; 3];

/// One expert to compute.
pub struct Job<'a> {
    /// the expert, as it was named in [`Bank::fill`]
    pub key: (u16, u16),
    pub x: &'a [f32],
    /// where its bytes lie when the bank does not hold it
    pub bytes: Option<Parts<'a>>,
}

/// The sockets this process may use: (node number, its processors, one a core first).
pub fn sockets() -> Vec<(usize, Vec<usize>)> {
    let list = |p: String| -> Vec<usize> {
        std::fs::read_to_string(p)
            .unwrap_or_default()
            .trim()
            .split(',')
            .filter(|s| !s.is_empty())
            .flat_map(|s| match s.split_once('-') {
                Some((a, b)) => a.parse::<usize>().unwrap_or(0)..b.parse::<usize>().map_or(0, |b| b + 1),
                None => s.parse::<usize>().map_or(0..0, |a| a..a + 1),
            })
            .collect()
    };
    // SAFETY: plain system call on a set that lives here
    let allowed: Vec<bool> = unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            vec![true; libc::CPU_SETSIZE as usize]
        } else {
            (0..libc::CPU_SETSIZE as usize).map(|c| libc::CPU_ISSET(c, &set)).collect()
        }
    };
    let mut out = Vec::new();
    for n in list("/sys/devices/system/node/online".into()) {
        let cpus: Vec<usize> = list(format!("/sys/devices/system/node/node{n}/cpulist")).into_iter().filter(|&c| allowed.get(c).copied().unwrap_or(false)).collect();
        if cpus.is_empty() {
            continue;
        }
        // the first thread of every core, then the second ones
        let first = |c: usize| list(format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list")).first().map_or(true, |&f| f == c);
        let (mut a, b): (Vec<usize>, Vec<usize>) = cpus.into_iter().partition(|&c| first(c));
        a.extend(b);
        out.push((n, a));
    }
    if out.is_empty() {
        out.push((0, (0..std::thread::available_parallelism().map_or(1, |n| n.get())).collect()));
    }
    out
}

/// Memory of one node, whole pages, zero until written.
pub(crate) struct Arena {
    pub(crate) ptr: *mut u8,
    len: usize,
    /// the memory several processes share, kept open while this one uses it
    _file: Option<std::sync::Arc<std::fs::File>>,
}
// SAFETY: written only by `fill` (disjoint places, `&mut self`), read afterwards
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    /// `node`: bind the pages to this node; `None`: wherever the system puts them (a machine with one node, a test).
    pub(crate) fn new(len: usize, node: Option<usize>, shared: Option<&shared::Part>) -> Result<Self, String> {
        let len = whole(len);
        // SAFETY: a fresh mapping, given back in `drop`; of shared memory only the process that made it writes, before others know of it
        unsafe {
            let p = match shared {
                None => libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0),
                Some(s) => libc::mmap(std::ptr::null_mut(), len, if s.mine { libc::PROT_READ | libc::PROT_WRITE } else { libc::PROT_READ }, libc::MAP_SHARED | libc::MAP_NORESERVE, std::os::fd::AsRawFd::as_raw_fd(&*s.file), s.at as libc::off_t),
            };
            if p == libc::MAP_FAILED {
                return Err(format!("{} MB of memory: {}", len >> 20, std::io::Error::last_os_error()));
            }
            if let Some(n) = node.filter(|_| shared.map_or(true, |s| s.mine)) {
                // MPOL_BIND = 2: these pages come from this node, also when file pages have to leave it first
                let mask = [1u64 << n, 0u64];
                if libc::syscall(libc::SYS_mbind, p, len, 2, mask.as_ptr(), 128usize, 0) != 0 {
                    eprintln!("lb-expert-host bank: memory of node {n} could not be asked for ({}): pages go where the system puts them", std::io::Error::last_os_error());
                }
            }
            // rows are read from one end to the other: large pages spare the look-ups, and the prefetchers stop at every small one
            libc::madvise(p, len, libc::MADV_HUGEPAGE);
            Ok(Arena { ptr: p as *mut u8, len, _file: shared.map(|s| s.file.clone()) })
        }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        // SAFETY: the mapping made in `new`
        unsafe { libc::munmap(self.ptr as *mut libc::c_void, self.len) };
    }
}

/// Whole large pages.
fn whole(len: usize) -> usize {
    len.max(1).next_multiple_of(2 << 20)
}

/// A socket's share of every expert: pieces `from .. to`.
struct Share {
    node: usize,
    from: usize,
    to: usize,
    /// bytes from one expert to the next
    stride: usize,
    mem: Arena,
}

/// Some hidden units of one expert: their rows of `gate` and `up`, their columns of `down`.
struct Piece {
    first: usize,
    gate: Option<Rows>,
    up: Rows,
    down: Rows,
}

pub struct Bank {
    shape: Shape,
    /// hidden units of a piece (the last one may have fewer), and pieces of an expert
    units: usize,
    pieces: usize,
    /// bytes from one piece of an expert to the next
    piece_stride: usize,
    shares: Vec<Share>,
    /// processor number -> index into `shares`
    share_of: Vec<u8>,
    slots: HashMap<(u16, u16), u32>,
    cap: usize,
    pool: Arc<SpinPool>,
    simd: Simd,
    /// what every piece of the visit gave
    sums: Mutex<Vec<f32>>,
}

/// Bytes of weights a thread takes at a time (128 hidden units of a `nemochonk` expert, 17 microseconds of work). One expert with 24 threads
/// on two Gold 6148: 172 us with 32 KB, 130 with 64, 97 with 110, 123 with 220 (c4, 2026-12-29).
const BITE: usize = 110 << 10;
/// The most hidden units of a piece.
const MOST: usize = 512;

/// Inputs that meet an expert's unpacked rows in one task.
const TOGETHER: usize = 32;
/// From so many jobs on (a block of a text), a task takes [`RUN`] pieces.
const MANY: usize = 64;
const RUN: usize = 4;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([f32; 16]);
thread_local!(static WORK: std::cell::RefCell<Vec<Line>> = const { std::cell::RefCell::new(Vec::new()) });

struct Out(*mut f32);
// SAFETY: every value is written by exactly one task
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// `outs[t][r] = row r of m . xs[t]` for any type. `a` = the same inputs, prepared for the K-quant rows (one at a time).
unsafe fn rows(s: Simd, m: &Rows, xs: &[*const f32], a: &[&ActF32<'_>], outs: &[*mut f32]) {
    if matches!(m.ty, GgmlType::Q8_0 | GgmlType::MXFP4) {
        return kern::rows_mul_at(s, m, xs, outs);
    }
    thread_local!(static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
    let len = m.ty.row_bytes(m.cols).expect("whole blocks");
    SCRATCH.with(|sc| {
        let mut sc = sc.borrow_mut();
        if sc.len() < m.cols {
            sc.resize(m.cols, 0.0);
        }
        for r in 0..m.rows {
            let row = std::slice::from_raw_parts(m.ptr.add(r * m.rb), len);
            for (a, out) in a.iter().zip(outs) {
                *out.add(r) = dot_row(k_level(), m.ty, row, a, &mut sc);
            }
        }
    });
}

/// Threads for one or several banks: the workers take turns over the sockets; a worker may run on any processor of its socket, so that it can
/// step aside for a driver or another program, but never leaves the memory it reads.
pub fn pool(threads: usize, spin: Duration) -> Arc<SpinPool> {
    let s = sockets();
    Arc::new(SpinPool::placed((1..threads.max(1)).map(|i| s[i % s.len()].1.clone()).collect(), spin))
}

/// Hand `lists[i]` pieces of work of socket `i` (and `lists[k]` that belong to nobody) to the pool. A thread takes its own
/// socket's pieces first, then nobody's, then those of the other sockets. `share_of`: processor number -> socket's index.
pub(crate) fn spread(pool: &SpinPool, share_of: &[u8], lists: &[usize], f: &(dyn Fn(usize, usize) + Sync)) {
    let k = lists.len() - 1;
    let next: Vec<AtomicUsize> = lists.iter().map(|_| AtomicUsize::new(0)).collect();
    pool.run(lists.iter().sum(), &|_| {
        // SAFETY: no arguments
        let c = unsafe { libc::sched_getcpu() };
        let me = share_of.get(c.max(0) as usize).copied().unwrap_or(0) as usize;
        // every call does exactly one piece: there are as many calls as pieces
        for l in [me, k].into_iter().chain((1..k).map(|i| (me + i) % k)) {
            if next[l].load(Ordering::Relaxed) < lists[l] {
                let i = next[l].fetch_add(1, Ordering::Relaxed);
                if i < lists[l] {
                    return f(l, i);
                }
            }
        }
    });
}

/// Of memory in use, (node it should lie on, address, bytes) for each socket: how much lies there, percent (Linux `move_pages`, a sample of
/// `n` pages a socket); `None` when there is one socket or the system does not say.
pub(crate) fn near_percent(shares: impl Iterator<Item = (usize, *mut u8, usize)>, n: usize) -> Option<f64> {
    let shares: Vec<_> = shares.collect();
    if shares.len() < 2 {
        return None;
    }
    let (mut right, mut asked) = (0usize, 0usize);
    for (node, ptr, len) in shares {
        if len < n {
            return None;
        }
        // SAFETY: addresses inside the filled part of the arena; the call only reads where the pages are
        let pages: Vec<*mut libc::c_void> = (0..n).map(|i| unsafe { ptr.add(len / n * i) } as *mut libc::c_void).collect();
        let mut status = vec![-1i32; n];
        let r = unsafe { libc::syscall(libc::SYS_move_pages, 0, n, pages.as_ptr(), std::ptr::null::<i32>(), status.as_mut_ptr(), 0) };
        if r != 0 {
            return None;
        }
        asked += n;
        right += status.iter().filter(|&&s| s == node as i32).count();
    }
    Some(100.0 * right as f64 / asked as f64)
}

/// How an expert is cut into pieces and shared out over `k` sockets.
#[derive(Clone, Copy)]
struct Cut {
    k: usize,
    units: usize,
    pieces: usize,
    piece_stride: usize,
}

impl Cut {
    fn of(shape: &Shape, k: usize, bite: usize) -> Result<Self, String> {
        shape.check()?;
        let n_ff = shape.up.rows;
        // whole blocks of `down` in every piece
        let (bv, _) = shape.down.ty.block().ok_or("a type without a row reader")?;
        let unit = shape.up.row_bytes() + shape.gate.map_or(0, |g| g.row_bytes()) + shape.down.bytes() / n_ff;
        let units = ((bite / unit / bv).max(1) * bv).min(MOST / bv * bv);
        if units == 0 {
            return Err(format!("blocks of {bv} values"));
        }
        let piece_stride = (units * (shape.up.row_bytes() + shape.gate.map_or(0, |g| g.row_bytes())) + shape.down.rows * shape.down.ty.row_bytes(units).expect("whole blocks")).next_multiple_of(64);
        Ok(Cut { k, units, pieces: n_ff.div_ceil(units), piece_stride })
    }
    /// Pieces of socket `i`.
    fn range(&self, i: usize) -> (usize, usize) {
        (self.pieces * i / self.k, self.pieces * (i + 1) / self.k)
    }
    fn stride(&self, i: usize) -> usize {
        let (from, to) = self.range(i);
        (to - from) * self.piece_stride
    }
}

impl Bank {
    /// Room for `cap` experts, `threads` threads (the caller of [`Self::run`] is one of them) shared among the sockets this process may
    /// use. The threads look for work for `spin` after the last job, then sleep.
    pub fn new(shape: Shape, cap: usize, threads: usize, spin: Duration) -> Result<Self, String> {
        Self::on(shape, cap, threads, spin, sockets(), true, BITE)
    }

    /// One copy of `keys` in this machine's memory for all processes that name the same `file`: whoever comes first makes and fills it
    /// (`parts` gives an expert's bytes), the others use it as it is. `model` tells one model's experts from another's. Returns the bank and
    /// how many other processes had it when this one came. The memory goes back to the system when the last of them ends, however it ends.
    pub fn shared<'a>(shape: Shape, keys: &[(u16, u16)], threads: usize, spin: Duration, file: &std::path::Path, model: &[u8], parts: impl Fn((u16, u16)) -> Option<Parts<'a>>) -> Result<(Self, usize), String> {
        Self::shared_on(shape, keys, threads, spin, (sockets(), true, BITE), file, model, parts)
    }

    #[allow(clippy::too_many_arguments)]
    fn shared_on<'a>(shape: Shape, keys: &[(u16, u16)], threads: usize, spin: Duration, (sockets, bind, bite): (Vec<(usize, Vec<usize>)>, bool, usize), file: &std::path::Path, model: &[u8], parts: impl Fn((u16, u16)) -> Option<Parts<'a>>) -> Result<(Self, usize), String> {
        let cut = Cut::of(&shape, sockets.len(), bite)?;
        let lens: Vec<usize> = (0..sockets.len()).map(|i| whole(cut.stride(i) * keys.len())).collect();
        // everything that decides which byte lies where
        let nodes: Vec<usize> = sockets.iter().map(|s| s.0).collect();
        let said = format!("{shape:?} {} {} {} {nodes:?} {model:02x?} {keys:?}", cut.units, cut.pieces, cut.piece_stride);
        let mut door = shared::Door::open(file, said.as_bytes(), shared::HEAD + lens.iter().sum::<usize>())?;
        let mut at = shared::HEAD;
        let places: Vec<shared::Part> = lens.iter().map(|len| { let p = shared::Part { file: door.memory.clone(), at, mine: door.mine }; at += len; p }).collect();
        let mut bank = Self::made(shape, cut, keys.len(), threads, spin, sockets, bind, Some(&places))?;
        if door.mine {
            let all: Vec<_> = keys.iter().map(|&k| parts(k).map(|p| (k, p)).ok_or_else(|| format!("expert {k:?} is not in the model"))).collect::<Result<_, _>>()?;
            bank.fill(all)?;
        } else {
            bank.slots = keys.iter().enumerate().map(|(i, &k)| (k, i as u32)).collect();
        }
        door.ready()?;
        Ok((bank, door.others))
    }

    /// [`Self::new`] on the sockets given; `bind`: ask for each one's own memory; `bite`: bytes of a piece.
    fn on(shape: Shape, cap: usize, threads: usize, spin: Duration, sockets: Vec<(usize, Vec<usize>)>, bind: bool, bite: usize) -> Result<Self, String> {
        let cut = Cut::of(&shape, sockets.len(), bite)?;
        Self::made(shape, cut, cap, threads, spin, sockets, bind, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn made(shape: Shape, cut: Cut, cap: usize, threads: usize, spin: Duration, sockets: Vec<(usize, Vec<usize>)>, bind: bool, places: Option<&[shared::Part]>) -> Result<Self, String> {
        let k = sockets.len();
        let Cut { units, pieces, piece_stride, .. } = cut;
        let mut shares = Vec::new();
        for (i, (node, _)) in sockets.iter().enumerate() {
            let ((from, to), stride) = (cut.range(i), cut.stride(i));
            shares.push(Share { node: *node, from, to, stride, mem: Arena::new(stride * cap, (bind && k > 1).then_some(*node), places.map(|p| &p[i]))? });
        }
        let mut share_of = vec![0u8; sockets.iter().flat_map(|s| s.1.iter()).max().map_or(1, |m| m + 1)];
        for (i, (_, cpus)) in sockets.iter().enumerate() {
            cpus.iter().for_each(|&c| share_of[c] = i as u8);
        }
        // the workers take turns over the sockets; a worker may run on any processor of its socket, so that it can step aside for a
        // driver or another program, but never leaves the memory it reads
        let places: Vec<Vec<usize>> = (1..threads.max(1)).map(|i| sockets[i % k].1.clone()).collect();
        Ok(Bank { shape, units, pieces, piece_stride, shares, share_of, slots: HashMap::new(), cap, pool: Arc::new(SpinPool::placed(places, spin)), simd: kern::simd(), sums: Mutex::new(Vec::new()) })
    }

    /// These threads compute the bank's experts: for a model that keeps its experts in more than one shape. (Threads of its own for each
    /// shape would look for work on the same processors at the same time.)
    pub fn with_pool(mut self, pool: Arc<SpinPool>) -> Self {
        self.pool = pool;
        self
    }

    pub fn threads(&self) -> usize {
        self.pool.threads()
    }
    pub fn len(&self) -> usize {
        self.slots.len()
    }
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }
    pub fn has(&self, key: (u16, u16)) -> bool {
        self.slots.contains_key(&key)
    }
    /// Bytes in use.
    pub fn bytes(&self) -> usize {
        self.slots.len() * self.shape.bytes()
    }
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Append a held expert's bytes to `out` as the file has them; false when it is not held.
    pub fn append(&self, key: (u16, u16), out: &mut Vec<u8>) -> bool {
        let Some(&slot) = self.slots.get(&key) else { return false };
        let all: Vec<Piece> = (0..self.pieces).map(|i| self.held(slot as usize, i)).collect();
        // SAFETY: the rows of a filled place
        let mut put = |r: &Rows, row: usize, n: usize| out.extend_from_slice(unsafe { std::slice::from_raw_parts(r.ptr.add(row * r.rb), n) });
        all.iter().filter_map(|p| p.gate.as_ref()).for_each(|g| put(g, 0, g.bytes()));
        all.iter().for_each(|p| put(&p.up, 0, p.up.bytes()));
        for r in 0..self.shape.down.rows {
            all.iter().for_each(|p| put(&p.down, r, p.down.rb));
        }
        true
    }

    /// First hidden unit of piece `i`, and how many it has.
    fn span(&self, i: usize) -> (usize, usize) {
        (i * self.units, self.units.min(self.shape.up.rows - i * self.units))
    }

    /// Piece `i` of the expert in `slot`.
    fn held(&self, slot: usize, i: usize) -> Piece {
        let s = &self.shape;
        let sh = self.shares.iter().find(|sh| i < sh.to).expect("a piece of the expert");
        let (first, n) = self.span(i);
        // SAFETY: `slot < cap`, and a place holds the pieces `from .. to` of an expert
        let base = unsafe { sh.mem.ptr.add(slot * sh.stride + (i - sh.from) * self.piece_stride) };
        let at = |off: usize, ty, rows, cols, rb| Rows { ty, ptr: unsafe { base.add(off) }, rows, cols, rb };
        let g = s.gate.map(|g| at(0, g.ty, n, g.cols, g.row_bytes()));
        let u_off = g.map_or(0, |g| g.bytes());
        let up = at(u_off, s.up.ty, n, s.up.cols, s.up.row_bytes());
        Piece { first, gate: g, up, down: at(u_off + up.bytes(), s.down.ty, s.down.rows, n, s.down.ty.row_bytes(n).expect("whole blocks")) }
    }

    /// Piece `i` of an expert whose bytes lie in the file's order: `down` keeps its long rows, a piece has some blocks of each.
    fn given(&self, p: &Parts<'_>, i: usize) -> Piece {
        let s = &self.shape;
        let (first, n) = self.span(i);
        let run = |m: &Mat, b: &[u8]| Rows { ty: m.ty, ptr: b.as_ptr(), rows: m.rows, cols: m.cols, rb: m.row_bytes() }.part(first, n);
        let d = &s.down;
        assert_eq!(p[2].len(), d.bytes());
        // SAFETY: a column inside the first row
        let ptr = unsafe { p[2].as_ptr().add(d.ty.row_bytes(first).expect("whole blocks")) };
        Piece { first, gate: s.gate.map(|g| run(&g, p[0])), up: run(&s.up, p[1]), down: Rows { ty: d.ty, ptr, rows: d.rows, cols: n, rb: d.row_bytes() } }
    }

    /// Copy experts in, until there is no room: every socket's pieces into its own memory. Returns how many are held now.
    pub fn fill<'a>(&mut self, experts: impl IntoIterator<Item = ((u16, u16), Parts<'a>)>) -> Result<usize, String> {
        use rayon::prelude::*;
        let mut todo = Vec::new();
        for (key, parts) in experts {
            if self.slots.len() == self.cap {
                break;
            }
            let want = [self.shape.gate.map_or(0, |g| g.bytes()), self.shape.up.bytes(), self.shape.down.bytes()];
            if (0..3).any(|i| parts[i].len() != want[i]) {
                return Err(format!("expert {key:?}: {:?} bytes, wanted {want:?}", parts.map(|p| p.len())));
            }
            let slot = self.slots.len() as u32;
            if self.slots.insert(key, slot).is_some() {
                return Err(format!("expert {key:?} given twice"));
            }
            todo.push((slot as usize, parts));
        }
        let this = &*self;
        todo.par_iter().for_each(|(slot, parts)| {
            for i in 0..this.pieces {
                let (to, from) = (this.held(*slot, i), this.given(parts, i));
                // SAFETY: this slot was given to this expert alone; both pieces have the same rows of the same length
                unsafe {
                    if let (Some(t), Some(f)) = (&to.gate, &from.gate) {
                        std::ptr::copy_nonoverlapping(f.ptr, t.ptr as *mut u8, t.bytes());
                    }
                    std::ptr::copy_nonoverlapping(from.up.ptr, to.up.ptr as *mut u8, to.up.bytes());
                    for r in 0..to.down.rows {
                        std::ptr::copy_nonoverlapping(from.down.ptr.add(r * from.down.rb), to.down.ptr.add(r * to.down.rb) as *mut u8, to.down.rb);
                    }
                }
            }
        });
        Ok(self.slots.len())
    }

    fn spread(&self, lists: &[usize], f: &(dyn Fn(usize, usize) + Sync)) {
        spread(&self.pool, &self.share_of, lists, f)
    }

    /// The outputs of `jobs`, in their order.
    pub fn run(&self, jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>, String> {
        let s = &self.shape;
        let (n_in, n_out) = (s.up.cols, s.down.rows);
        let k = self.shares.len();
        // the inputs of every expert together: held experts by slot, the others by their bytes
        let (mut held, mut far): (Vec<(usize, Vec<usize>)>, Vec<(Parts<'_>, Vec<usize>)>) = (Vec::new(), Vec::new());
        let mut seen: HashMap<(u16, u16), (bool, usize)> = HashMap::with_capacity(jobs.len());
        for (j, job) in jobs.iter().enumerate() {
            if job.x.len() != n_in {
                return Err(format!("expert {:?}: an input of {} values, the experts take {n_in}", job.key, job.x.len()));
            }
            // a full group is followed by a new one, so that one expert everybody wants is not one long task
            if let Some(&(near, g)) = seen.get(&job.key) {
                let js = if near { &mut held[g].1 } else { &mut far[g].1 };
                if js.len() < TOGETHER {
                    js.push(j);
                    continue;
                }
            }
            let at = match (self.slots.get(&job.key), job.bytes) {
                (Some(&slot), _) => {
                    held.push((slot as usize, vec![j]));
                    (true, held.len() - 1)
                }
                (None, Some(p)) if p[0].len() == s.gate.map_or(0, |g| g.bytes()) && p[1].len() == s.up.bytes() && p[2].len() == s.down.bytes() => {
                    far.push((p, vec![j]));
                    (false, far.len() - 1)
                }
                (None, _) => return Err(format!("expert {:?} is not in the bank and came without its bytes", job.key)),
            };
            seen.insert(job.key, at);
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let vector = |t: GgmlType| matches!(t, GgmlType::Q8_0 | GgmlType::MXFP4);
        // the K-quant rows want sums of the input: only made when such rows are there
        let ax: Vec<ActF32<'_>> = if vector(s.up.ty) && s.gate.map_or(true, |g| vector(g.ty)) { Vec::new() } else { jobs.iter().map(|j| ActF32::new(j.x)).collect() };
        let none = ActF32::new(&[]);
        // A token's few experts: every piece is a task. A block of a text: a task takes several pieces and adds them up itself, or the
        // pieces' sums would be a quarter of all that goes through memory.
        let many = jobs.len() >= MANY;
        let run = if many { RUN } else { 1 };
        // the runs of pieces of every socket: where they start among all runs
        let mut starts = vec![0usize];
        self.shares.iter().for_each(|sh| starts.push(starts.last().unwrap() + (sh.to - sh.from).div_ceil(run)));
        let runs = *starts.last().unwrap();
        // room for what every run gives, on whole cache lines
        let pad = n_out.next_multiple_of(16);
        let mut sums = self.sums.lock().unwrap_or_else(|e| e.into_inner());
        let need = jobs.len() * runs * pad + 16;
        if sums.len() < need {
            sums.resize(need, 0.0);
        }
        let lead = sums.as_ptr().align_offset(64).min(16);
        // SAFETY: `lead` is at most the 16 values kept for it
        let at = Out(unsafe { sums.as_mut_ptr().add(lead) });
        let at = &at;
        let place = |j: usize, q: usize| (j * runs + q) * pad;
        // run `q` of the pieces of socket `l`, for the inputs `js` of one expert
        let one = |js: &[usize], l: usize, q: usize, piece: &dyn Fn(usize) -> Piece| {
            let sh = &self.shares[l];
            let from = sh.from + q * run;
            let wide = self.units.next_multiple_of(16);
            let (n, hl) = (js.len(), js.len() * wide);
            WORK.with(|w| {
                let mut w = w.borrow_mut();
                let need = (2 * hl + n * pad).div_ceil(16);
                if w.len() < need {
                    w.resize(need, Line([0.0; 16]));
                }
                let h = w.as_mut_ptr() as *mut f32;
                // SAFETY: three areas of this thread's buffer: hidden values, gate values, one piece's outputs
                let (gv, tmp) = unsafe { (h.add(hl), h.add(2 * hl)) };
                let each = |p: *mut f32, step: usize| -> Vec<*mut f32> { (0..n).map(|t| p.wrapping_add(t * step)).collect() };
                let xs: Vec<*const f32> = js.iter().map(|&j| jobs[j].x.as_ptr()).collect();
                let axs: Vec<&ActF32<'_>> = js.iter().map(|&j| ax.get(j).unwrap_or(&none)).collect();
                let (hs, gs, tmps) = (each(h, wide), each(gv, wide), each(tmp, pad));
                let hr: Vec<*const f32> = hs.iter().map(|&p| p as *const f32).collect();
                // SAFETY: these places among the sums are written by this task alone
                let outs: Vec<*mut f32> = js.iter().map(|&j| unsafe { at.0.add(place(j, starts[l] + q)) }).collect();
                for i in from..(from + run).min(sh.to) {
                    let p = piece(i);
                    debug_assert_eq!(p.first, i * self.units);
                    let u = p.up.rows;
                    // SAFETY: a piece has at most `units` units; the buffers above have room for them
                    unsafe {
                        rows(self.simd, &p.up, &xs, &axs, &hs);
                        if let (Act::SwiGlu, Some(g)) = (s.act, &p.gate) {
                            rows(self.simd, g, &xs, &axs, &gs);
                        }
                        for t in 0..n {
                            let hv = std::slice::from_raw_parts_mut(hs[t], u);
                            match s.act {
                                Act::ReluSqr(limit) => kern::relu_sqr(self.simd, hv, limit),
                                Act::SwiGlu => {
                                    let gv = std::slice::from_raw_parts_mut(gs[t], u);
                                    kern::silu(self.simd, gv);
                                    hv.iter_mut().zip(gv.iter()).for_each(|(v, g)| *v *= g);
                                }
                            }
                        }
                        let to = if i == from { &outs } else { &tmps };
                        if vector(s.down.ty) {
                            rows(self.simd, &p.down, &hr, &axs, to);
                        } else {
                            let ah: Vec<ActF32<'_>> = hr.iter().map(|&h| ActF32::new(std::slice::from_raw_parts(h, u))).collect();
                            rows(self.simd, &p.down, &hr, &ah.iter().collect::<Vec<_>>(), to);
                        }
                        if i != from {
                            for (o, t) in outs.iter().zip(&tmps) {
                                kern::axpy(self.simd, 1.0, std::slice::from_raw_parts(*t, n_out), std::slice::from_raw_parts_mut(*o, n_out));
                            }
                        }
                    }
                }
            });
        };
        let mut lists: Vec<usize> = (0..k).map(|l| held.len() * (starts[l + 1] - starts[l])).collect();
        lists.push(far.len() * runs);
        self.spread(&lists, &|l, t| {
            if l < k {
                let n = starts[l + 1] - starts[l];
                let (slot, js) = &held[t / n];
                one(js, l, t % n, &|i| self.held(*slot, i));
            } else {
                let ((p, js), q) = (&far[t / runs], t % runs);
                let l = starts.partition_point(|&s| s <= q) - 1;
                one(js, l, q - starts[l], &|i| self.given(p, i));
            }
        });
        // ---- the runs' sums, always in the same order; every task adds up its own columns
        let mut y: Vec<Vec<f32>> = jobs.iter().map(|_| vec![0f32; n_out]).collect();
        let yp: Vec<Out> = y.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
        let cols = if many { n_out } else { 128 };
        let per = n_out.div_ceil(cols);
        self.pool.run(jobs.len() * per, &|t| {
            let (j, c) = (t / per, t % per * cols);
            let n = cols.min(n_out - c);
            // SAFETY: these columns of this job's output are written by this task alone; all pieces are done
            unsafe {
                let y = std::slice::from_raw_parts_mut(yp[j].0.add(c), n);
                for q in 0..runs {
                    kern::axpy(self.simd, 1.0, std::slice::from_raw_parts(at.0.add(place(j, q) + c), n), y);
                }
            }
        });
        Ok(y)
    }

    /// How many of the bank's pages lie where they should, in percent; `None` when the system does not say.
    pub fn near_percent(&self, n: usize) -> Option<f64> {
        near_percent(self.shares.iter().map(|sh| (sh.node, sh.mem.ptr, self.slots.len() * sh.stride)), n)
    }
}

/// One expert on one thread with the plain row reader: what [`Bank::run`] is checked against.
pub fn plain(shape: &Shape, parts: Parts<'_>, x: &[f32]) -> Vec<f32> {
    let mat = |m: &Mat, b: &[u8]| -> Vec<Vec<f32>> {
        let q = QuantMat::new(m.ty, m.rows, m.cols, b);
        (0..m.rows)
            .map(|r| {
                let mut v = vec![0f32; m.cols];
                q.dequant_row(r, &mut v);
                v
            })
            .collect()
    };
    let mul = |m: &[Vec<f32>], x: &[f32]| -> Vec<f32> { m.iter().map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32).collect() };
    let mut h = mul(&mat(&shape.up, parts[1]), x);
    match (shape.act, shape.gate) {
        (Act::ReluSqr(l), _) => h.iter_mut().for_each(|v| {
            let c = if l > 0.0 { (v.max(0.0) / l).tanh() * l } else { v.max(0.0) };
            *v = c * c;
        }),
        (Act::SwiGlu, Some(g)) => {
            let gv = mul(&mat(&g, parts[0]), x);
            h.iter_mut().zip(gv).for_each(|(v, g)| *v *= g / (1.0 + (-g).exp()));
        }
        (Act::SwiGlu, None) => {}
    }
    mul(&mat(&shape.down, parts[2]), &h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: u64) -> impl FnMut() -> u64 {
        let mut x = seed | 1;
        move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        }
    }

    /// Random bytes of a matrix with scales of a sensible size.
    fn weights(m: &Mat, r: &mut impl FnMut() -> u64) -> Vec<u8> {
        let mut b: Vec<u8> = (0..m.bytes()).map(|_| (r() >> 32) as u8).collect();
        match m.ty {
            GgmlType::MXFP4 => b.chunks_mut(17).for_each(|c| c[0] = 118 + (c[0] & 3)),
            GgmlType::Q8_0 => b.chunks_mut(34).for_each(|c| c[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes())),
            GgmlType::Q4K => b.chunks_mut(144).for_each(|c| (0..2).for_each(|i| c[2 * i..2 * i + 2].copy_from_slice(&half::f16::from_f32(1e-3).to_le_bytes()))),
            _ => {}
        }
        b
    }

    fn worst(a: &[f32], b: &[f32]) -> f32 {
        let top = b.iter().fold(1e-30f32, |m, v| m.max(v.abs()));
        a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs())) / top
    }

    fn shapes() -> Vec<Shape> {
        let m = |ty, rows, cols| Mat { ty, rows, cols };
        vec![
            // a small `nemochonk` expert, and one whose rows do not divide evenly by sockets or bites
            Shape { gate: None, up: m(GgmlType::MXFP4, 512, 96), down: m(GgmlType::MXFP4, 96, 512), act: Act::ReluSqr(16.0) },
            Shape { gate: None, up: m(GgmlType::MXFP4, 416, 64), down: m(GgmlType::Q8_0, 33, 416), act: Act::ReluSqr(16.0) },
            Shape { gate: Some(m(GgmlType::Q8_0, 160, 64)), up: m(GgmlType::Q8_0, 160, 64), down: m(GgmlType::Q8_0, 64, 160), act: Act::SwiGlu },
            // blocks of 256 values
            Shape { gate: Some(m(GgmlType::Q4K, 768, 256)), up: m(GgmlType::Q4K, 768, 256), down: m(GgmlType::Q4K, 256, 768), act: Act::SwiGlu },
        ]
    }

    #[test]
    fn experts_come_out_as_the_plain_row_reader_makes_them_wherever_their_bytes_lie() {
        let mut r = rng(77);
        let real = sockets();
        // the machine as it is, and the same processors cut in two and three as if they were sockets
        let all: Vec<usize> = real.iter().flat_map(|s| s.1.clone()).collect();
        let cut = |k: usize| (0..k).map(|i| (i, all.iter().copied().filter(|c| c % k == i).collect::<Vec<_>>())).filter(|s: &(usize, Vec<usize>)| !s.1.is_empty()).collect::<Vec<_>>();
        for shape in shapes() {
            let bytes: Vec<[Vec<u8>; 3]> = (0..7).map(|_| [shape.gate.map_or(Vec::new(), |g| weights(&g, &mut r)), weights(&shape.up, &mut r), weights(&shape.down, &mut r)]).collect();
            let parts = |i: usize| -> Parts<'_> { [&bytes[i][0], &bytes[i][1], &bytes[i][2]] };
            let xs: Vec<Vec<f32>> = (0..9).map(|_| (0..shape.up.cols).map(|_| (r() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect()).collect();
            for (sockets, bind) in [(real.clone(), true), (cut(1), false), (cut(2), false), (cut(3), false)] {
                for (threads, bite) in [(1usize, 6 << 10), (4, 6 << 10), (4, BITE)] {
                    let mut b = Bank::on(shape, 5, threads, Duration::from_millis(1), sockets.clone(), bind, bite).unwrap();
                    // seven offered, room for five: the last two stay outside
                    assert_eq!(b.fill((0..7).map(|i| ((3u16, i as u16), parts(i)))).unwrap(), 5);
                    assert!(b.has((3, 4)) && !b.has((3, 5)));
                    let mut back = Vec::new();
                    assert!(b.append((3, 2), &mut back) && !b.append((3, 6), &mut Vec::new()));
                    assert!(back == bytes[2].concat(), "an expert's bytes do not survive the bank");
                    // several experts and inputs at once, some of them not held
                    let jobs: Vec<Job<'_>> = (0..9).map(|j| Job { key: (3, (j * 5 % 7) as u16), x: &xs[j], bytes: Some(parts(j * 5 % 7)) }).collect();
                    let got = b.run(&jobs).unwrap();
                    for (j, y) in got.iter().enumerate() {
                        let d = worst(y, &plain(&shape, parts(j * 5 % 7), &xs[j]));
                        assert!(d < 2e-5, "{shape:?}, {} sockets, {threads} threads, job {j}: {d:e}", sockets.len());
                    }
                    // one alone, held
                    let y = b.run(&[Job { key: (3, 1), x: &xs[0], bytes: None }]).unwrap();
                    assert!(worst(&y[0], &plain(&shape, parts(1), &xs[0])) < 2e-5);
                }
            }
        }
    }

    #[test]
    fn a_block_of_inputs_that_share_experts_comes_out_right_and_the_same_with_any_threads() {
        let mut r = rng(123);
        for shape in shapes() {
            let bytes: Vec<[Vec<u8>; 3]> = (0..5).map(|_| [shape.gate.map_or(Vec::new(), |g| weights(&g, &mut r)), weights(&shape.up, &mut r), weights(&shape.down, &mut r)]).collect();
            let parts = |i: usize| -> Parts<'_> { [&bytes[i][0], &bytes[i][1], &bytes[i][2]] };
            // 130 inputs: expert 0 for 70 of them (three groups), one expert for a single input, two that are not held
            let of = |j: usize| if j < 70 { 0 } else if j == 70 { 1 } else { 2 + j % 3 };
            let xs: Vec<Vec<f32>> = (0..130).map(|_| (0..shape.up.cols).map(|_| (r() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect()).collect();
            // not one expert behind the other: as the tokens of a block ask for them
            let order: Vec<usize> = (0..130).map(|j| j * 37 % 130).collect();
            let jobs: Vec<Job<'_>> = order.iter().map(|&j| Job { key: (1, of(j) as u16), x: &xs[j], bytes: Some(parts(of(j))) }).collect();
            let mut first: Option<Vec<Vec<f32>>> = None;
            for threads in [1usize, 2, 5] {
                let mut b = Bank::on(shape, 3, threads, Duration::from_millis(1), sockets(), true, 6 << 10).unwrap();
                assert_eq!(b.fill((0..5).map(|i| ((1u16, i as u16), parts(i)))).unwrap(), 3);
                let got = b.run(&jobs).unwrap();
                for (y, &j) in got.iter().zip(&order) {
                    let d = worst(y, &plain(&shape, parts(of(j)), &xs[j]));
                    assert!(d < 2e-5, "{shape:?}, {threads} threads, input {j}: {d:e}");
                }
                assert!(first.get_or_insert_with(|| got.clone()) == &got, "{threads} threads give other bits");
            }
        }
    }

    #[test]
    fn a_shared_bank_is_filled_once_and_gives_what_a_bank_of_its_own_gives() {
        let mut r = rng(31);
        let shape = shapes()[0];
        let bytes: Vec<[Vec<u8>; 3]> = (0..5).map(|_| [Vec::new(), weights(&shape.up, &mut r), weights(&shape.down, &mut r)]).collect();
        let keys: Vec<(u16, u16)> = (0..5).map(|i| (2u16, i as u16)).collect();
        let file = std::env::temp_dir().join(format!("lb-shared-bank-{}", std::process::id()));
        let _ = std::fs::remove_file(&file);
        let asked = AtomicUsize::new(0);
        let parts = |k: (u16, u16)| -> Option<Parts<'_>> { asked.fetch_add(1, Ordering::Relaxed); bytes.get(k.1 as usize).map(|b| [&b[0][..], &b[1][..], &b[2][..]]) };
        let open = |model: &[u8]| Bank::shared(shape, &keys, 3, Duration::from_millis(1), &file, model, parts);
        let (a, n) = open(b"one").unwrap();
        assert_eq!((n, asked.load(Ordering::Relaxed)), (0, 5), "the first one fills");
        let (b, n) = open(b"one").unwrap();
        assert_eq!((n, asked.load(Ordering::Relaxed)), (1, 5), "the second one copies nothing");
        let x: Vec<f32> = (0..shape.up.cols).map(|_| (r() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
        let mut own = Bank::new(shape, 5, 3, Duration::from_millis(1)).unwrap();
        own.fill(keys.iter().map(|&k| (k, parts(k).unwrap()))).unwrap();
        let all = |b: &Bank| b.run(&keys.iter().map(|&key| Job { key, x: &x, bytes: None }).collect::<Vec<_>>()).unwrap();
        let want = all(&own);
        assert!(all(&a) == want && all(&b) == want);
        assert!(open(b"two").is_err(), "another model under the same name while this one is in use");
        // the one that made it goes; the other still has it, and so has a third one
        drop(a);
        asked.store(0, Ordering::Relaxed);
        let (c, _) = open(b"one").unwrap();
        assert!(asked.load(Ordering::Relaxed) == 0 && all(&b) == want && all(&c) == want);
        // all gone: the next one fills again, and may be another model
        drop((b, c));
        let (d, n) = open(b"two").unwrap();
        assert!(n == 0 && asked.load(Ordering::Relaxed) == 5 && all(&d) == want);
        drop(d);
        std::fs::remove_file(&file).unwrap();
    }

    #[test]
    fn an_expert_nobody_holds_is_an_error_and_not_zeros() {
        let mut r = rng(5);
        let shape = shapes()[0];
        let w = [Vec::new(), weights(&shape.up, &mut r), weights(&shape.down, &mut r)];
        let mut b = Bank::new(shape, 2, 2, Duration::from_millis(1)).unwrap();
        b.fill([((0u16, 0u16), [&w[0][..], &w[1][..], &w[2][..]])]).unwrap();
        let x = vec![0.5f32; shape.up.cols];
        assert!(b.run(&[Job { key: (0, 1), x: &x, bytes: None }]).is_err());
        assert!(b.run(&[Job { key: (0, 0), x: &x[1..], bytes: None }]).is_err(), "an input of the wrong length");
        assert!(b.fill([((0u16, 1u16), [&w[0][..], &w[1][1..], &w[2][..]])]).is_err(), "an expert with missing bytes");
        assert!(b.run(&[]).unwrap().is_empty());
    }
}
