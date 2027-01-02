//! Experts in this machine's memory, cut by the rows of their products: the companion of [`crate::bank`] for the 2 to 6 bit K-quants.
//!
//! [`Bank`] cuts an expert by its hidden units, which needs whole blocks of `down` in every piece. A K-quant block is 256 values, so an
//! expert with 512 hidden units (Qwen 4 35B) falls into two pieces, and however many threads there are, two of them work: 700 microseconds
//! for one expert with 16 threads (t440, 2026-12-30). Here the rows of `gate` and `up` are one round and the rows of `down` a second one,
//! in as many pieces as wanted. Every thread then reads all hidden values; with 512 of them (2 KB) that costs little, with the 4096 of a
//! `nemochonk` expert it was what made cutting by rows slow, so those stay with [`Bank`].
//!
//! [`Store`] takes the one that suits the shape.

use crate::bank::{spread, Act, Arena, Bank, Job, Mat, Parts, Shape};
use crate::spin::SpinPool;
use lb_gguf::kernels_k::{dot_row, k_level, ActF32};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

/// Hidden units, and rows of `down`, a thread takes at a time: about 20 to 40 KB of weights.
const UNITS: usize = 32;
const ROWS: usize = 128;

/// A socket's share of every expert.
struct Share {
    node: usize,
    hidden: Range<usize>,
    down: Range<usize>,
    stride: usize,
    mem: Arena,
}

pub struct RowBank {
    shape: Shape,
    gate: Mat,
    shares: Vec<Share>,
    share_of: Vec<u8>,
    slots: HashMap<(u16, u16), u32>,
    cap: usize,
    pool: Arc<SpinPool>,
}

struct Out(*mut f32);
// SAFETY: every value is written by exactly one task
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

fn rb(m: &Mat) -> usize {
    m.ty.row_bytes(m.cols).expect("whole blocks")
}

/// Pieces of `r`, `n` long.
fn pieces(r: &Range<usize>, n: usize) -> usize {
    r.len().div_ceil(n)
}

fn piece(r: &Range<usize>, n: usize, i: usize) -> Range<usize> {
    r.start + i * n..(r.start + (i + 1) * n).min(r.end)
}

impl RowBank {
    pub fn new(shape: Shape, cap: usize, pool: Arc<SpinPool>, sockets: Vec<(usize, Vec<usize>)>, bind: bool) -> Result<Self, String> {
        let (Some(gate), Act::SwiGlu) = (shape.gate, shape.act) else { return Err("a store by rows is for gated experts".into()) };
        shape.check()?;
        let k = sockets.len();
        let cut = |n: usize, by: usize, i: usize| (n.div_ceil(by) * i / k * by).min(n)..(n.div_ceil(by) * (i + 1) / k * by).min(n);
        let mut shares = Vec::new();
        for (i, (node, _)) in sockets.iter().enumerate() {
            let (hidden, down) = (cut(shape.up.rows, UNITS, i), cut(shape.down.rows, ROWS, i));
            let stride = (hidden.len() * (rb(&gate) + rb(&shape.up)) + down.len() * rb(&shape.down)).next_multiple_of(64);
            shares.push(Share { node: *node, hidden, down, stride, mem: Arena::new(stride * cap, (bind && k > 1).then_some(*node), None)? });
        }
        let mut share_of = vec![0u8; sockets.iter().flat_map(|s| s.1.iter()).max().map_or(1, |m| m + 1)];
        for (i, (_, cpus)) in sockets.iter().enumerate() {
            cpus.iter().for_each(|&c| share_of[c] = i as u8);
        }
        Ok(RowBank { shape, gate, shares, share_of, slots: HashMap::new(), cap, pool })
    }

    /// Where matrix `part` (gate, up, down) of the expert in `slot` begins in a share, and the bytes of the share's rows of it.
    fn at(&self, sh: &Share, slot: usize, part: usize) -> (*mut u8, usize) {
        let (g, u) = (sh.hidden.len() * rb(&self.gate), sh.hidden.len() * rb(&self.shape.up));
        let (off, len) = [(0, g), (g, u), (g + u, sh.down.len() * rb(&self.shape.down))][part];
        // SAFETY: `slot < cap`
        (unsafe { sh.mem.ptr.add(slot * sh.stride + off) }, len)
    }

    /// The share's rows of matrix `part` in the file's order: first byte.
    fn from(&self, sh: &Share, part: usize) -> usize {
        match part {
            0 => sh.hidden.start * rb(&self.gate),
            1 => sh.hidden.start * rb(&self.shape.up),
            _ => sh.down.start * rb(&self.shape.down),
        }
    }

    pub fn fill<'a>(&mut self, experts: impl IntoIterator<Item = ((u16, u16), Parts<'a>)>) -> Result<usize, String> {
        use rayon::prelude::*;
        let want = [self.gate.bytes(), self.shape.up.bytes(), self.shape.down.bytes()];
        let mut todo = Vec::new();
        for (key, parts) in experts {
            if self.slots.len() == self.cap {
                break;
            }
            if (0..3).any(|i| parts[i].len() != want[i]) {
                return Err(format!("expert {key:?}: {:?} bytes, wanted {want:?}", parts.map(|p| p.len())));
            }
            let slot = self.slots.len();
            if self.slots.insert(key, slot as u32).is_some() {
                return Err(format!("expert {key:?} given twice"));
            }
            todo.push((slot, parts));
        }
        let this = &*self;
        todo.par_iter().for_each(|(slot, parts)| {
            for sh in &this.shares {
                for (i, p) in parts.iter().enumerate() {
                    let ((to, len), from) = (this.at(sh, *slot, i), this.from(sh, i));
                    // SAFETY: this slot was given to this expert alone
                    unsafe { std::ptr::copy_nonoverlapping(p[from..from + len].as_ptr(), to, len) };
                }
            }
        });
        Ok(self.slots.len())
    }

    pub fn append(&self, key: (u16, u16), out: &mut Vec<u8>) -> bool {
        let Some(&slot) = self.slots.get(&key) else { return false };
        for part in 0..3 {
            for sh in &self.shares {
                let (p, len) = self.at(sh, slot as usize, part);
                // SAFETY: the bytes of a filled place
                out.extend_from_slice(unsafe { std::slice::from_raw_parts(p, len) });
            }
        }
        true
    }

    pub fn run(&self, jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>, String> {
        let s = &self.shape;
        let (n_in, n_out, n_ff) = (s.up.cols, s.down.rows, s.up.rows);
        let want = [self.gate.bytes(), s.up.bytes(), s.down.bytes()];
        let (mut held, mut given): (Vec<(usize, usize)>, Vec<(usize, Parts<'_>)>) = (Vec::new(), Vec::new());
        for (j, job) in jobs.iter().enumerate() {
            if job.x.len() != n_in {
                return Err(format!("expert {:?}: an input of {} values, the experts take {n_in}", job.key, job.x.len()));
            }
            match (self.slots.get(&job.key), job.bytes) {
                (Some(&slot), _) => held.push((j, slot as usize)),
                (None, Some(p)) if (0..3).all(|i| p[i].len() == want[i]) => given.push((j, p)),
                (None, _) => return Err(format!("expert {:?} is not in the bank and came without its bytes", job.key)),
            }
        }
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        // the sums the K-quant rows want are made once for an input, however many experts it goes to
        let mut inputs: Vec<&[f32]> = Vec::new();
        let input: Vec<usize> = jobs.iter().map(|j| match inputs.iter().rposition(|x| std::ptr::eq(x.as_ptr(), j.x.as_ptr())) {
            Some(i) => i,
            None => { inputs.push(j.x); inputs.len() - 1 }
        }).collect();
        let ax: Vec<ActF32<'_>> = inputs.iter().map(|x| ActF32::new(x)).collect();
        // one round over all rows of one kind: `f(job, rows, bytes of those rows in matrix i)`
        let all = [0..n_ff, 0..n_out];
        let round = |down: bool, f: &(dyn Fn(usize, Range<usize>, &dyn Fn(usize) -> *const u8) + Sync)| {
            let (by, whole) = (if down { ROWS } else { UNITS }, &all[down as usize]);
            let of = |sh: &Share| if down { sh.down.clone() } else { sh.hidden.clone() };
            let mut lists: Vec<usize> = self.shares.iter().map(|sh| held.len() * pieces(&of(sh), by)).collect();
            lists.push(given.len() * pieces(whole, by));
            let k = self.shares.len();
            let row = |part: usize| match part { 0 => rb(&self.gate), 1 => rb(&s.up), _ => rb(&s.down) };
            spread(&self.pool, &self.share_of, &lists, &|l, t| {
                if l < k {
                    let r = of(&self.shares[l]);
                    let n = pieces(&r, by);
                    let ((j, slot), rows) = (held[t / n], piece(&r, by, t % n));
                    // SAFETY: rows of this share
                    f(j, rows.clone(), &|part| unsafe { self.at(&self.shares[l], slot, part).0.add((rows.start - r.start) * row(part)) as *const u8 });
                } else {
                    let n = pieces(whole, by);
                    let ((j, p), rows) = (&given[t / n], piece(whole, by, t % n));
                    f(*j, rows.clone(), &|part| p[part][rows.start * row(part)..].as_ptr());
                }
            });
        };
        thread_local!(static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
        let need = n_in.max(n_ff);
        // `rows` rows of a matrix from `p` on, times the prepared input, to `out`
        let dots = |m: &Mat, p: *const u8, rows: usize, a: &ActF32<'_>, out: &mut dyn FnMut(usize, f32)| SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            if sc.len() < need {
                sc.resize(need, 0.0);
            }
            for r in 0..rows {
                // SAFETY: the caller's rows
                let row = unsafe { std::slice::from_raw_parts(p.add(r * rb(m)), rb(m)) };
                out(r, dot_row(k_level(), m.ty, row, a, &mut sc));
            }
        });
        let mut h: Vec<Vec<f32>> = jobs.iter().map(|_| vec![0f32; n_ff]).collect();
        // sixteen rows at a time where the engine does the same (`swiglu_jobs`), so that both keep giving the same bits
        let wave = lb_gguf::wave::get().filter(|w| [&self.gate, &s.up, &s.down].iter().all(|m| w.takes(m.ty, m.rows, m.cols)));
        if let Some(w) = wave {
            use lb_gguf::wave::Acts;
            let hp: Vec<Out> = h.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
            let wx: Vec<Acts<'_>> = inputs.iter().map(|x| Acts::new(x, 1)).collect();
            round(false, &|j, rows, at| {
                // SAFETY: the caller's rows; these hidden values are written by this task alone
                let (g, u, o) = unsafe { (std::slice::from_raw_parts(at(0), rows.len() * rb(&self.gate)), std::slice::from_raw_parts(at(1), rows.len() * rb(&s.up)), std::slice::from_raw_parts_mut(hp[j].0.add(rows.start), rows.len())) };
                w.units((self.gate.ty, g), (s.up.ty, u), false, n_in, &wx[input[j]], o);
            });
            let wh: Vec<Acts<'_>> = h.iter().map(|v| Acts::new(v, 1)).collect();
            let mut y: Vec<Vec<f32>> = jobs.iter().map(|_| vec![0f32; n_out]).collect();
            let yp: Vec<Out> = y.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
            round(true, &|j, rows, at| {
                // SAFETY: as above, rows of the output
                let (d, o) = unsafe { (std::slice::from_raw_parts(at(2), rows.len() * rb(&s.down)), std::slice::from_raw_parts_mut(yp[j].0.add(rows.start), rows.len())) };
                w.rows(s.down.ty, false, d, n_ff, &wh[j], o);
            });
            return Ok(y);
        }
        let hp: Vec<Out> = h.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
        round(false, &|j, rows, at| {
            let mut g = [0f32; UNITS];
            let a = &ax[input[j]];
            dots(&self.gate, at(0), rows.len(), a, &mut |r, v| g[r] = v);
            // SAFETY: these hidden values are written by this task alone
            dots(&s.up, at(1), rows.len(), a, &mut |r, v| unsafe { *hp[j].0.add(rows.start + r) = g[r] / (1.0 + (-g[r]).exp()) * v });
        });
        let ah: Vec<ActF32<'_>> = h.iter().map(|v| ActF32::new(v)).collect();
        let mut y: Vec<Vec<f32>> = jobs.iter().map(|_| vec![0f32; n_out]).collect();
        let yp: Vec<Out> = y.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
        round(true, &|j, rows, at| {
            // SAFETY: these rows of the output are written by this task alone
            dots(&s.down, at(2), rows.len(), &ah[j], &mut |r, v| unsafe { *yp[j].0.add(rows.start + r) = v });
        });
        Ok(y)
    }
}

/// Experts of one shape in RAM, cut the way that suits them.
pub enum Store {
    Units(Bank),
    Rows(RowBank),
}

impl Store {
    /// Fewer pieces than this leave threads without work: cut by rows instead.
    const PIECES: usize = 8;

    pub fn new(shape: Shape, cap: usize, pool: &Arc<SpinPool>) -> Result<Self, String> {
        let block = shape.down.ty.block().ok_or("a type without a row reader")?.0;
        if shape.gate.is_some() && shape.up.rows / block < Self::PIECES {
            return RowBank::new(shape, cap, pool.clone(), crate::bank::sockets(), true).map(Store::Rows);
        }
        Ok(Store::Units(Bank::new(shape, cap, 1, Duration::ZERO)?.with_pool(pool.clone())))
    }
    pub fn shape(&self) -> &Shape {
        match self { Store::Units(b) => b.shape(), Store::Rows(b) => &b.shape }
    }
    pub fn len(&self) -> usize {
        match self { Store::Units(b) => b.len(), Store::Rows(b) => b.slots.len() }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn bytes(&self) -> usize {
        self.len() * self.shape().bytes()
    }
    pub fn fill<'a>(&mut self, experts: impl IntoIterator<Item = ((u16, u16), Parts<'a>)>) -> Result<usize, String> {
        match self { Store::Units(b) => b.fill(experts), Store::Rows(b) => b.fill(experts) }
    }
    pub fn append(&self, key: (u16, u16), out: &mut Vec<u8>) -> bool {
        match self { Store::Units(b) => b.append(key, out), Store::Rows(b) => b.append(key, out) }
    }
    pub fn run(&self, jobs: &[Job<'_>]) -> Result<Vec<Vec<f32>>, String> {
        match self { Store::Units(b) => b.run(jobs), Store::Rows(b) => b.run(jobs) }
    }
    /// Of the memory, how much lies beside the socket that reads it, percent; `None`: one socket, or the system does not say.
    pub fn near_percent(&self, n: usize) -> Option<f64> {
        match self {
            Store::Units(b) => b.near_percent(n),
            Store::Rows(b) => crate::bank::near_percent(b.shares.iter().map(|s| (s.node, s.mem.ptr, b.slots.len() * s.stride)), n),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lb_gguf::{GgmlType, QuantMat};

    fn shape(ty: GgmlType, down: GgmlType) -> Shape {
        let (ff, ne) = (512, 768);
        Shape { gate: Some(Mat { ty, rows: ff, cols: ne }), up: Mat { ty, rows: ff, cols: ne }, down: Mat { ty: down, rows: ne, cols: ff }, act: Act::SwiGlu }
    }

    /// Bytes that are small numbers in the K-quant types (no exponent bits set anywhere they matter).
    fn weights(m: &Mat, seed: usize) -> Vec<u8> {
        (0..m.bytes()).map(|i| ((i * 31 + seed * 17) % 60) as u8).collect()
    }

    #[test]
    fn rows_on_any_number_of_sockets_give_the_engine_s_own_answer() {
        for (ty, down) in [(GgmlType::Q4K, GgmlType::Q4K), (GgmlType::Q2K, GgmlType::Q4K)] {
            let sh = shape(ty, down);
            let raw: Vec<[Vec<u8>; 3]> = (0..5).map(|e| [weights(&sh.gate.unwrap(), e), weights(&sh.up, e + 9), weights(&sh.down, e + 5)]).collect();
            let parts = |e: usize| [&raw[e][0][..], &raw[e][1][..], &raw[e][2][..]];
            let xs: Vec<Vec<f32>> = (0..3).map(|t| (0..768).map(|i| ((i * 7 + t * 13) % 11) as f32 * 1e-3 - 5e-3).collect()).collect();
            let cut = |k: usize| -> Vec<(usize, Vec<usize>)> { (0..k).map(|i| (i, vec![i])).collect() };
            let m = |m: &Mat, b| QuantMat { ty: m.ty, rows: m.rows, cols: m.cols, bytes: b };
            for (sockets, bind) in [(crate::bank::sockets(), true), (cut(1), false), (cut(2), false), (cut(3), false)] {
                for threads in [1usize, 4] {
                    let pool = Arc::new(SpinPool::new(threads, Duration::from_millis(1)));
                    let mut b = RowBank::new(sh, 4, pool.clone(), sockets.clone(), bind).unwrap();
                    assert_eq!(b.fill((0..5).map(|e| ((7u16, e as u16), parts(e)))).unwrap(), 4, "room for four");
                    let mut back = Vec::new();
                    assert!(b.append((7, 2), &mut back) && !b.append((7, 4), &mut Vec::new()));
                    assert!(back == raw[2].concat(), "an expert's bytes do not survive the store");
                    // several inputs, one expert that is not held and comes with its bytes
                    let jobs: Vec<Job<'_>> = (0..7).map(|j| Job { key: (7, (j * 3 % 5) as u16), x: &xs[j % 3], bytes: Some(parts(j * 3 % 5)) }).collect();
                    let got = b.run(&jobs).unwrap();
                    for (j, y) in got.iter().enumerate() {
                        let p = parts(j * 3 % 5);
                        let mut want = vec![Vec::new()];
                        crate::spin::swiglu_batch_any(&pool, &[(m(&sh.gate.unwrap(), p[0]), m(&sh.up, p[1]), m(&sh.down, p[2]))], &xs[j % 3], &mut want);
                        assert_eq!(y, &want[0], "{ty:?}, {} sockets, {threads} threads, job {j}", sockets.len());
                    }
                    assert!(b.run(&[Job { key: (7, 4), x: &xs[0], bytes: None }]).is_err());
                    assert!(b.run(&[Job { key: (7, 0), x: &xs[0][1..], bytes: None }]).is_err());
                }
            }
        }
    }

    #[test]
    fn the_cut_follows_the_block_size() {
        let pool = Arc::new(SpinPool::new(2, Duration::ZERO));
        assert!(matches!(Store::new(shape(GgmlType::Q4K, GgmlType::Q4K), 1, &pool).unwrap(), Store::Rows(_)));
        assert!(matches!(Store::new(shape(GgmlType::Q8_0, GgmlType::Q8_0), 1, &pool).unwrap(), Store::Units(_)));
    }
}
