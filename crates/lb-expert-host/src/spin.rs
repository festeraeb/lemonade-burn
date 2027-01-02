//! A small spinning worker pool for the CPU-miss path (`LB_CPU_MISS`), and the batch expert
//! kernels that run on it.
//!
//! A decode token asks the CPU for a few experts in each of ~14 layers, 0.3-1 ms apart. A rayon
//! pool sleeps between those calls and pays a futex wake-up on every parallel region (and an expert
//! has several), which cost more than the matvec itself. Here the workers spin on one word
//! for a while after the last job (so consecutive layers of a token find them awake), then
//! block on a condvar so an idle server burns nothing (a wait that times out sleeps again).
//!
//! One `run` is one barrier: tasks are handed out through one atomic word, the caller works too, and `run` returns when every *task* is
//! done. It does not wait for a worker without one: a worker that the system took off its core (for the driver, the server, another
//! program) then holds up nobody. When it did wait for all of them, 20 threads on 20 CPUs took 9 times as long while answering as when
//! they were timed at load (c4, 2026-12-25, docs/QWEN4.md round 23).

use lb_gguf::kernels_f32x::dot_q4_0_f32x_at;
use lb_gguf::kernels_i8::{dot_q4_0_i8_at, quantize_act_q8, simd_level};
use lb_gguf::{GgmlType, QuantMat};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// No task to be had: the job is not published yet.
const CLOSED: u64 = u32::MAX as u64;

struct Shared {
    /// job number (high 32 bits) and its next task (low 32 bits, or `CLOSED`), in one word: who takes a task knows that the job it read is
    /// still the one that runs
    ticket: AtomicU64,
    n_tasks: AtomicUsize,
    /// tasks of the job that are done
    done: AtomicUsize,
    failed: AtomicBool,
    job_data: AtomicUsize,
    job_vt: AtomicUsize,
    /// workers that take part; the others sleep until this grows
    active: AtomicUsize,
    sleepers: AtomicUsize,
    stop: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
    parked: Condvar,
    spin_for: Duration,
}

pub struct SpinPool {
    shared: Arc<Shared>,
    n_workers: usize,
    // one caller at a time; the number of the last job
    gate: Mutex<u32>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

/// A pool that goes away takes its workers with it. Without this the workers of a dropped pool lived on, spinning
/// `spin_for` out of every `spin_for + 50 ms`: the pools `lb_qwen4::lane` tries at load (2 to 20 threads) left 61 of
/// them behind, an idle server used 6.6 cores, and the pool that answers was pushed off its cores (c4, 2026-12-23).
impl Drop for SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _l = self.shared.lock.lock().expect("lock");
            self.shared.cv.notify_all();
            self.shared.parked.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl SpinPool {
    /// `threads` counts the caller, so `threads - 1` workers are started.
    pub fn new(threads: usize, spin_for: Duration) -> Self {
        // Never more threads than CPUs this process may run on (`available_parallelism` reads the scheduler affinity and
        // cgroup quota on Linux): spinning workers beyond that fight each other for cores and the pool collapses
        // (measured on c4, 64 threads pinned to one NUMA node: 3 tok/s against 27).
        let allowed = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(threads).max(1);
        if threads > allowed {
            eprintln!("lb-expert-host: spin pool clamped from {threads} to {allowed} threads (process CPU affinity)");
        }
        Self::with_exactly(threads.min(allowed), spin_for)
    }

    /// One worker for every entry of `places`, each kept on the processors named there (a socket's), and the caller, which stays where the
    /// system runs it.
    pub fn placed(places: Vec<Vec<usize>>, spin_for: Duration) -> Self {
        Self::start(places.len(), places, spin_for)
    }

    fn with_exactly(threads: usize, spin_for: Duration) -> Self {
        Self::start(threads.saturating_sub(1), Vec::new(), spin_for)
    }

    fn start(n_workers: usize, places: Vec<Vec<usize>>, spin_for: Duration) -> Self {
        let shared = Arc::new(Shared {
            ticket: AtomicU64::new(CLOSED),
            n_tasks: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
            job_data: AtomicUsize::new(0),
            job_vt: AtomicUsize::new(0),
            active: AtomicUsize::new(n_workers),
            sleepers: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            parked: Condvar::new(),
            spin_for,
        });
        let workers = (0..n_workers)
            .map(|i| {
                let s = shared.clone();
                let cpus = places.get(i).cloned().unwrap_or_default();
                std::thread::Builder::new()
                    .name(format!("lb-spin-{i}"))
                    .spawn(move || {
                        keep_on(&cpus);
                        worker(s, i)
                    })
                    .expect("spawn spin worker")
            })
            .collect();
        Self { shared, n_workers, gate: Mutex::new(0), workers }
    }

    /// Threads that work on a job now, the caller among them.
    pub fn threads(&self) -> usize {
        self.shared.active.load(Ordering::Relaxed) + 1
    }

    /// From the next job on work with `threads` (at most as many as the pool was made with); the others sleep and leave their cores alone.
    pub fn set_threads(&self, threads: usize) {
        self.shared.active.store(threads.saturating_sub(1).min(self.n_workers), Ordering::SeqCst);
        let _l = self.shared.lock.lock().expect("lock");
        self.shared.parked.notify_all();
        self.shared.cv.notify_all();
    }

    /// Run `f(0..n_tasks)` across the pool and the caller; returns when all tasks are done. Panics when one of them did.
    pub fn run(&self, n_tasks: usize, f: &(dyn Fn(usize) + Sync)) {
        if n_tasks == 0 {
            return;
        }
        let s = &*self.shared;
        if n_tasks == 1 || s.active.load(Ordering::Relaxed) == 0 {
            (0..n_tasks).for_each(f);
            return;
        }
        assert!((n_tasks as u64) < CLOSED, "too many tasks for one job");
        let mut job = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        *job = job.wrapping_add(1);
        let tag = (*job as u64) << 32;
        // From here on nobody can take a task of the job before: its number is gone. Only then may what it said be overwritten (stores in
        // this order, `Release`: a late worker that reads a new value finds the old number gone when it tries to take a task).
        s.ticket.store(tag | CLOSED, Ordering::SeqCst);
        // SAFETY: the pointer is used only by who took a task, and this waits below until all of them are done, while `f` is borrowed.
        let (data, vt): (usize, usize) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), (usize, usize)>(f) };
        s.job_data.store(data, Ordering::Release);
        s.job_vt.store(vt, Ordering::Release);
        s.n_tasks.store(n_tasks, Ordering::Release);
        s.done.store(0, Ordering::Release);
        s.ticket.store(tag, Ordering::SeqCst);
        if s.sleepers.load(Ordering::SeqCst) > 0 {
            let _l = s.lock.lock().expect("lock");
            s.cv.notify_all();
        }
        s.work(*job);
        let mut spins = 0u32;
        while s.done.load(Ordering::Acquire) != n_tasks {
            spins = spins.wrapping_add(1);
            if spins % 512 == 0 {
                // the one we wait for may be waiting for this core
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
        if s.failed.swap(false, Ordering::Relaxed) {
            panic!("a task on the spin pool panicked");
        }
    }
}

impl Shared {
    /// Take and do tasks of job number `job` until there are none left (or it is over).
    fn work(&self, job: u32) {
        let f = (self.job_data.load(Ordering::Acquire), self.job_vt.load(Ordering::Acquire));
        let n = self.n_tasks.load(Ordering::Acquire) as u64;
        let mut t = self.ticket.load(Ordering::Acquire);
        while (t >> 32) as u32 == job && t & CLOSED < n {
            match self.ticket.compare_exchange_weak(t, t + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => {
                    // SAFETY: the task was taken under this job's number, so its `run` has not returned (it waits for this task): the closure
                    // lives, and what was read above belongs to it.
                    let f: &(dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<(usize, usize), &(dyn Fn(usize) + Sync)>(f) };
                    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f((t & CLOSED) as usize))).is_err() {
                        self.failed.store(true, Ordering::Relaxed);
                    }
                    self.done.fetch_add(1, Ordering::Release);
                    t = self.ticket.load(Ordering::Acquire);
                }
                Err(now) => t = now,
            }
        }
    }

    /// The number of a published job other than `seen`.
    fn news(&self, seen: u32) -> Option<u32> {
        let t = self.ticket.load(Ordering::SeqCst);
        ((t >> 32) as u32 != seen && t & CLOSED != CLOSED).then_some((t >> 32) as u32)
    }
}

/// Keep the calling thread on these processors (none given: wherever the system puts it).
fn keep_on(cpus: &[usize]) {
    if cpus.is_empty() {
        return;
    }
    crate::sys::keep_on(cpus);
}

fn worker(s: Arc<Shared>, me: usize) {
    let mut seen = 0u32;
    loop {
        // wait for a new job: spin, then block
        let mut t0: Option<Instant> = None;
        let mut spins = 0u32;
        loop {
            if s.stop.load(Ordering::Relaxed) {
                return;
            }
            if me >= s.active.load(Ordering::Relaxed) {
                let mut l = s.lock.lock().expect("lock");
                while me >= s.active.load(Ordering::SeqCst) && !s.stop.load(Ordering::SeqCst) {
                    l = s.parked.wait(l).expect("cv");
                }
                t0 = None;
                continue;
            }
            if let Some(job) = s.news(seen) {
                seen = job;
                break;
            }
            spins += 1;
            if spins & 255 == 0 {
                let t = *t0.get_or_insert_with(Instant::now);
                if t.elapsed() > s.spin_for {
                    let mut l = s.lock.lock().expect("lock");
                    s.sleepers.fetch_add(1, Ordering::SeqCst);
                    // asleep until there is a job or the pool ends: a wait that times out goes back to sleep, it does
                    // not start another round of spinning (that was `spin_for` of every `spin_for + 50 ms` on an idle pool)
                    while s.news(seen).is_none() && me < s.active.load(Ordering::SeqCst) && !s.stop.load(Ordering::SeqCst) {
                        l = s.cv.wait_timeout(l, Duration::from_millis(50)).expect("cv").0;
                    }
                    s.sleepers.fetch_sub(1, Ordering::SeqCst);
                    drop(l);
                    t0 = None;
                } else {
                    // a worker that only waits gives its core to whoever has something to do, such as the driver's thread
                    std::thread::yield_now();
                }
            } else {
                std::hint::spin_loop();
            }
        }
        s.work(seen);
    }
}

/// The process-wide pool: `LB_CPU_MISS_THREADS`, else `LB_THREADS`, else 20 threads.
pub fn global() -> &'static SpinPool {
    static P: OnceLock<SpinPool> = OnceLock::new();
    P.get_or_init(|| {
        let n = ["LB_CPU_MISS_THREADS", "LB_THREADS"].iter().find_map(|k| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok())).unwrap_or(20).max(1);
        let spin_ms = std::env::var("LB_CPU_MISS_SPIN_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(20u64);
        SpinPool::new(n, Duration::from_millis(spin_ms))
    })
}

struct Out(*mut f32);
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

/// One SwiGLU expert per entry of `mats` on the same activation row `x` (`m == 1`), all of them in
/// two barriers on `pool`: gate and up with the SiLU product, then down. `int8` picks the
/// int8-activation kernel (activations rounded to 8 bits) instead of the exact f32 one. Returns
/// one `n_embd` row per expert. All matrices must be Q4_0 (the caller checks).
pub fn swiglu_batch(pool: &SpinPool, mats: &[(QuantMat<'_>, QuantMat<'_>, QuantMat<'_>)], x: &[f32], int8: bool) -> Vec<Vec<f32>> {
    let level = simd_level();
    let n = mats.len();
    let (n_ff, n_embd) = (mats[0].0.rows, mats[0].2.rows);
    debug_assert!(mats.iter().all(|(g, u, d)| g.ty == GgmlType::Q4_0 && u.ty == GgmlType::Q4_0 && d.ty == GgmlType::Q4_0 && g.rows == n_ff && d.rows == n_embd));
    const CH: usize = 32;
    let mut h: Vec<Vec<f32>> = (0..n).map(|_| vec![0f32; n_ff]).collect();
    let hp: Vec<Out> = h.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
    let per1 = n_ff.div_ceil(CH);
    let xa = int8.then(|| quantize_act_q8(x));
    pool.run(n * per1, &|t| {
        let (j, c) = (t / per1, t % per1);
        let (g, u, _) = &mats[j];
        let (rbg, rbu) = (g.row_bytes(), u.row_bytes());
        for r in c * CH..((c + 1) * CH).min(n_ff) {
            let (gv, uv) = match &xa {
                Some(a) => (dot_q4_0_i8_at(level, &g.bytes[r * rbg..(r + 1) * rbg], a), dot_q4_0_i8_at(level, &u.bytes[r * rbu..(r + 1) * rbu], a)),
                None => (dot_q4_0_f32x_at(level, &g.bytes[r * rbg..(r + 1) * rbg], x), dot_q4_0_f32x_at(level, &u.bytes[r * rbu..(r + 1) * rbu], x)),
            };
            // SAFETY: each (expert, row) is written by exactly one task
            unsafe { *hp[j].0.add(r) = gv / (1.0 + (-gv).exp()) * uv };
        }
    });
    let ha: Vec<_> = if int8 { h.iter().map(|v| Some(quantize_act_q8(v))).collect() } else { vec![None; n] };
    let mut out: Vec<Vec<f32>> = (0..n).map(|_| vec![0f32; n_embd]).collect();
    let op: Vec<Out> = out.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
    let per2 = n_embd.div_ceil(CH);
    pool.run(n * per2, &|t| {
        let (j, c) = (t / per2, t % per2);
        let d = &mats[j].2;
        let rb = d.row_bytes();
        for r in c * CH..((c + 1) * CH).min(n_embd) {
            let row = &d.bytes[r * rb..(r + 1) * rb];
            let v = match &ha[j] {
                Some(a) => dot_q4_0_i8_at(level, row, a),
                None => dot_q4_0_f32x_at(level, row, &h[j]),
            };
            // SAFETY: each (expert, row) is written by exactly one task
            unsafe { *op[j].0.add(r) = v };
        }
    });
    out
}

/// As [`swiglu_batch`], for rows of any type: exact arithmetic (`lb_gguf::kernels_k`; types without a fast kernel are
/// dequantised row by row, which is slow and shows in a timing). `out[j]` receives expert `j`'s `n_embd` values.
pub fn swiglu_batch_any(pool: &SpinPool, mats: &[(QuantMat<'_>, QuantMat<'_>, QuantMat<'_>)], x: &[f32], out: &mut [Vec<f32>]) {
    let jobs: Vec<_> = mats.iter().map(|m| (*m, 0usize)).collect();
    swiglu_jobs(pool, &jobs, &[x], out)
}

/// Experts for several tokens at once: job `j` is an expert and the index in `xs` of the token it works on; `out[j]` its `n_embd` values.
pub fn swiglu_jobs(pool: &SpinPool, jobs: &[((QuantMat<'_>, QuantMat<'_>, QuantMat<'_>), usize)], xs: &[&[f32]], out: &mut [Vec<f32>]) {
    use lb_gguf::kernels_k::{dot_row, k_level, ActF32};
    let level = k_level();
    let n = jobs.len();
    if n == 0 {
        return;
    }
    let (n_ff, n_embd) = (jobs[0].0 .0.rows, jobs[0].0 .2.rows);
    assert!(out.len() >= n && jobs.iter().all(|((g, u, d), t)| g.rows == n_ff && u.rows == n_ff && d.rows == n_embd && d.cols == n_ff && g.cols == xs[*t].len()));
    if let Some(w) = lb_gguf::wave::get() {
        if jobs.iter().all(|((g, u, d), _)| [g, u, d].iter().all(|m| w.takes(m.ty, m.rows, m.cols))) {
            return wave_jobs(w, pool, false, jobs, xs, out);
        }
    }
    const CH: usize = 32;
    thread_local!(static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) });
    let need = jobs[0].0 .0.cols.max(n_ff);
    let with = |f: &mut dyn FnMut(&mut [f32])| {
        SCRATCH.with(|s| {
            let mut s = s.borrow_mut();
            if s.len() < need {
                s.resize(need, 0.0);
            }
            f(&mut s)
        })
    };
    let a: Vec<ActF32<'_>> = xs.iter().map(|x| ActF32::new(x)).collect();
    let mut h: Vec<Vec<f32>> = (0..n).map(|_| vec![0f32; n_ff]).collect();
    let hp: Vec<Out> = h.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
    let per1 = n_ff.div_ceil(CH);
    pool.run(n * per1, &|t| {
        let (j, c) = (t / per1, t % per1);
        let ((g, u, _), tok) = &jobs[j];
        let a = &a[*tok];
        let (rbg, rbu) = (g.row_bytes(), u.row_bytes());
        with(&mut |s| {
            for r in c * CH..((c + 1) * CH).min(n_ff) {
                let gv = dot_row(level, g.ty, &g.bytes[r * rbg..(r + 1) * rbg], a, s);
                let uv = dot_row(level, u.ty, &u.bytes[r * rbu..(r + 1) * rbu], a, s);
                // SAFETY: each (job, row) is written by exactly one task
                unsafe { *hp[j].0.add(r) = gv / (1.0 + (-gv).exp()) * uv };
            }
        });
    });
    let ha: Vec<ActF32<'_>> = h.iter().map(|v| ActF32::new(v)).collect();
    for v in out.iter_mut().take(n) {
        v.resize(n_embd, 0.0);
    }
    let op: Vec<Out> = out.iter_mut().take(n).map(|v| Out(v.as_mut_ptr())).collect();
    let per2 = n_embd.div_ceil(CH);
    pool.run(n * per2, &|t| {
        let (j, c) = (t / per2, t % per2);
        let d = &jobs[j].0 .2;
        let rb = d.row_bytes();
        with(&mut |s| {
            for r in c * CH..((c + 1) * CH).min(n_embd) {
                let v = dot_row(level, d.ty, &d.bytes[r * rb..(r + 1) * rb], &ha[j], s);
                // SAFETY: each (job, row) is written by exactly one task
                unsafe { *op[j].0.add(r) = v };
            }
        });
    });
}

/// [`swiglu_jobs`] sixteen rows at a time. Tokens that want the same expert go through it together: its weights are unpacked once for them.
/// `packed`: the experts' bytes are tiles ([`lb_gguf::wave::Wave::pack`]).
pub fn wave_jobs(w: &lb_gguf::wave::Wave, pool: &SpinPool, packed: bool, jobs: &[((QuantMat<'_>, QuantMat<'_>, QuantMat<'_>), usize)], xs: &[&[f32]], out: &mut [Vec<f32>]) {
    use lb_gguf::wave::{Acts, ROWS, TOKENS};
    /// hidden units, and rows of `down`, a task takes
    const UNITS: usize = 32;
    const DOWN: usize = 128;
    let (n_ff, n_embd, n_in) = (jobs[0].0 .0.rows, jobs[0].0 .2.rows, jobs[0].0 .0.cols);
    let rb = |m: &QuantMat<'_>| if packed { m.cols / 256 * lb_gguf::wave::tile(m.ty) / ROWS } else { m.row_bytes() };
    // jobs of one expert, at most TOKENS of them
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (j, ((g, ..), _)) in jobs.iter().enumerate() {
        let same = |q: &Vec<usize>| q.len() < TOKENS && std::ptr::eq(jobs[q[0]].0 .0.bytes.as_ptr(), g.bytes.as_ptr());
        match groups.iter_mut().rev().find(|q| same(q)) {
            Some(q) => q.push(j),
            None => groups.push(vec![j]),
        }
    }
    let flat: Vec<Vec<f32>> = groups.iter().map(|q| if q.len() == 1 { Vec::new() } else { q.iter().flat_map(|&j| xs[jobs[j].1].iter().copied()).collect() }).collect();
    let a: Vec<Acts<'_>> = groups.iter().zip(&flat).map(|(q, f)| Acts::new(if q.len() == 1 { xs[jobs[q[0]].1] } else { f }, q.len())).collect();
    let mut h: Vec<Vec<f32>> = groups.iter().map(|q| vec![0f32; q.len() * n_ff]).collect();
    let hp: Vec<Out> = h.iter_mut().map(|v| Out(v.as_mut_ptr())).collect();
    for v in out.iter_mut().take(jobs.len()) {
        v.resize(n_embd, 0.0);
    }
    let op: Vec<Out> = out.iter_mut().take(jobs.len()).map(|v| Out(v.as_mut_ptr())).collect();
    // `n` tokens' results, 16 rows of each in turn -> `to(token)`, each on its own
    let spread = |y: &[f32], n: usize, to: &dyn Fn(usize) -> *mut f32| {
        for (i, v) in y.chunks_exact(ROWS).enumerate() {
            // SAFETY: each (token, row) is written by exactly one task
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), to(i % n).add(i / n * ROWS), ROWS) };
        }
    };
    let per1 = n_ff.div_ceil(UNITS);
    pool.run(groups.len() * per1, &|t| {
        let (q, c) = (t / per1, t % per1);
        let ((g, u, _), n) = (&jobs[groups[q][0]].0, groups[q].len());
        let r = c * UNITS..((c + 1) * UNITS).min(n_ff);
        let of = |m: &QuantMat<'_>| rb(m) * r.start..rb(m) * r.end;
        let mut buf = [0f32; UNITS * TOKENS];
        let y = &mut buf[..n * r.len()];
        w.units((g.ty, &g.bytes[of(g)]), (u.ty, &u.bytes[of(u)]), packed, n_in, &a[q], y);
        // SAFETY: inside the group's `n * n_ff` hidden values
        spread(y, n, &|k| unsafe { hp[q].0.add(k * n_ff + r.start) });
    });
    let ha: Vec<Acts<'_>> = h.iter().zip(&groups).map(|(v, q)| Acts::new(v, q.len())).collect();
    let per2 = n_embd.div_ceil(DOWN);
    pool.run(groups.len() * per2, &|t| {
        let (q, c) = (t / per2, t % per2);
        let (d, n) = (&jobs[groups[q][0]].0 .2, groups[q].len());
        let r = c * DOWN..((c + 1) * DOWN).min(n_embd);
        let mut buf = [0f32; DOWN * TOKENS];
        let y = &mut buf[..n * r.len()];
        w.rows(d.ty, packed, &d.bytes[rb(d) * r.start..rb(d) * r.end], n_ff, &ha[q], y);
        // SAFETY: inside the token's own `n_embd` values
        spread(y, n, &|k| unsafe { op[groups[q][k]].0.add(r.start) });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jobs_of_several_tokens_match_one_token_at_a_time() {
        let pool = SpinPool::new(4, Duration::from_millis(1));
        let (ff, ne, k) = (64usize, 256usize, 3usize);
        let ty = lb_gguf::GgmlType::Q4K;
        let bytes = |rows: usize, cols: usize, seed: usize| -> Vec<u8> { (0..rows * ty.row_bytes(cols).unwrap()).map(|i| ((i * 31 + seed * 17) % 60) as u8).collect() };
        // a down matrix needs 256 columns a block: give the experts 256 hidden rows
        let ff = ff.max(256);
        let raw: Vec<[Vec<u8>; 3]> = (0..k).map(|e| [bytes(ff, ne, e), bytes(ff, ne, e + 9), bytes(ne, ff, e + 5)]).collect();
        let m = |b, rows, cols| QuantMat { ty, rows, cols, bytes: b };
        let mats: Vec<_> = raw.iter().map(|r| (m(&r[0][..], ff, ne), m(&r[1][..], ff, ne), m(&r[2][..], ne, ff))).collect();
        let xs: Vec<Vec<f32>> = (0..2).map(|t| (0..ne).map(|i| ((i * 7 + t * 13) % 11) as f32 * 1e-3 - 5e-3).collect()).collect();
        let jobs: Vec<_> = (0..2 * k).map(|j| (mats[j % k], j / k)).collect();
        let mut all = vec![Vec::new(); 2 * k];
        swiglu_jobs(&pool, &jobs, &[&xs[0], &xs[1]], &mut all);
        for t in 0..2 {
            let mut one = vec![Vec::new(); k];
            swiglu_batch_any(&pool, &mats, &xs[t], &mut one);
            for e in 0..k {
                assert_eq!(all[t * k + e].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), one[e].iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            }
        }
    }

    #[test]
    fn a_dropped_pool_ends_its_workers_and_an_idle_one_sleeps() {
        let pool = SpinPool::new(5, Duration::from_millis(1));
        let shared = pool.shared.clone();
        pool.run(8, &|_| {});
        assert_eq!(Arc::strong_count(&shared), 2 + 4, "the pool, this test and four workers hold the state");
        // idle: every worker is asleep soon after the spin time and stays asleep over several 50 ms timeouts
        std::thread::sleep(Duration::from_millis(30));
        for _ in 0..40 {
            assert_eq!(shared.sleepers.load(Ordering::SeqCst), 4, "an idle worker is awake");
            std::thread::sleep(Duration::from_millis(5));
        }
        // and still answers
        let hits = AtomicUsize::new(0);
        pool.run(64, &|_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 64);
        drop(pool);
        assert_eq!(Arc::strong_count(&shared), 1, "workers outlived their pool");
    }

    /// More threads than CPUs, jobs of changing size one right after another, the number of threads changed in between: every task is done
    /// once, by the job it belongs to, and none after its job returned (the closures' data lives on, so that such a call would be seen).
    #[test]
    fn a_worker_that_comes_late_does_nothing_to_the_next_job() {
        let allowed = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let pool = SpinPool::with_exactly((2 * allowed).min(48), Duration::from_micros(200));
        let wrong = AtomicUsize::new(0);
        let jobs: Vec<(AtomicBool, Vec<AtomicUsize>)> = (0..4000usize).map(|r| (AtomicBool::new(true), (0..2 + r * 7 % 61).map(|_| AtomicUsize::new(0)).collect())).collect();
        for (r, (alive, hits)) in jobs.iter().enumerate() {
            pool.run(hits.len(), &|t| {
                if !alive.load(Ordering::SeqCst) || t >= hits.len() {
                    wrong.fetch_add(1, Ordering::SeqCst);
                } else {
                    hits[t].fetch_add(1, Ordering::SeqCst);
                }
            });
            alive.store(false, Ordering::SeqCst);
            if r % 100 == 99 {
                pool.set_threads(1 + r / 100 * 5 % 48);
            }
        }
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(wrong.load(Ordering::SeqCst), 0);
        assert!(jobs.iter().all(|(_, h)| h.iter().all(|h| h.load(Ordering::SeqCst) == 1)));
    }

    #[test]
    fn fewer_threads_work_when_told_and_the_others_sleep() {
        let pool = SpinPool::with_exactly(6, Duration::from_millis(1));
        // every task waits until `want` threads have been seen (or two seconds): all that take part are counted, on a busy machine too
        let who = |pool: &SpinPool, want: usize| {
            let seen = Mutex::new(std::collections::HashSet::new());
            let t = Instant::now();
            pool.run(400, &|_| {
                seen.lock().unwrap().insert(std::thread::current().id());
                while seen.lock().unwrap().len() < want && t.elapsed() < Duration::from_secs(2) {
                    std::thread::sleep(Duration::from_micros(50));
                }
            });
            seen.into_inner().unwrap().len()
        };
        assert_eq!((pool.threads(), who(&pool, 6)), (6, 6));
        for n in [3, 1] {
            pool.set_threads(n);
            assert_eq!((pool.threads(), who(&pool, n)), (n, n));
        }
        pool.set_threads(99);
        assert_eq!((pool.threads(), who(&pool, 6)), (6, 6));
    }

    #[test]
    fn a_task_that_panics_fails_the_job_and_not_the_pool() {
        let pool = SpinPool::with_exactly(4, Duration::from_millis(1));
        let hits = AtomicUsize::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(64, &|t| {
                hits.fetch_add(1, Ordering::Relaxed);
                assert!(t != 17, "task 17, on purpose");
            })
        }));
        assert!(r.is_err());
        assert_eq!(hits.load(Ordering::Relaxed), 64, "the other tasks were done");
        pool.run(8, &|_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 72);
    }

    #[test]
    fn run_covers_every_task_once_across_many_barriers() {
        let pool = SpinPool::new(6, Duration::from_millis(1));
        for round in 0..200usize {
            let n = 1 + round % 97;
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|t| {
                hits[t].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "round {round}");
            if round % 50 == 0 {
                // let the workers go to sleep, then wake them
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    }
}
