//! Writing into the card's memory from the CPU while the card works.
//!
//! A write through the queue (`Gpu::write_u32_with`) waits for the launches queued before it, holds up those after it, and costs the thread
//! that asks for it a buffer to put the bytes in. A card whose whole memory the CPU can reach (a large BAR; Vulkan with
//! `CUBECL_WGPU_BAR=1`) needs none of that: threads of their own put the bytes where they belong while the card computes and the caller goes on.
//!
//! The queue no longer orders such a write, so the caller does: from [`BarWriter::put`] until [`Put::done`] nothing on the card may use those
//! bytes, and only launches submitted after `done` see them (Vulkan makes what the host wrote before a submission visible to it).

use crate::store::Gpu;
use cubecl::server::Handle;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

type Server = cubecl::wgpu::WgpuServer<cubecl::wgpu::AutoCompiler>;

/// For an engine that waits for the card many times a token, before the first card is opened: card memory the CPU can write into, launches
/// handed over eight at a time, and a look for the end of a read before sleeping on it. (`CUBECL_WGPU_BAR`, `CUBECL_WGPU_MAX_TASKS` and
/// `CUBECL_WGPU_POLL_SPIN_US` win.)
pub fn prefer_direct() {
    cubecl::wgpu::prefer_mapped_card_memory(true);
    cubecl::wgpu::prefer_tasks_max(8);
    cubecl::wgpu::prefer_poll_spin(2000);
}

/// A buffer of the card that only the CPU writes, straight into the card's memory. The card's launches read it.
pub struct HostBuf {
    pub h: Handle,
    place: Place,
}

impl HostBuf {
    /// Put `v` at element `at` (4 bytes each).
    ///
    /// # Safety
    /// No launch that reads these bytes is queued or running: the ones that read them before have ended, the ones that shall see them are
    /// submitted later.
    pub unsafe fn write<T: Copy>(&self, at: usize, v: &[T]) {
        let (o, n) = (at * 4, std::mem::size_of_val(v));
        assert!(o + n <= self.place.len, "a write of {n} bytes at {o} into a buffer of {} bytes", self.place.len);
        unsafe { copy_out(v.as_ptr() as *const u8, (self.place.base + o) as *mut u8, n) };
    }
}

/// A buffer of the card as this process sees it. Holds the buffer where it is.
pub struct Place {
    base: usize,
    len: usize,
    _held: Box<dyn std::any::Any + Send + Sync>,
}

impl Place {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Gpu {
    /// Where the CPU reaches buffer `h`, or `None` when it cannot (CUDA, a small BAR, or `CUBECL_WGPU_BAR` not set).
    pub fn place(&self, h: &Handle) -> Option<Place> {
        if self.is_cuda() {
            return None;
        }
        let r = self.client.get_resource::<Server>(h.clone()).ok()?;
        let (base, len) = (r.resource().host_address()?, r.resource().size as usize);
        Some(Place { base, len, _held: Box::new(Mutex::new(r)) })
    }

    /// A buffer of `words` 4-byte values (zeros) for the CPU to write straight into, or `None` when it cannot reach the card's memory.
    pub fn host_buf(&self, words: usize) -> Option<HostBuf> {
        let h = self.client.memory_persistent_allocation(words, |n| self.upload_u32(vec![0u32; n]));
        let place = self.place(&h)?;
        self.sync().ok()?;
        Some(HostBuf { h, place })
    }
}

/// A write that was handed to a [`BarWriter`].
#[derive(Clone)]
pub struct Put(Arc<AtomicBool>);

impl Put {
    pub fn done(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

struct Job {
    dst: usize,
    /// (address, bytes) of the parts, each starting at a multiple of 4 bytes behind the one before
    parts: [(usize, usize); 3],
    done: Arc<AtomicBool>,
}

#[derive(Default)]
struct Queue {
    jobs: VecDeque<Job>,
    stop: bool,
}

struct Shared {
    q: Mutex<Queue>,
    cv: Condvar,
    /// jobs that are not done
    open: AtomicUsize,
    busy_ns: AtomicUsize,
    bytes: AtomicUsize,
}

/// Threads that copy into card memory. Dropping it finishes what was handed over.
pub struct BarWriter {
    s: Arc<Shared>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl BarWriter {
    pub fn new(threads: usize) -> Self {
        let s = Arc::new(Shared { q: Mutex::new(Queue::default()), cv: Condvar::new(), open: AtomicUsize::new(0), busy_ns: AtomicUsize::new(0), bytes: AtomicUsize::new(0) });
        let threads = (0..threads.max(1))
            .map(|i| {
                let s = s.clone();
                std::thread::Builder::new().name(format!("lb-bar-{i}")).spawn(move || work(&s)).expect("spawn a bar writer")
            })
            .collect();
        BarWriter { s, threads }
    }

    /// Copy `parts` one behind the other (each padded to 4 bytes, as the slots of an expert are laid out) to byte `at` of `place`.
    ///
    /// # Safety
    /// Until the write is done or this writer is dropped: `parts` stay where they are and do not change, `place` lives, and nothing on the
    /// card reads or writes those bytes.
    pub unsafe fn put(&self, place: &Place, at: usize, parts: [&[u8]; 3]) -> Put {
        let need: usize = parts.iter().map(|p| p.len().next_multiple_of(4)).sum();
        assert!(at + need <= place.len, "a write of {need} bytes at {at} into a buffer of {} bytes", place.len);
        let done = Arc::new(AtomicBool::new(false));
        self.s.open.fetch_add(1, Ordering::Relaxed);
        let job = Job { dst: place.base + at, parts: parts.map(|p| (p.as_ptr() as usize, p.len())), done: done.clone() };
        self.s.q.lock().expect("bar queue").jobs.push_back(job);
        self.s.cv.notify_one();
        Put(done)
    }

    /// Writes that were handed over and are not done.
    pub fn open(&self) -> usize {
        self.s.open.load(Ordering::Acquire)
    }

    /// Bytes written so far, and the seconds the threads worked on them.
    pub fn totals(&self) -> (usize, f64) {
        (self.s.bytes.load(Ordering::Relaxed), self.s.busy_ns.load(Ordering::Relaxed) as f64 / 1e9)
    }
}

impl Drop for BarWriter {
    fn drop(&mut self) {
        self.s.q.lock().expect("bar queue").stop = true;
        self.s.cv.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn work(s: &Shared) {
    loop {
        let job = {
            let mut q = s.q.lock().expect("bar queue");
            loop {
                if let Some(j) = q.jobs.pop_front() {
                    break j;
                }
                if q.stop {
                    return;
                }
                q = s.cv.wait(q).expect("bar queue");
            }
        };
        let t = std::time::Instant::now();
        let mut o = 0usize;
        for (p, n) in job.parts {
            // SAFETY: the caller of `put` keeps both sides alive and to itself until the job is done, and checked the length
            unsafe { copy_out(p as *const u8, (job.dst + o) as *mut u8, n) };
            o = (o + n).next_multiple_of(4);
        }
        s.busy_ns.fetch_add(t.elapsed().as_nanos() as usize, Ordering::Relaxed);
        s.bytes.fetch_add(o, Ordering::Relaxed);
        job.done.store(true, Ordering::Release);
        s.open.fetch_sub(1, Ordering::Release);
    }
}

/// Copy into write-combined memory: whole lines with stores that do not read what was there, then a fence, so the bytes have left this core
/// when it returns.
///
/// # Safety
/// `n` bytes readable at `s` and writable at `d`, not overlapping.
unsafe fn copy_out(s: *const u8, d: *mut u8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx") {
            return unsafe { copy_avx(s, d, n) };
        }
    }
    unsafe { core::ptr::copy_nonoverlapping(s, d, n) };
    std::sync::atomic::fence(Ordering::SeqCst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn copy_avx(s: *const u8, d: *mut u8, n: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let head = (d as usize).wrapping_neg() % 64;
        let mut i = head.min(n);
        core::ptr::copy_nonoverlapping(s, d, i);
        while i + 64 <= n {
            let a = _mm256_loadu_si256(s.add(i) as *const __m256i);
            let b = _mm256_loadu_si256(s.add(i + 32) as *const __m256i);
            _mm256_stream_si256(d.add(i) as *mut __m256i, a);
            _mm256_stream_si256(d.add(i + 32) as *mut __m256i, b);
            i += 64;
        }
        core::ptr::copy_nonoverlapping(s.add(i), d.add(i), n - i);
        _mm_sfence();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn place(v: &mut [u8]) -> Place {
        Place { base: v.as_mut_ptr() as usize, len: v.len(), _held: Box::new(()) }
    }

    #[test]
    fn three_parts_land_one_behind_the_other_whatever_their_length() {
        let w = BarWriter::new(2);
        let src: Vec<u8> = (0..20_000u32).map(|i| (i * 7 + 1) as u8).collect();
        for (at, l) in [(0usize, [64usize, 128, 4]), (3 * 4, [1, 2, 3]), (20, [5000, 4097, 9001]), (4, [0, 64, 0])] {
            let mut card = vec![0xEEu8; 24_000];
            let parts = [&src[1..1 + l[0]], &src[7..7 + l[1]], &src[100..100 + l[2]]];
            let p = place(&mut card);
            // SAFETY: both sides live until the wait below ends
            let put = unsafe { w.put(&p, at, parts) };
            while !put.done() {
                std::thread::yield_now();
            }
            let mut o = at;
            for b in parts {
                assert_eq!(&card[o..o + b.len()], b, "at {at}, {l:?}");
                o = (o + b.len()).next_multiple_of(4);
            }
            assert!(card[..at].iter().all(|&b| b == 0xEE) && card[o..].iter().all(|&b| b == 0xEE), "nothing else was written: at {at}, {l:?}");
        }
        assert_eq!(w.open(), 0);
    }

    #[test]
    fn dropping_the_writer_finishes_what_it_was_given() {
        let src = vec![5u8; 1 << 20];
        let mut card = vec![0u8; 16 << 20];
        let p = place(&mut card);
        let w = BarWriter::new(1);
        let puts: Vec<Put> = (0..16).map(|i| unsafe { w.put(&p, i << 20, [&src, &[], &[]]) }).collect();
        drop(w);
        assert!(puts.iter().all(Put::done));
        assert!(card.iter().all(|&b| b == 5));
    }

    #[test]
    #[should_panic(expected = "into a buffer of")]
    fn a_write_past_the_end_is_refused() {
        let mut card = vec![0u8; 100];
        let p = place(&mut card);
        let _ = unsafe { BarWriter::new(1).put(&p, 60, [&[1; 41], &[], &[]]) };
    }
}
