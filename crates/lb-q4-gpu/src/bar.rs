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
        // SAFETY: as here
        unsafe { self.place.write(at, v) };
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
    /// Put `v` at element `at` (4 bytes each).
    ///
    /// # Safety
    /// Nothing on the card reads or writes these bytes meanwhile, and the launches that shall see them are submitted later.
    pub unsafe fn write<T: Copy>(&self, at: usize, v: &[T]) {
        let (o, n) = (at * 4, std::mem::size_of_val(v));
        assert!(o + n <= self.len, "a write of {n} bytes at {o} into a buffer of {} bytes", self.len);
        unsafe { copy_out(v.as_ptr() as *const u8, (self.base + o) as *mut u8, n) };
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A buffer launches write and the CPU looks at while the card works on: it lies in RAM and the card writes past its own cache. What a layer has
/// for the CPU is seen a microsecond after it is written; a read through the queue takes the end of a submission, a copy, an interrupt and the
/// library's bookkeeping. The launch that writes the last word begins when those that write the rest have ended.
pub struct Mail {
    pub h: Handle,
    place: Place,
    words: usize,
}

impl Mail {
    pub fn words(&self) -> usize {
        self.words
    }

    /// The word that says that the rest is there.
    pub fn seal(&self) -> usize {
        self.words - 1
    }

    /// Wait for the seal and break it, so that the next one can be waited for.
    pub fn wait(&self) -> Result<(), String> {
        // SAFETY: inside the buffer, which `place` holds; 4 bytes that are only ever read and written whole
        let seal = unsafe { &*((self.place.base + 4 * self.seal()) as *const std::sync::atomic::AtomicU32) };
        let t = std::time::Instant::now();
        let mut looks = 0u32;
        while seal.load(Ordering::Acquire) == 0 {
            std::hint::spin_loop();
            looks = looks.wrapping_add(1);
            if looks % 4096 == 0 {
                match t.elapsed().as_millis() {
                    0..5 => {}
                    5..20_000 => std::thread::sleep(std::time::Duration::from_micros(50)),
                    _ => return Err("the card has not answered for 20 seconds".into()),
                }
            }
        }
        seal.store(0, Ordering::Release);
        Ok(())
    }

    /// `n` floats from word `at` on, where they lie.
    ///
    /// # Safety
    /// After [`wait`](Self::wait) and before the next launch that writes the buffer is handed to the card; the slice is not used later.
    pub unsafe fn f32s(&self, at: usize, n: usize) -> &[f32] {
        assert!(at + n < self.words, "{n} floats at {at} of a buffer of {}", self.words);
        // SAFETY: inside the buffer, which `place` holds; nobody writes it meanwhile
        unsafe { std::slice::from_raw_parts((self.place.base as *const f32).add(at), n) }
    }

    /// `n` words from word `at` on, as they are now.
    pub fn read(&self, at: usize, n: usize) -> Vec<u32> {
        assert!(at + n <= self.words, "{n} words at {at} of a buffer of {}", self.words);
        // SAFETY: inside the buffer, which `place` holds
        (at..at + n).map(|i| unsafe { ((self.place.base + 4 * i) as *const u32).read_volatile() }).collect()
    }
}

impl Gpu {
    /// A buffer of at least `words` words and a seal for launches to write and the CPU to look at, or `None` where there is no such memory.
    pub fn mail(&self, words: usize) -> Option<Mail> {
        if self.is_cuda() {
            return None;
        }
        // (a size the allocator does not round)
        let words = (words + 1).next_multiple_of(64);
        cubecl::wgpu::next_is_watched(words as u64 * 4);
        let h = self.client.memory_persistent_allocation(words, |n| self.upload_u32(vec![0u32; n]));
        let place = self.place(&h)?;
        self.sync().ok()?;
        cubecl::wgpu::is_watched(place.base).then_some(Mail { h, place, words })
    }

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

    /// Milliseconds one of many writes of `bytes` takes, by the writes so far (before the first 64 MB: at 8 GB/s).
    pub fn ms(&self, bytes: usize) -> f64 {
        let (b, s) = self.totals();
        let rate = if b < 64 << 20 { 8e9 } else { b as f64 / s.max(1e-9) } * self.threads.len() as f64;
        bytes as f64 / rate * 1e3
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
