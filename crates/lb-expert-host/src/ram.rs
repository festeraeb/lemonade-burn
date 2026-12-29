//! RAM as a cache of the experts on a disk, kept by the engine itself: whole experts, and by how much they are used.
//!
//! The tier between the card, which holds the experts used most, and the mapped model file. The system's own file cache could do this job, but
//! it keeps pages, not experts, and a guess that was wrong pushes out what is in use: on c4, half of the experts beside the card and 8 GB of
//! RAM, 14 experts a token waited for the disk through it (docs/QWEN4.md round 23).
//!
//! * [`RamTier::new`] fills it with the experts used most of those that are not on the card.
//! * [`RamTier::need`]: what a layer needs and is not here is read at once by helper threads, past the file cache, into the place of the
//!   expert used least. [`RamTier::ready`] and [`RamTier::wait`] give the bytes.
//! * [`RamTier::guess`]: what a later layer may want is read ahead into a ring of places of its own. A wrong guess costs a read, never an
//!   expert that is in use; a right one stays.
//!
//! An expert is three byte ranges of the file (gate, up, down). Everything here is optional for the caller: what is not here is still in
//! the mapping.

use anyhow::{anyhow, bail, Result};
use std::collections::VecDeque;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

pub type Parts<'a> = [&'a [u8]; 3];
const NO: u32 = u32::MAX;
const PAGE: usize = 4096;

/// One part of a layer's experts: where expert 0's bytes are in the mapping and in the file, and the bytes of one expert.
struct Src {
    map: usize,
    per: usize,
    file: usize,
    at: u64,
}

#[derive(Default)]
struct Jobs {
    /// (place, part): what is needed now goes before what was guessed
    needed: VecDeque<(u32, u8)>,
    guessed: VecDeque<(u32, u8)>,
    /// guesses being read now
    guessing: usize,
    closed: bool,
}

/// When the disk was at work: the time in which at least one read was under way.
#[derive(Default)]
struct Busy {
    reads: usize,
    since: Option<Instant>,
    secs: f64,
}

/// What the helper threads see. A place is one expert's room; its key says which (`layer * n_expert + expert`).
struct Shared {
    mem: usize,
    mem_len: usize,
    off: Vec<usize>,
    class: Vec<u8>,
    area: Vec<[usize; 3]>,
    src: Vec<Option<[Src; 3]>>,
    n_expert: usize,
    key: Vec<AtomicU32>,
    /// parts nobody has begun to read, one bit each: whoever clears a bit reads that part
    todo: Vec<AtomicU8>,
    /// parts that are not there yet
    left: Vec<AtomicU8>,
    files: Vec<File>,
    direct: AtomicBool,
    bytes: AtomicU64,
    jobs: Mutex<Jobs>,
    more: Condvar,
    /// helpers that may read guesses at the same time: on a slow disk the others would make a needed read wait
    guessers: AtomicUsize,
    busy: Mutex<Busy>,
}

impl Shared {
    fn begin(&self) {
        let mut b = self.busy.lock().expect("expert store clock");
        b.reads += 1;
        b.since.get_or_insert_with(Instant::now);
    }

    fn end(&self) {
        let mut b = self.busy.lock().expect("expert store clock");
        b.reads -= 1;
        if b.reads == 0 {
            b.secs += b.since.take().map_or(0.0, |t| t.elapsed().as_secs_f64());
        }
    }

    fn busy_secs(&self) -> f64 {
        let b = self.busy.lock().expect("expert store clock");
        b.secs + b.since.map_or(0.0, |t| t.elapsed().as_secs_f64())
    }

    /// Where part `i` of the expert `key` lies in place `s`: (address of its first whole page, bytes before the part begins, its length).
    fn spot(&self, s: usize, key: usize, i: usize) -> (usize, usize, usize) {
        let src = &self.src[key / self.n_expert].as_ref().expect("a layer that is staged")[i];
        let skip = ((src.at + (key % self.n_expert * src.per) as u64) % PAGE as u64) as usize;
        (self.mem + self.off[s] + self.area[self.class[s] as usize][i], skip, src.per)
    }

    fn read(&self, s: usize, i: usize) {
        if self.todo[s].fetch_and(!(1u8 << i), AcqRel) & (1u8 << i) == 0 {
            return;
        }
        let key = self.key[s].load(Acquire) as usize;
        let src = &self.src[key / self.n_expert].as_ref().expect("a layer that is staged")[i];
        let e = key % self.n_expert;
        let (to, skip, per) = self.spot(s, key, i);
        self.begin();
        if !(self.direct.load(Relaxed) && self.pread(src, to, skip + per, src.at + (e * per) as u64 - skip as u64)) {
            if self.direct.swap(false, Relaxed) {
                eprintln!("expert store: this file cannot be read past the file cache, so it is read through the mapping");
            }
            // SAFETY: the mapping holds the expert; the place has room for it, and only the thread that cleared the bit writes there
            unsafe { std::ptr::copy_nonoverlapping((src.map + e * per) as *const u8, (to + skip) as *mut u8, per) };
        }
        self.end();
        self.bytes.fetch_add(per as u64, Relaxed);
        self.left[s].fetch_sub(1, Release);
    }

    /// `want` bytes from the page `from` of the file to `to`; false when the file gives fewer.
    fn pread(&self, src: &Src, to: usize, want: usize, from: u64) -> bool {
        let all = want.next_multiple_of(PAGE);
        let mut got = 0;
        while got < want {
            // SAFETY: `all` is within the part's area of the place (`new` rounds the areas up to whole pages)
            let r = unsafe { libc::pread(self.files[src.file].as_raw_fd(), (to + got) as *mut _, all - got, (from + got as u64) as i64) };
            if r <= 0 || (got + r as usize) < want && r as usize % PAGE != 0 {
                return false;
            }
            got += r as usize;
        }
        true
    }

    fn help(&self) {
        loop {
            let (guess, (s, i)) = {
                let mut j = self.jobs.lock().expect("expert store jobs");
                loop {
                    if let Some(x) = j.needed.pop_front() {
                        break (false, x);
                    }
                    if j.guessing < self.guessers.load(Relaxed) {
                        if let Some(x) = j.guessed.pop_front() {
                            j.guessing += 1;
                            break (true, x);
                        }
                    }
                    if j.closed {
                        return;
                    }
                    j = self.more.wait(j).expect("expert store jobs");
                }
            };
            self.read(s as usize, i as usize);
            if guess {
                let mut j = self.jobs.lock().expect("expert store jobs");
                j.guessing -= 1;
                if !j.guessed.is_empty() {
                    self.more.notify_one();
                }
            }
        }
    }
}

/// How much an expert `(layer, expert)` is used now; less than 0 when it is on the card.
pub type Heat<'h> = &'h dyn Fn(usize, usize) -> f32;

pub struct RamTier {
    sh: Arc<Shared>,
    helpers: Vec<std::thread::JoinHandle<()>>,
    class: Vec<usize>,
    /// key -> its place
    at: Vec<u32>,
    /// by class: the places that keep experts, and the ring for guesses (oldest first)
    main: Vec<Vec<u32>>,
    ring: Vec<VecDeque<u32>>,
    /// place -> where it is in `main`, `NO` = in the ring
    pos: Vec<u32>,
    /// by class: the experts used least when this was made, the coldest last
    cold: Vec<Vec<(f32, u32)>>,
    /// by layer: guesses for its coming turn that were not here: (kind of guess, expert, is it read)
    open: Vec<Vec<(usize, usize, bool)>>,
    /// keys of the experts whose bytes another thread reads ([`hold`](Self::hold)): their places are given to nobody
    held: Vec<usize>,
    /// by kind of guess, whatever the caller tells apart: how many were not here, and how many of those the layer used
    pub right: Vec<(u64, u64)>,
    /// a guess is read when its kind was right at least this often; `None`: as often as the disk is busy makes it worth ([`price`](Self::price))
    pub least: Option<f64>,
    /// how much of the time the disk was at work lately, and when that was looked at (time, seconds at work)
    load: f64,
    seen: (Instant, f64),
    pub tokens: u64,
    /// experts asked for, those that were not here in full, those of them that were on their way, those there was no place for
    pub needed: u64,
    pub late: u64,
    pub coming: u64,
    pub no_place: u64,
    /// experts read on a guess, and those of them that were used
    pub n_guess: u64,
    pub n_right: u64,
    /// nanoseconds the caller waited for the disk
    waited: AtomicU64,
}

/// Which file a mapped address belongs to: (path, inode, offset in the file).
fn file_of(ptr: usize) -> Option<(String, u64, u64)> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    maps.lines().find_map(|l| {
        let mut f = l.split_ascii_whitespace();
        let (a, b) = f.next()?.split_once('-')?;
        let (a, b) = (usize::from_str_radix(a, 16).ok()?, usize::from_str_radix(b, 16).ok()?);
        let off = u64::from_str_radix(f.nth(1)?, 16).ok()?;
        let ino: u64 = f.nth(1)?.parse().ok()?;
        (a..b).contains(&ptr).then(|| (l.splitn(6, char::is_whitespace).nth(5).unwrap_or("").trim().to_string(), ino, off + (ptr - a) as u64))
    })
}

impl RamTier {
    /// `layers[il]` = the three tensors of a layer's experts (`None`: its experts never come from here); `order` = the experts to start with,
    /// used most first; `bytes` = how much RAM all of it may take, `ring` places of it for guesses.
    pub fn new(layers: &[Option<Parts<'_>>], n_expert: usize, order: &[(usize, usize)], bytes: usize, ring: usize, kinds: usize, helpers: usize) -> Result<Self> {
        let t = Instant::now();
        let (mut files, mut names): (Vec<File>, Vec<(String, u64)>) = (Vec::new(), Vec::new());
        let mut classes: Vec<[usize; 3]> = Vec::new();
        let (mut src, mut class) = (Vec::new(), Vec::new());
        for l in layers {
            let Some(parts) = l else {
                src.push(None);
                class.push(usize::MAX);
                continue;
            };
            let per = parts.map(|p| p.len() / n_expert);
            class.push(classes.iter().position(|c| *c == per).unwrap_or_else(|| { classes.push(per); classes.len() - 1 }));
            let mut three = Vec::new();
            for p in parts {
                let (name, ino, at) = file_of(p.as_ptr() as usize).filter(|f| f.0.starts_with('/')).ok_or_else(|| anyhow!("the experts are not in a mapped file"))?;
                let file = match names.iter().position(|n| *n == (name.clone(), ino)) {
                    Some(i) => i,
                    None => {
                        let open = |flags| std::fs::OpenOptions::new().read(true).custom_flags(flags).open(&name);
                        let f = open(libc::O_DIRECT).or_else(|_| open(0))?;
                        if f.metadata()?.ino() != ino {
                            bail!("{name} is another file now than the one that is mapped");
                        }
                        names.push((name, ino));
                        files.push(f);
                        files.len() - 1
                    }
                };
                three.push(Src { map: p.as_ptr() as usize, per: p.len() / n_expert, file, at });
            }
            src.push(three.try_into().ok());
        }
        // a part begins anywhere in its first page: whole pages with room for that
        let room = |per: usize| (per + PAGE - 1).next_multiple_of(PAGE);
        let area: Vec<[usize; 3]> = classes.iter().map(|c| [0, room(c[0]), room(c[0]) + room(c[1])]).collect();
        let size: Vec<usize> = classes.iter().map(|c| c.iter().map(|&p| room(p)).sum()).collect();
        let n_layer = class.iter().filter(|&&c| c != usize::MAX).count().max(1);
        let rings: Vec<usize> = (0..classes.len()).map(|c| (ring * class.iter().filter(|&&x| x == c).count()).div_ceil(n_layer).max(8)).collect();
        let mut left = bytes.saturating_sub((0..classes.len()).map(|c| rings[c] * size[c]).sum());
        let start: Vec<&(usize, usize)> = order.iter().take_while(|(il, _)| { let b = size[class[*il]]; let fits = b <= left; left = left.saturating_sub(b); fits }).collect();
        if start.len() < 2 * n_expert {
            bail!("{:.1} GB of RAM hold {} experts, too few to be worth it", bytes as f64 / 1e9, start.len());
        }
        let (mut off, mut of, mut end) = (Vec::new(), Vec::new(), 0usize);
        let (mut main, mut ringv, mut pos) = (vec![Vec::new(); classes.len()], vec![VecDeque::new(); classes.len()], Vec::new());
        for c in start.iter().map(|x| class[x.0]) {
            pos.push(main[c].len() as u32);
            main[c].push(off.len() as u32);
            off.push(end);
            of.push(c as u8);
            end += size[c];
        }
        for c in 0..classes.len() {
            for _ in 0..rings[c] {
                pos.push(NO);
                ringv[c].push_back(off.len() as u32);
                off.push(end);
                of.push(c as u8);
                end += size[c];
            }
        }
        let n = off.len();
        // SAFETY: a new private mapping, written only through this module, unmapped when the last user of `Shared` goes
        let mem = unsafe { libc::mmap(std::ptr::null_mut(), end, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0) };
        if mem == libc::MAP_FAILED {
            bail!("no {:.1} GB of memory for the expert store", end as f64 / 1e9);
        }
        unsafe { libc::madvise(mem, end, libc::MADV_HUGEPAGE) };
        let atoms = |v: u8| (0..n).map(|_| AtomicU8::new(v)).collect::<Vec<_>>();
        let sh = Arc::new(Shared { mem: mem as usize, mem_len: end, off, class: of, area, src, n_expert, key: (0..n).map(|_| AtomicU32::new(NO)).collect(), todo: atoms(0), left: atoms(0), files, direct: AtomicBool::new(true), bytes: AtomicU64::new(0), jobs: Mutex::default(), more: Condvar::new(), guessers: AtomicUsize::new(helpers.max(1)), busy: Mutex::default() });
        let all = helpers.max(1);
        let helpers = (0..all).map(|_| { let s = sh.clone(); std::thread::spawn(move || s.help()) }).collect();
        let mut r = RamTier { sh, helpers, at: vec![NO; layers.len() * n_expert], cold: vec![Vec::new(); classes.len()], main, ring: ringv, pos, class, open: vec![Vec::new(); layers.len()], held: Vec::new(), right: vec![(0, 0); kinds], least: None, load: 0.0, seen: (t, 0.0), tokens: 0, needed: 0, late: 0, coming: 0, no_place: 0, n_guess: 0, n_right: 0, waited: AtomicU64::new(0) };
        let mut jobs = Vec::new();
        for (s, &&(il, e)) in start.iter().enumerate() {
            r.put(s as u32, (il * n_expert + e) as u32, &mut jobs);
        }
        r.hand_on(jobs, false);
        for s in 0..start.len() {
            while r.sh.left[s].load(Acquire) > 0 {
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
        }
        let read = r.sh.bytes.swap(0, Relaxed);
        r.seen = (Instant::now(), r.sh.busy_secs());
        // one expert's time from this disk: when a needed read would feel it, guesses are read one part at a time
        let one = r.seen.1 / start.len() as f64;
        if one > 1e-3 {
            r.sh.guessers.store(1, Relaxed);
        }
        eprintln!("expert store: RAM holds the {} experts used most of the {} that are not on the card and has {} places for guesses, {:.1} GB; read in {:.1} s ({:.1} GB/s, {:.2} ms an expert)", start.len(), order.len(), n - start.len(), end as f64 / 1e9, t.elapsed().as_secs_f64(), read as f64 / 1e9 / t.elapsed().as_secs_f64(), one * 1e3);
        Ok(r)
    }

    fn hand_on(&self, jobs: Vec<(u32, u8)>, guess: bool) {
        if !jobs.is_empty() {
            let mut j = self.sh.jobs.lock().expect("expert store jobs");
            if guess { j.guessed.extend(jobs) } else { j.needed.extend(jobs) }
            drop(j);
            self.sh.more.notify_all();
        }
    }

    /// Place `s`, which nobody uses, becomes the expert `key`'s.
    fn put(&mut self, s: u32, key: u32, jobs: &mut Vec<(u32, u8)>) {
        let i = s as usize;
        let old = self.sh.key[i].load(Relaxed);
        if old != NO && self.at[old as usize] == s {
            self.at[old as usize] = NO;
        }
        self.at[key as usize] = s;
        self.sh.key[i].store(key, Relaxed);
        self.sh.left[i].store(3, Relaxed);
        self.sh.todo[i].store(7, Release);
        jobs.extend((0..3).map(|p| (s, p)));
    }

    /// Take back what is not being read yet. False while a helper still writes into the place.
    fn stop(&mut self, s: u32) -> bool {
        let i = s as usize;
        let undone = self.sh.todo[i].swap(0, AcqRel).count_ones() as u8;
        if undone > 0 {
            self.sh.left[i].fetch_sub(undone, AcqRel);
            let key = self.sh.key[i].load(Relaxed) as usize;
            if self.at[key] == s {
                self.at[key] = NO;
            }
        }
        self.sh.left[i].load(Acquire) == 0
    }

    /// The place of the expert used least (and how much that is), none that `keep` names.
    fn coldest(&mut self, c: usize, heat: Heat<'_>, keep: &dyn Fn(usize) -> bool) -> Option<(u32, f32)> {
        let n = self.sh.n_expert;
        for again in [false, true] {
            while let Some((was, s)) = self.cold[c].pop() {
                let key = self.sh.key[s as usize].load(Relaxed) as usize;
                if self.pos[s as usize] == NO || keep(key) || self.held.contains(&key) {
                    continue;
                }
                let now = heat(key / n, key % n);
                if now <= was {
                    return Some((s, now));
                }
            }
            if !again {
                let mut v: Vec<(f32, u32)> = self.main[c].iter().map(|&s| { let key = self.sh.key[s as usize].load(Relaxed) as usize; (heat(key / n, key % n), s) }).collect();
                if v.len() > 256 {
                    v.select_nth_unstable_by(256, |a, b| a.0.total_cmp(&b.0));
                    v.truncate(256);
                }
                v.sort_by(|a, b| b.0.total_cmp(&a.0));
                self.cold[c] = v;
            }
        }
        None
    }

    /// The oldest place of the ring that can be used again.
    fn spare(&mut self, c: usize, keep: &dyn Fn(usize) -> bool) -> Option<u32> {
        for _ in 0..self.ring[c].len() {
            let s = self.ring[c].pop_front()?;
            self.ring[c].push_back(s);
            let key = self.sh.key[s as usize].load(Relaxed);
            if (key == NO || self.at[key as usize] != s || !keep(key as usize) && !self.held.contains(&(key as usize))) && self.stop(s) {
                return Some(s);
            }
        }
        None
    }

    /// Layer `il` begins to compute and needs `experts`, which are not on the card. What is not here is read, all of it at once. `plus`: how
    /// much warmer than `heat` says a needed expert is. Returns how many are not here in full.
    pub fn need(&mut self, il: usize, experts: &[usize], plus: f32, heat: Heat<'_>) -> usize {
        let (n, c) = (self.sh.n_expert, self.class[il]);
        let mut want = vec![false; n];
        experts.iter().for_each(|&e| want[e] = true);
        for (kind, e, read) in std::mem::take(&mut self.open[il]) {
            self.n_right += (read && want[e]) as u64;
            if let Some(r) = self.right.get_mut(kind) {
                r.0 += 1;
                r.1 += want[e] as u64;
            }
            // a wrong guess that is still in the queue is not read
            let s = self.at[il * n + e];
            if !want[e] && s != NO && self.pos[s as usize] == NO && self.sh.todo[s as usize].load(Relaxed) != 0 {
                self.stop(s);
            }
        }
        let keep = |key: usize| key / n == il && want[key % n];
        let (mut jobs, mut late) = (Vec::new(), 0);
        for &e in experts {
            let (key, h) = (il * n + e, heat(il, e) + plus);
            let s = self.at[key];
            if s != NO {
                if self.sh.left[s as usize].load(Acquire) > 0 {
                    late += 1;
                    self.coming += 1;
                    let todo = self.sh.todo[s as usize].load(Relaxed);
                    jobs.extend((0..3).filter(|p| todo >> p & 1 == 1).map(|p| (s, p)));
                }
                if self.pos[s as usize] == NO {
                    // a guess that was right stays, if it is used more than the one used least: the two change places
                    match self.coldest(c, heat, &keep) {
                        Some((v, cold)) if cold <= h => {
                            let i = self.pos[v as usize];
                            self.main[c][i as usize] = s;
                            self.pos[s as usize] = i;
                            self.pos[v as usize] = NO;
                            let r = self.ring[c].iter().position(|&x| x == s).expect("a place that is not in main is in the ring");
                            self.ring[c].remove(r);
                            self.ring[c].push_front(v);
                        }
                        Some((v, cold)) => self.cold[c].push((cold, v)),
                        None => {}
                    }
                }
                continue;
            }
            late += 1;
            let place = match self.coldest(c, heat, &keep) {
                Some((s, cold)) if cold <= h => Some(s),
                Some((s, cold)) => {
                    self.cold[c].push((cold, s));
                    self.spare(c, &keep)
                }
                None => self.spare(c, &keep),
            };
            match place {
                Some(s) => self.put(s, key as u32, &mut jobs),
                None => self.no_place += 1,
            }
        }
        self.needed += experts.len() as u64;
        self.late += late as u64;
        self.hand_on(jobs, false);
        late
    }

    /// How often guesses of this kind were right so far (one of one before any was seen: each kind is tried).
    pub fn share_right(&self, kind: usize) -> f64 {
        self.right.get(kind).map_or(1.0, |&(n, r)| (r + 1) as f64 / (n + 1) as f64)
    }

    /// How often a guess must be right to be worth its read. A right one saves the wait for that read; a wrong one makes another read wait, as
    /// often as there is one, which is how busy the disk is: worth it from `p = busy * (1 - p)` up. An idle disk reads nearly every guess, one
    /// that never rests only those that are right more often than not.
    fn price(&mut self) -> f64 {
        let s = self.seen.0.elapsed().as_secs_f64();
        if s > 0.02 {
            let work = self.sh.busy_secs();
            let now = ((work - self.seen.1) / s).clamp(0.0, 1.0);
            self.load += (now - self.load) * (s / 0.5).min(1.0);
            self.seen = (Instant::now(), work);
        }
        self.load / (1.0 + self.load)
    }

    /// Helpers that may read guesses at the same time.
    pub fn guessers(&self, n: usize) {
        self.sh.guessers.store(n.max(1), Relaxed);
    }

    /// Layer `il` may want these experts (kind of guess, expert), which are not on the card: what is not here is read ahead.
    pub fn guess(&mut self, il: usize, named: impl IntoIterator<Item = (usize, usize)>) {
        let (n, c) = (self.sh.n_expert, self.class[il]);
        let least = self.least.unwrap_or_else(|| self.price());
        let mut jobs = Vec::new();
        for (kind, e) in named {
            if self.at[il * n + e] != NO {
                continue;
            }
            // never the place of another guess for the same layer: that one is as likely to be wanted
            let place = if self.share_right(kind) < least { None } else { self.spare(c, &|key| key / n == il) };
            self.open[il].push((kind, e, place.is_some()));
            if let Some(s) = place {
                self.put(s, (il * n + e) as u32, &mut jobs);
                self.n_guess += 1;
            }
        }
        self.hand_on(jobs, true);
    }

    /// The card has this expert now: its place here is the first to be used again.
    pub fn on_card(&mut self, il: usize, e: usize) {
        let s = self.at[il * self.sh.n_expert + e];
        if s != NO && self.pos[s as usize] != NO {
            self.cold[self.class[il]].push((-1.0, s));
        }
    }

    /// The bytes [`ready`](Self::ready) gave for this expert are read by another thread until [`release`](Self::release): they stay.
    pub fn hold(&mut self, il: usize, e: usize) {
        self.held.push(il * self.sh.n_expert + e);
    }

    pub fn release(&mut self, il: usize, e: usize) {
        let key = il * self.sh.n_expert + e;
        if let Some(i) = self.held.iter().position(|&k| k == key) {
            self.held.swap_remove(i);
        }
    }

    /// Is the expert here or on its way?
    pub fn has(&self, il: usize, e: usize) -> bool {
        self.at[il * self.sh.n_expert + e] != NO
    }

    /// The bytes of an expert that is here in full.
    pub fn ready(&self, il: usize, e: usize) -> Option<Parts<'_>> {
        let key = il * self.sh.n_expert + e;
        let s = self.at[key];
        if s == NO || self.sh.left[s as usize].load(Acquire) > 0 {
            return None;
        }
        Some([0, 1, 2].map(|i| {
            let (at, skip, per) = self.sh.spot(s as usize, key, i);
            // SAFETY: all parts have been read (`left` is 0), and nothing writes this place until `put` gives it to another expert, which
            // needs `&mut self`
            unsafe { std::slice::from_raw_parts((at + skip) as *const u8, per) }
        }))
    }

    /// As [`ready`](Self::ready), after waiting for the disk; `None` when the expert has no place here.
    pub fn wait(&self, il: usize, e: usize) -> Option<Parts<'_>> {
        if self.has(il, e) && self.ready(il, e).is_none() {
            self.wait_for(|| self.ready(il, e).is_some());
        }
        self.ready(il, e)
    }

    /// Of the experts `todo` of layer `il`: those that are here in full, as soon as one is; the others stay in `todo`, on their way from the
    /// disk. Only when all that are left have no place here are those returned, with `true`: the mapped file has them.
    pub fn next<T: Copy>(&self, il: usize, todo: &mut Vec<T>, id: impl Fn(T) -> usize) -> (Vec<T>, bool) {
        if !todo.iter().any(|&x| self.has(il, id(x))) {
            return (std::mem::take(todo), true);
        }
        if !todo.iter().any(|&x| self.ready(il, id(x)).is_some()) {
            self.wait_for(|| todo.iter().any(|&x| self.ready(il, id(x)).is_some()));
        }
        let (now, later) = todo.iter().partition(|&&x| self.ready(il, id(x)).is_some());
        *todo = later;
        (now, false)
    }

    fn wait_for(&self, done: impl Fn() -> bool) {
        let t = Instant::now();
        let mut spins = 0u32;
        while !done() {
            spins = spins.wrapping_add(1);
            if spins % 512 == 0 { std::thread::yield_now() } else { std::hint::spin_loop() }
        }
        self.waited.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
    }

    /// Seconds the caller waited for the disk so far.
    pub fn wait_s(&self) -> f64 {
        self.waited.load(Relaxed) as f64 / 1e9
    }

    /// By kind of guess: how often it was right, and how many a token there were.
    pub fn kinds(&self) -> String {
        let t = self.tokens.max(1) as f64;
        self.right.iter().enumerate().filter(|(_, r)| r.0 > 0).map(|(k, &(n, r))| format!("{k}: {:.0}% of {:.2}", 100.0 * r as f64 / n as f64, n as f64 / t)).collect::<Vec<_>>().join(", ")
    }

    pub fn report(&self) -> String {
        let t = self.tokens.max(1) as f64;
        let guesses = if self.right.iter().all(|r| r.0 == 0) { String::new() } else { format!("; {:.1} read on a guess, {:.0}% of those were used; the disk is at work {:.0}% of the time", self.n_guess as f64 / t, 100.0 * self.n_right as f64 / self.n_guess.max(1) as f64, 100.0 * self.load) };
        format!("staged: a token needs {:.1} experts that are not on the card, {:.2} of them not in RAM yet ({:.2} on their way, {:.2} without a place), waits {:.2} ms for them; {:.1} MB read{guesses}", self.needed as f64 / t, self.late as f64 / t, self.coming as f64 / t, self.no_place as f64 / t, self.wait_s() * 1e3 / t, self.sh.bytes.load(Relaxed) as f64 / 1e6 / t)
    }
}

impl Drop for RamTier {
    fn drop(&mut self) {
        // the helpers hold addresses of the mapped file: none may be left when it goes
        if let Ok(mut j) = self.sh.jobs.lock() {
            j.closed = true;
            j.guessed.clear();
            j.needed.clear();
        }
        self.sh.more.notify_all();
        for h in self.helpers.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: made in `new`; no thread and no slice is left (slices borrow the `RamTier`)
        unsafe { libc::munmap(self.mem as *mut _, self.mem_len) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    struct Model {
        map: *mut libc::c_void,
        len: usize,
        path: std::path::PathBuf,
        per: [usize; 3],
        layers: usize,
    }
    const N: usize = 32;
    /// whole pages for the three parts, each with room to begin anywhere in its first page
    const PLACE: usize = 12_288 + 12_288 + 16_384;
    impl Model {
        /// A file of `layers` x 3 tensors of 32 experts, every byte from its place in the file; parts of odd sizes, nothing on a page border.
        fn new(name: &str, layers: usize) -> Self {
            let per = [5_003usize, 7_001, 9_007];
            let len = 77 + layers * N * per.iter().sum::<usize>();
            let dir = std::env::var("CARGO_TARGET_DIR").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
            let path = dir.join(format!("lb-ram-test-{name}-{}", std::process::id()));
            let bytes: Vec<u8> = (0..len).map(|i| (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3]).collect();
            let mut f = File::create_new(&path).unwrap();
            f.write_all(&bytes).unwrap();
            f.sync_all().unwrap();
            let f = File::open(&path).unwrap();
            let map = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, f.as_raw_fd(), 0) };
            assert_ne!(map, libc::MAP_FAILED);
            Model { map, len, path, per, layers }
        }
        fn layer(&self, il: usize) -> Parts<'_> {
            let all = unsafe { std::slice::from_raw_parts(self.map as *const u8, self.len) };
            let mut at = 77 + il * N * self.per.iter().sum::<usize>();
            self.per.map(|p| { at += N * p; &all[at - N * p..at] })
        }
        fn expert(&self, il: usize, e: usize) -> Parts<'_> {
            let l = self.layer(il);
            [0, 1, 2].map(|i| &l[i][e * self.per[i]..(e + 1) * self.per[i]])
        }
        fn tier(&self, bytes: usize, ring: usize) -> RamTier {
            let layers: Vec<_> = (0..self.layers).map(|il| Some(self.layer(il))).collect();
            let order: Vec<(usize, usize)> = (0..N).flat_map(|e| (0..self.layers).map(move |il| (il, e))).collect();
            RamTier::new(&layers, N, &order, bytes, ring, 8, 3).unwrap()
        }
    }
    impl Drop for Model {
        fn drop(&mut self) {
            unsafe { libc::munmap(self.map, self.len) };
            let _ = std::fs::remove_file(&self.path);
        }
    }

    /// Thousands of layers' needs and guesses in an order nobody planned: every expert handed out has exactly the file's bytes.
    #[test]
    fn the_bytes_are_always_the_files() {
        let m = Model::new("bytes", 6);
        let mut r = m.tier(100 * PLACE, 12);
        let mut heat = vec![0f32; 6 * N];
        let mut x = 88172645463325252u64;
        let mut rnd = |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % n as u64) as usize };
        let mut from_disk = 0;
        for token in 0..1500 {
            heat.iter_mut().for_each(|h| *h *= 0.97);
            for il in 0..6 {
                let hot = (token / 300 + il) % 8;
                let mut used: Vec<usize> = (0..4).map(|_| if rnd(4) > 0 { (hot + rnd(9)) % N } else { rnd(N) }).collect();
                used.sort_unstable();
                used.dedup();
                let h = heat.clone();
                from_disk += r.need(il, &used, 1.0, &|il, e| h[il * N + e]);
                used.iter().for_each(|&e| heat[il * N + e] += 1.0);
                let t = (il + 2) % 6;
                r.guess(t, (0..6).map(|k| (k, (hot + 2 + rnd(12)) % N)).collect::<Vec<_>>());
                for &e in &used {
                    if let Some(p) = r.wait(il, e) {
                        assert_eq!(p, m.expert(il, e), "token {token}, layer {il}, expert {e}");
                    }
                }
                if rnd(20) == 0 {
                    r.on_card(il, used[0]);
                }
            }
        }
        assert!(from_disk > 500, "this must have been a test of the disk: {from_disk}");
        assert!(r.no_place < 10, "{}", r.report());
        assert!(r.sh.direct.load(Relaxed) || cfg!(not(target_os = "linux")), "read past the file cache");
        // every place belongs to exactly one list, and the tables agree
        for c in 0..r.main.len() {
            for (i, &s) in r.main[c].iter().enumerate() {
                assert_eq!(r.pos[s as usize], i as u32);
                assert!(!r.ring[c].contains(&s));
            }
        }
        for (key, &s) in r.at.iter().enumerate() {
            assert!(s == NO || r.sh.key[s as usize].load(Relaxed) as usize == key);
        }
    }

    #[test]
    fn what_is_used_stays_and_wrong_guesses_push_out_nothing() {
        let m = Model::new("stays", 4);
        // room for half of the experts, the lowest numbers of every layer
        let mut r = m.tier(76 * PLACE, 12);
        let start = r.main.iter().map(|v| v.len()).sum::<usize>();
        assert_eq!(start, 64);
        assert!(r.ready(0, 0).is_some() && r.has(3, 15) && !r.has(0, 20));
        let warm = |_: usize, e: usize| if e < 16 { 5.0 } else { 0.0 };
        for round in 0..50 {
            for il in 0..4 {
                r.guess(il, (0..8).map(|k| (k, 16 + (round + k) % 16)));
                assert_eq!(r.need(il, &[1, 2], 1.0, &warm), 0, "what was here is still here");
            }
        }
        assert_eq!((r.right[0].1, r.late), (0, 0));
        assert!((0..4).all(|il| (0..16).all(|e| r.has(il, e))));
        // a needed expert that is not used more than those here goes through the ring; one that is takes the place of the least used
        let had = r.wait(0, 20).is_some();
        assert_eq!(r.need(0, &[20], 1.0, &warm), !had as usize);
        assert!(r.wait(0, 20).is_some_and(|p| p == m.expert(0, 20)));
        assert_eq!(r.pos[r.at[20] as usize], NO);
        assert_eq!(r.need(0, &[1, 21, 22], 0.0, &warm), 2);
        // what is here comes first, then what the disk brings, then what has no place
        let mut todo = vec![21usize, 1, 22];
        assert!(r.next(0, &mut todo, |e| e).0.contains(&1));
        while !todo.is_empty() {
            assert!(!r.next(0, &mut todo, |e| e).1);
        }
        assert_eq!(r.next(0, &mut vec![29usize], |e| e), (vec![29], true));
        r.need(0, &[21], 9.0, &warm);
        assert!(r.pos[r.at[21] as usize] != NO && r.wait(0, 21).is_some_and(|p| p == m.expert(0, 21)));
        // a guess that is right is used from where it is, and stays when it is warm enough. This kind was wrong 400 times: on a busy disk its price
        // would refuse it, and the loop below would wait for a read nobody asked for
        r.least = Some(0.0);
        r.guess(1, [(0, 30)]);
        assert!(r.has(1, 30), "the guess has a place");
        while r.ready(1, 30).is_none() {
            std::thread::yield_now();
        }
        assert_eq!(r.need(1, &[30], 9.0, &warm), 0);
        assert!(r.pos[r.at[N + 30] as usize] != NO);
        assert_eq!(r.right[0].1, 1);
    }

    #[test]
    fn too_little_ram_is_refused() {
        let m = Model::new("small", 4);
        let layers: Vec<_> = (0..4).map(|il| Some(m.layer(il))).collect();
        assert!(RamTier::new(&layers, N, &[(0, 0), (0, 1)], 1 << 20, 4, 8, 1).is_err());
    }
}
