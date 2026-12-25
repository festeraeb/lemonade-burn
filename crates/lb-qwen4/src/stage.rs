//! RAM between the card and the disk, for a model whose experts do not all fit in RAM ([`lb_expert_host::ram::RamTier`] keeps them; here is
//! when and how the engine uses it), and the few questions to the system that go with it.
//!
//! The card holds the experts used most, RAM the next, the disk the rest. A layer's own router, run a few layers before its turn, names the
//! experts it may want; those on the disk are read ahead.
//!
//! - `LB_Q4_RAM_MB`: RAM for experts that are not on the card. Not set: only when they do not all fit in the RAM that is free, and then that
//!   much; `0` = never (the mapped file and the system's file cache).
//! - `LB_Q4_STAGE`: layers ahead a guess is made, `2` or `4,3`; `0` = no guesses. `LB_Q4_STAGE_BEST` guesses a layer (16, at most 32).
//!   One is read when guesses like it were right often enough for how busy the disk is, or at least `LB_Q4_STAGE_P` of the time.
//! - `LB_Q4_RAM_CHECK=1` compares every expert that comes from RAM with the file (slow; for tests).
//! - `LB_Q4_STAGE_RING` places for them (96), `LB_Q4_STAGE_THREADS` readers (8), `LB_Q4_STAGE_GUESSERS` of them for guesses (all; 1 on a slow disk).

use lb_expert_host::ram::{Parts, RamTier};
use rayon::prelude::*;

const PAGE: usize = 4096;

/// Kinds of guesses: by how far the router's early answer puts the expert before (or behind) the last one it would choose. (Telling them apart by
/// how much the expert was used lately as well was tried: it does say more, but no run was faster for it.)
pub const KINDS: usize = 32;

/// `p` = the early probability of a named expert, `last` = that of the last one the router would choose. Steps are finest around `p = last`,
/// where most guesses are.
pub fn kind(p: f32, last: f32) -> usize {
    let lead = (p / last.max(1e-30)).max(1e-30).ln();
    ((lead.abs().sqrt() * 8.0).copysign(lead).round() as isize + KINDS as isize / 2).clamp(0, KINDS as isize - 1) as usize
}

/// Are all pages under `b` in RAM? `true` where the system cannot say (then nothing is asked for).
#[cfg(target_os = "linux")]
fn in_ram(b: &[u8]) -> bool {
    let at = b.as_ptr() as usize & !(PAGE - 1);
    let mut v = [0u8; 64];
    let n = (b.as_ptr() as usize + b.len() - at).div_ceil(PAGE).min(v.len());
    // SAFETY: `at` is page-aligned, `v` has a byte for each page asked about; an unmapped range is an error, not a fault
    unsafe { libc::mincore(at as *mut _, n * PAGE, v.as_mut_ptr() as *mut _) != 0 || v[..n].iter().all(|p| p & 1 == 1) }
}
#[cfg(not(target_os = "linux"))]
fn in_ram(_: &[u8]) -> bool {
    true
}

/// Rows of a mapped table that are only on the disk, asked for all at once: many rows then cost one wait, not one each.
pub fn ask_rows<'a>(rows: impl Iterator<Item = &'a [u8]>) {
    for b in rows.filter(|b| !in_ram(b)) {
        #[cfg(target_os = "linux")]
        {
            let at = b.as_ptr() as usize & !(PAGE - 1);
            // SAFETY: advice on a read-only mapping changes no data
            unsafe { libc::madvise(at as *mut _, b.as_ptr() as usize + b.len() - at, libc::MADV_WILLNEED) };
        }
        #[cfg(not(target_os = "linux"))]
        let _ = b;
    }
}

/// Give up the copy in RAM of the whole pages inside `b` (pages another program has mapped stay).
#[cfg(target_os = "linux")]
fn give_up(b: &[u8]) {
    let (a, z) = ((b.as_ptr() as usize).next_multiple_of(PAGE), (b.as_ptr() as usize + b.len()) & !(PAGE - 1));
    if z > a {
        // SAFETY: advice on a read-only mapping; the pages come from the file again when they are read
        unsafe { libc::madvise(a as *mut _, z - a, libc::MADV_PAGEOUT) };
    }
}
#[cfg(not(target_os = "linux"))]
fn give_up(_: &[u8]) {}

/// How often this program had to wait for a page from the disk so far.
pub fn disk_waits() -> u64 {
    #[cfg(target_os = "linux")]
    {
        // SAFETY: a plain struct of numbers, filled by the call
        let mut u: libc::rusage = unsafe { std::mem::zeroed() };
        if unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) } == 0 {
            return u.ru_majflt as u64;
        }
    }
    0
}

/// Bytes of RAM this program can still fill: what the machine has free or can give up at once, or less if its control group has a limit.
pub fn room() -> usize {
    let num = |s: &str, k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<usize>().ok());
    let mut least = std::fs::read_to_string("/proc/meminfo").ok().and_then(|m| num(&m, "MemAvailable:")).map_or(usize::MAX, |kb| kb << 10);
    let own = std::fs::read_to_string("/proc/self/cgroup").ok().and_then(|c| c.lines().find_map(|l| l.strip_prefix("0::").map(str::to_string))).unwrap_or_default();
    let mut at = std::path::PathBuf::from("/sys/fs/cgroup").join(own.trim_start_matches('/'));
    while at.starts_with("/sys/fs/cgroup") {
        let get = |f: &str| std::fs::read_to_string(at.join(f)).unwrap_or_default();
        if let (Ok(max), Ok(now)) = (get("memory.max").trim().parse::<usize>(), get("memory.current").trim().parse::<usize>()) {
            let st = get("memory.stat");
            let file = num(&st, "inactive_file ").unwrap_or(0) + num(&st, "active_file ").unwrap_or(0);
            least = least.min((max + file).saturating_sub(now));
        }
        if !at.pop() {
            break;
        }
    }
    least
}

pub struct Stage {
    pub ram: RamTier,
    /// layers ahead a guess is made, farthest first; empty: no guesses
    pub ahead: Vec<usize>,
    /// guesses a layer
    pub best: usize,
    check: bool,
}

impl Stage {
    /// `layers[il]` = the experts' three tensors (`None`: none of them ever come from RAM), `order` = the experts that are not on the card, used
    /// most first, `off` their bytes, `on_card` = those that are.
    pub fn open(layers: &[Option<Parts<'_>>], n_expert: usize, order: &[(usize, usize)], off: usize, on_card: &[Parts<'_>]) -> Option<Self> {
        let num = |n: &str| std::env::var(n).ok().and_then(|v| v.trim().parse::<usize>().ok());
        let bytes = match num("LB_Q4_RAM_MB") {
            Some(0) => return None,
            Some(mb) => mb * 1_000_000,
            None => {
                let room = room();
                if off == 0 || off + (off / 10).max(1 << 30) <= room {
                    return None;
                }
                eprintln!("qwen4 device: {:.1} GB of experts are not on the card, RAM has room for {:.1} GB: the rest stays on the disk (LB_Q4_RAM_MB)", off as f64 / 1e9, room as f64 / 1e9);
                room.saturating_sub((room / 8).max(1 << 30))
            }
        };
        // the load read what the card now has through the file cache: that room is wanted
        on_card.par_iter().flatten_iter().for_each(|b| give_up(b));
        let mut ahead: Vec<usize> = std::env::var("LB_Q4_STAGE").unwrap_or_else(|_| "2".into()).split(',').filter_map(|x| x.trim().parse().ok()).filter(|&d| d > 0).collect();
        ahead.sort_unstable_by(|a, b| b.cmp(a));
        let best = num("LB_Q4_STAGE_BEST").unwrap_or(16).clamp(1, 32);
        match RamTier::new(layers, n_expert, order, bytes, num("LB_Q4_STAGE_RING").unwrap_or(96), KINDS, num("LB_Q4_STAGE_THREADS").unwrap_or(8)) {
            Ok(mut ram) => {
                ram.least = std::env::var("LB_Q4_STAGE_P").ok().and_then(|v| v.parse().ok());
                if let Some(n) = num("LB_Q4_STAGE_GUESSERS") {
                    ram.guessers(n);
                }
                Some(Stage { ram, ahead, best, check: std::env::var_os("LB_Q4_RAM_CHECK").is_some() })
            }
            Err(e) => {
                eprintln!("qwen4 device: no expert store in RAM, the system's file cache does it: {e:#}");
                None
            }
        }
    }

    /// The bytes of expert `e` of layer `il`, after the disk if need be; `None` when it has no place here. `file` = the same bytes in the mapping.
    pub fn bytes<'s>(&'s self, il: usize, e: usize, file: impl Fn() -> Parts<'s>) -> Option<Parts<'s>> {
        let b = self.ram.wait(il, e);
        if self.check && b.is_some_and(|b| b != file()) {
            panic!("expert {e} of layer {il} in RAM is not what the file holds");
        }
        b
    }

    /// Of the experts `todo` of layer `il` those to compute now ([`RamTier::next`]; all of them without a store), whether they come from the mapped
    /// file although there is a store, and the milliseconds this had to wait.
    pub fn next<T: Copy>(disk: Option<&Self>, il: usize, todo: &mut Vec<T>, id: impl Fn(T) -> usize) -> (Vec<T>, bool, f64) {
        let Some(d) = disk else { return (std::mem::take(todo), false, 0.0) };
        let t = d.ram.wait_s();
        let (now, from_map) = d.ram.next(il, todo, id);
        (now, from_map, (d.ram.wait_s() - t) * 1e3)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_longer_lead_is_a_higher_kind() {
        let of = |lead: f32| super::kind(0.01 * lead.exp(), 0.01);
        assert_eq!((of(0.0), of(0.25), of(-0.25), of(1.0)), (16, 20, 12, 24));
        assert!([-9.0f32, -1.0, -0.1, -0.02, 0.0, 0.02, 0.1, 1.0, 9.0].windows(2).all(|w| of(w[0]) < of(w[1])));
        assert_eq!((super::kind(0.0, 0.01), super::kind(1.0, 0.0)), (0, super::KINDS - 1));
    }

    #[test]
    fn there_is_room() {
        let r = super::room();
        assert!(r > 1 << 20 && r < 1 << 46, "{r}");
    }
}
