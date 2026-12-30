//! What an attention layer keeps of its tokens: numbers that are only ever added at the end, in one piece of memory that copies share.
//!
//! A checkpoint copies the whole [`crate::State`], and of a text of 110,000 tokens the keys and values alone are 2.2 GB. Here a copy costs
//! nothing: it is the same memory and its own length. Whoever adds numbers behind the end of all others writes in place; who would write over
//! numbers another copy still counts as its own (two conversations that parted) takes a copy of its part first. So every owner sees what it
//! put there, as one slice, as if it had a `Vec` of its own.

use memmap2::{MmapMut, MmapOptions};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Numbers a piece of memory has room for: 262,144 cells of 256. Only address space until it is written.
const ROOM: usize = 1 << 26;

struct Arena {
    at: *mut f32,
    room: usize,
    /// how much each owner counts as its own
    owners: Mutex<(u64, HashMap<u64, usize>)>,
    _map: MmapMut,
}

// The memory is written only by `Cells::grow`, only behind the length of every other owner, and read only below the reader's own length.
unsafe impl Send for Arena {}
unsafe impl Sync for Arena {}

impl Arena {
    /// With one owner, number 0, of nothing.
    fn new(least: usize) -> Arc<Arena> {
        let map = |n: usize| MmapOptions::new().len(n * 4).map_anon().map(|m| (n, m));
        // (a machine that promises no memory it does not have gets the exact size)
        let (room, mut map) = map(ROOM.max(2 * least)).or_else(|_| map(2 * least)).expect("memory for the cells of a sequence");
        Arc::new(Arena { at: map.as_mut_ptr().cast(), room, owners: Mutex::new((1, HashMap::from([(0, 0)]))), _map: map })
    }
    fn owners(&self) -> std::sync::MutexGuard<'_, (u64, HashMap<u64, usize>)> {
        self.owners.lock().unwrap_or_else(|e| e.into_inner())
    }
}

#[derive(Default)]
pub struct Cells {
    a: Option<(Arc<Arena>, u64)>,
    len: usize,
}

impl Cells {
    /// Room for `n` numbers more, which the caller fills; they count from now on.
    fn grow(&mut self, n: usize) -> &mut [f32] {
        let (at, len) = (self.len, self.len + n);
        let fits = self.a.as_ref().is_some_and(|(a, me)| {
            let mut o = a.owners();
            let free = len <= a.room && o.1.iter().all(|(who, &l)| who == me || l <= at);
            if free {
                o.1.insert(*me, len);
            }
            free
        });
        if !fits {
            let new = Arena::new(len);
            // SAFETY: nobody else knows the new memory yet, and it has room for `len` numbers
            unsafe { std::ptr::copy_nonoverlapping(self.as_ptr(), new.at, at) };
            new.owners().1.insert(0, len);
            self.leave();
            self.a = Some((new, 0));
        }
        self.len = len;
        let a = &self.a.as_ref().expect("the memory above").0;
        // SAFETY: inside the memory, behind what every other owner reads, and `self` is borrowed as long as the slice lives
        unsafe { std::slice::from_raw_parts_mut(a.at.add(at), n) }
    }

    pub fn extend_from_slice(&mut self, v: &[f32]) {
        if !v.is_empty() {
            self.grow(v.len()).copy_from_slice(v);
        }
    }

    pub fn truncate(&mut self, n: usize) {
        if n < self.len {
            self.len = n;
            let (a, me) = self.a.as_ref().expect("numbers have a memory");
            a.owners().1.insert(*me, n);
        }
    }

    fn leave(&mut self) {
        if let Some((a, me)) = self.a.take() {
            a.owners().1.remove(&me);
        }
    }

    /// The memory it shares with its copies: (its address, the bytes this owner counts). `None`: it holds nothing.
    pub fn piece(&self) -> Option<(usize, usize)> {
        self.a.as_ref().map(|(a, _)| (a.at as usize, 4 * self.len))
    }
}

impl std::ops::Deref for Cells {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        match &self.a {
            // SAFETY: the first `len` numbers are written, and nobody writes there while an owner counts them
            Some((a, _)) => unsafe { std::slice::from_raw_parts(a.at, self.len) },
            None => &[],
        }
    }
}

impl Clone for Cells {
    fn clone(&self) -> Self {
        let a = self.a.as_ref().map(|(a, _)| {
            let mut o = a.owners();
            let me = o.0;
            o.0 += 1;
            o.1.insert(me, self.len);
            (a.clone(), me)
        });
        Cells { a, len: self.len }
    }
}

impl Drop for Cells {
    fn drop(&mut self) {
        self.leave();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nums(from: usize, n: usize) -> Vec<f32> {
        (from..from + n).map(|v| v as f32).collect()
    }

    #[test]
    fn a_copy_is_the_same_memory_until_the_two_part() {
        let mut a = Cells::default();
        assert!(a.is_empty() && a.piece().is_none());
        a.extend_from_slice(&nums(0, 10));
        let kept = a.clone();
        a.extend_from_slice(&nums(10, 5));
        assert_eq!((a.piece().unwrap().0, kept.len(), a.len()), (kept.piece().unwrap().0, 10, 15));
        // the kept one goes on another way: its own memory, and the first one keeps what it has
        let mut b = kept.clone();
        b.extend_from_slice(&nums(100, 3));
        assert_ne!(a.piece().unwrap().0, b.piece().unwrap().0);
        assert_eq!((&a[..], &kept[..]), (&nums(0, 15)[..], &nums(0, 10)[..]));
        assert_eq!(b[..], [&nums(0, 10)[..], &nums(100, 3)].concat()[..]);
    }

    #[test]
    fn what_is_taken_back_is_written_again_in_place() {
        let mut a = Cells::default();
        a.extend_from_slice(&nums(0, 10));
        let kept = a.clone();
        let at = a.piece().unwrap().0;
        for i in 0..5 {
            a.truncate(10);
            a.extend_from_slice(&nums(50 * i, 4));
        }
        a.truncate(12);
        assert_eq!((a.piece().unwrap().0, a.len(), a[10], a[11]), (at, 12, 200.0, 201.0));
        // below what the copy has: writing there would change the copy
        a.truncate(8);
        a.extend_from_slice(&[7.0]);
        assert_ne!(a.piece().unwrap().0, at);
        assert_eq!((&kept[..], a[8]), (&nums(0, 10)[..], 7.0));
        // when the copy is gone the memory is free again
        let mut c = kept.clone();
        drop(kept);
        c.truncate(3);
        c.extend_from_slice(&[9.0]);
        assert_eq!((c.piece().unwrap().0, &c[..]), (at, &[0.0, 1.0, 2.0, 9.0][..]));
    }

    #[test]
    fn like_a_vec_whatever_happens() {
        // a few hundred random steps on some sequences and their copies, against plain vectors
        let mut all: Vec<(Cells, Vec<f32>)> = vec![Default::default()];
        let mut r = 12345u64;
        let mut next = |n: usize| {
            r = r.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (r >> 33) as usize % n
        };
        for step in 0..600 {
            let i = next(all.len());
            match next(5) {
                0 if all.len() < 12 => {
                    let c = (all[i].0.clone(), all[i].1.clone());
                    all.push(c);
                }
                1 if all.len() > 1 => {
                    all.swap_remove(i);
                }
                2 => {
                    let n = next(all[i].1.len() + 1);
                    all[i].0.truncate(n);
                    all[i].1.truncate(n);
                }
                _ => {
                    let v = nums(1000 * step, next(40));
                    all[i].0.extend_from_slice(&v);
                    all[i].1.extend_from_slice(&v);
                }
            }
            assert!(all.iter().all(|(c, v)| c[..] == v[..]), "step {step}");
        }
    }
}
