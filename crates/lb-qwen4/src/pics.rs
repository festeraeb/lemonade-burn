//! Pictures inside a sequence.
//!
//! A picture is `nx * ny` cells of the sequence whose embeddings come from a picture tower and not from the token table. In every token list of
//! this crate those cells carry ids of their own, with the top bit set: 17 bits that name the picture (cell `i` carries part `i % 4` of a 68-bit
//! hash of its pixels) and `i` itself. So everything that compares sequences by their tokens (prefix reuse, checkpoints, reads kept on disk)
//! tells one picture from another without knowing of pictures, and nothing the tokenizer makes can be taken for one.
//!
//! What else follows from a picture cell (llama.cpp `mtmd_image_tokens_get_decoder_pos`, `LLAMA_ROPE_TYPE_IMROPE`):
//! * its rotary position has three parts: the picture starts at position `p`, cell `i` has `(p, p + i / nx, p + i % nx)`, and the text after
//!   it goes on at `p + max(nx, ny)`. A text token has three equal parts. The rotary pairs take the parts in turn (pair `i` part `i % 3`).
//! * for the n-gram hash it is the picture token of the model (`ple.image_token_id`).
//!
//! The K/V cell, the pooled blocks of the sparse attention and the order "who sees whom" stay those of the sequence.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

const FLAG: u32 = 1 << 31;
const IDX_BITS: u32 = 14;
/// The most cells one picture can have.
pub const MAX_CELLS: usize = 1 << IDX_BITS;
/// The fewest: the name of a picture is spread over four cells.
pub const MIN_CELLS: usize = 4;

pub fn is_pic(t: u32) -> bool {
    t & FLAG != 0
}
fn idx(t: u32) -> usize {
    (t & (MAX_CELLS as u32 - 1)) as usize
}
fn part(t: u32) -> u32 {
    (t & !FLAG) >> IDX_BITS
}

/// Rotary position: time, row, column.
pub type At = [u32; 3];

pub struct Pic {
    key: [u32; 4],
    pub nx: usize,
    pub ny: usize,
    emb: OnceLock<Vec<f32>>,
}

impl Pic {
    pub fn cells(&self) -> usize {
        self.nx * self.ny
    }
    /// The ids of its cells.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.cells()).map(|i| FLAG | self.key[i % 4] << IDX_BITS | i as u32)
    }
    /// The tower's vectors, `[cells][n_embd]`, once they were worked out.
    pub fn emb(&self) -> Option<&[f32]> {
        self.emb.get().map(|v| &v[..])
    }
    pub fn set_emb(&self, v: Vec<f32>) {
        let _ = self.emb.set(v);
    }
}

#[derive(Default)]
struct Shelf {
    /// every picture seen since the start: its grid (positions of an old part of a sequence need no more than that)
    grid: HashMap<[u32; 4], (usize, usize)>,
    /// the latest ones with their vectors, newest last
    recent: VecDeque<Arc<Pic>>,
}

impl Shelf {
    fn keep(&mut self, p: Arc<Pic>) {
        self.recent.push_back(p);
        while self.recent.len() > RECENT {
            self.recent.pop_front();
        }
    }
}

/// The pictures an engine knows. Shared by the one who takes requests and the one who computes.
#[derive(Default)]
pub struct Book {
    used: AtomicBool,
    shelf: Mutex<Shelf>,
}

/// Pictures whose vectors stay in RAM (17 MB for the largest, 2116 cells of 2048 values), and the most one request can have.
pub const RECENT: usize = 32;

impl Book {
    /// The picture with this hash of its pixels and size: the one already there, or a new one without vectors.
    pub fn add(&self, hash: &[u8], nx: usize, ny: usize) -> Result<Arc<Pic>, String> {
        if !(MIN_CELLS..=MAX_CELLS).contains(&(nx * ny)) {
            return Err(format!("a picture of {nx} x {ny} tokens: between {MIN_CELLS} and {MAX_CELLS} are possible"));
        }
        let mut b = [0u8; 16];
        b.copy_from_slice(&hash[..16]);
        let h = u128::from_le_bytes(b);
        let key: [u32; 4] = std::array::from_fn(|k| (h >> (17 * k)) as u32 & 0x1ffff);
        let mut s = self.shelf.lock().unwrap();
        match s.grid.get(&key) {
            Some(&g) if g != (nx, ny) => return Err("two pictures have the same name; change one of them a little".into()),
            Some(_) => {}
            None => {
                s.grid.insert(key, (nx, ny));
            }
        }
        self.used.store(true, Ordering::Release);
        let p = match s.recent.iter().position(|p| p.key == key) {
            Some(i) => s.recent.remove(i).unwrap(),
            None => Arc::new(Pic { key, nx, ny, emb: OnceLock::new() }),
        };
        s.keep(p.clone());
        Ok(p)
    }

    /// Makes `p` the latest one again: a request that waited may find that others have pushed its pictures out.
    pub fn hold(&self, p: &Arc<Pic>) {
        let mut s = self.shelf.lock().unwrap();
        s.recent.retain(|q| q.key != p.key);
        s.keep(p.clone());
    }

    /// Where the cells of `tokens` are and which pictures lie among them; `None` when it is all text, which is the case that must cost nothing.
    pub fn places(&self, tokens: &[u32]) -> Option<Places> {
        if !self.used.load(Ordering::Acquire) || !tokens.iter().any(|&t| is_pic(t)) {
            return None;
        }
        let s = self.shelf.lock().unwrap();
        let mut o = Places { at: Vec::with_capacity(tokens.len()), next: 0, pics: Vec::new() };
        let mut i = 0;
        while i < tokens.len() {
            if !is_pic(tokens[i]) {
                o.at.push([o.next; 3]);
                (o.next, i) = (o.next + 1, i + 1);
                continue;
            }
            // a list cut inside a picture is one that ends there: cells are only ever added at the end
            let n = tokens[i..].iter().enumerate().take_while(|(k, &t)| is_pic(t) && idx(t) == *k).count();
            assert!(n > 0, "a picture that does not begin with its first cell");
            let key = (n >= 4).then(|| std::array::from_fn::<u32, 4, _>(|k| part(tokens[i + k])));
            let grid = match key {
                Some(k) => s.grid.get(&k).copied(),
                // fewer than four cells of it: whichever picture begins like that
                None => s.recent.iter().rev().find(|p| (0..n).all(|k| p.key[k] == part(tokens[i + k]))).map(|p| (p.nx, p.ny)),
            };
            let (nx, ny) = grid.expect("a picture nobody announced (Book::add)");
            assert!(n <= nx * ny);
            let base = o.next;
            o.at.extend((0..n).map(|k| [base, base + (k / nx) as u32, base + (k % nx) as u32]));
            o.pics.push((i, n, s.recent.iter().find(|p| (0..n.min(4)).all(|k| p.key[k] == part(tokens[i + k]))).cloned()));
            o.next = base + nx.max(ny) as u32;
            i += n;
        }
        Some(o)
    }
}

/// The rotary positions of a sequence with pictures in it, and the pictures.
#[derive(Clone)]
pub struct Places {
    at: Vec<At>,
    /// the position of the text token that would come next
    next: u32,
    /// first cell, cells of it in the sequence, the picture (gone when it was not used for long)
    pics: Vec<(usize, usize, Option<Arc<Pic>>)>,
}

impl Places {
    /// The place of a cell; cells past the end are text that follows (a draft).
    pub fn at(&self, cell: usize) -> At {
        self.at.get(cell).copied().unwrap_or_else(|| [self.next + (cell - self.at.len()) as u32; 3])
    }
    /// The vector of a picture's cell; `None` for text and for a picture without vectors.
    pub fn emb(&self, cell: usize) -> Option<&[f32]> {
        let (first, _, p) = self.pics.iter().find(|(a, n, _)| (*a..a + n).contains(&cell))?;
        let p = p.as_ref()?;
        let v = p.emb()?;
        let ne = v.len() / p.cells();
        Some(&v[(cell - first) * ne..][..ne])
    }
    /// The first cell of the picture without vectors that has a cell at `from` or later.
    pub fn missing(&self, from: usize) -> Option<usize> {
        self.pics.iter().find(|(a, n, p)| a + n > from && p.as_ref().is_none_or(|p| p.emb().is_none())).map(|p| p.0)
    }
}

/// [`lb_qwen35::rope_neox_raw`] for a cell with a place: the pairs take time, row and column in turn. Text is left to that function.
pub(crate) fn rope(x: &mut [f32], at: At, n_rot: usize, base: f32) {
    if at[0] == at[1] && at[0] == at[2] {
        return lb_qwen35::rope_neox_raw(x, at[0] as usize, n_rot, base);
    }
    let half = n_rot / 2;
    let ts = base.powf(-2.0 / n_rot as f32);
    let mut th = at.map(|v| v as f32);
    for i in 0..half {
        let (s, c) = th[i % 3].sin_cos();
        let (x0, x1) = (x[i], x[i + half]);
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        th.iter_mut().for_each(|t| *t *= ts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_of_text_and_pictures() {
        let b = Book::default();
        assert!(b.places(&[1, 2, 3]).is_none());
        let p = b.add(&[7; 32], 5, 3).unwrap();
        assert!(b.places(&[1, 2, 3]).is_none());
        let mut t = vec![10, 11];
        t.extend(p.ids());
        t.extend([12, 13]);
        assert!(t[2..17].iter().all(|&t| is_pic(t)) && !is_pic(12));
        let o = b.places(&t).unwrap();
        assert_eq!((o.at(0), o.at(1)), ([0; 3], [1; 3]));
        assert_eq!((o.at(2), o.at(6), o.at(7), o.at(16)), ([2, 2, 2], [2, 2, 6], [2, 3, 2], [2, 4, 6]));
        // after the picture: 2 + max(5, 3)
        assert_eq!((o.at(17), o.at(18), o.at(19), o.at(21)), ([7; 3], [8; 3], [9; 3], [11; 3]));
        // a list that ends inside the picture gives its cells the same places
        for n in 3..17 {
            let c = b.places(&t[..n]).unwrap();
            assert!((0..n).all(|i| c.at(i) == o.at(i)));
        }
        // no vectors yet
        assert_eq!((o.missing(0), o.missing(16), o.missing(17)), (Some(2), Some(2), None));
        assert!(o.emb(4).is_none());
        p.set_emb((0..30).map(|v| v as f32).collect());
        assert_eq!((o.missing(0), o.emb(4), o.emb(1), o.emb(17)), (None, Some(&[4.0, 5.0][..]), None, None));
        // the same picture again is the same object, another one has other ids
        assert!(Arc::ptr_eq(&p, &b.add(&[7; 32], 5, 3).unwrap()));
        let q = b.add(&[8; 32], 5, 3).unwrap();
        assert!(p.ids().zip(q.ids()).all(|(a, b)| a != b));
        assert!(b.add(&[7; 32], 3, 5).is_err() && b.add(&[9; 32], 1, 3).is_err());
    }

    #[test]
    fn a_picture_forgotten_keeps_its_places() {
        let b = Book::default();
        let first: Vec<u32> = b.add(&[1; 32], 3, 4).unwrap().ids().chain([5]).collect();
        for k in 2..40 {
            b.add(&[k; 32], 4, 4).unwrap();
        }
        let o = b.places(&first).unwrap();
        assert_eq!((o.at(12), o.missing(0)), ([4; 3], Some(0)));
        // a request that kept it brings it back with its vectors
        let q = b.add(&[1; 32], 3, 4).unwrap();
        q.set_emb(vec![0.5; 24]);
        for k in 2..40 {
            b.add(&[k; 32], 4, 4).unwrap();
        }
        assert_eq!(b.places(&first).unwrap().missing(0), Some(0));
        b.hold(&q);
        assert_eq!(b.places(&first).unwrap().missing(0), None);
    }

    #[test]
    fn equal_parts_turn_as_text_does() {
        let x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut a, mut b) = (x.clone(), x.clone());
        rope(&mut a, [77; 3], 64, 1e7);
        lb_qwen35::rope_neox_raw(&mut b, 77, 64, 1e7);
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), b.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        // the time part alone moves only pairs 0, 3, 6, ...
        let mut c = x.clone();
        rope(&mut c, [78, 77, 77], 64, 1e7);
        assert!((0..32).all(|i| i % 3 == 0 || c[i].to_bits() == b[i].to_bits()));
        assert!(c[0] != b[0]);
    }
}
