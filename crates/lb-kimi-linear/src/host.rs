//! Host-side pieces of the device forward (`dev.rs`) that need no device, so they can be tested without a GPU: packing an expert into a
//! slot, the expert LRU ring's bookkeeping, the layer split across devices, and the exact Q5_0 -> Q8_0 re-encode.

use std::collections::HashMap;
use std::ops::Range;

/// gate, up, down bytes of one expert
pub type ExpertSrc<'q> = [&'q [u8]; 3];

/// One expert as device words: the three parts back to back, each starting on a 4-byte boundary (little endian like the file and the shaders).
/// `slot_bytes` is the sum of the 4-byte-rounded parts; the buffer is `slot_bytes.div_ceil(4)` words and the padded parts must fit in it.
pub fn pack_slot(bytes: ExpertSrc<'_>, slot_bytes: usize) -> Vec<u32> {
    let mut words = vec![0u32; slot_bytes.div_ceil(4)];
    let buf: &mut [u8] = bytemuck::cast_slice_mut(&mut words);
    let padded: usize = bytes.iter().map(|b| b.len().div_ceil(4) * 4).sum();
    assert!(padded <= buf.len(), "pack_slot: padded parts need {padded} bytes, the slot holds {}", buf.len());
    let mut o = 0usize;
    for b in bytes {
        buf[o..o + b.len()].copy_from_slice(b);
        o += b.len().div_ceil(4) * 4;
    }
    words
}

/// Bookkeeping of the LRU ring of expert slots: which `(layer, expert)` sits in which slot, hit and miss counts. No buffers here.
pub struct SlotRing {
    map: HashMap<(usize, usize), usize>,
    owner: Vec<Option<(usize, usize)>>,
    used: Vec<u64>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
}

impl SlotRing {
    pub fn new(n: usize) -> Self {
        SlotRing { map: HashMap::new(), owner: vec![None; n], used: vec![0; n], tick: 0, hits: 0, misses: 0 }
    }

    pub fn len(&self) -> usize {
        self.owner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.owner.is_empty()
    }

    /// Slot holding `(il, e)` now, if any.
    pub fn slot_of(&self, il: usize, e: usize) -> Option<usize> {
        self.map.get(&(il, e)).copied()
    }

    /// Slots for the experts `ids` of layer `il`, in order, and the `(expert, slot)` fills the caller must perform. Slots of the set are not
    /// evicted by each other; a free slot is taken before any is evicted, and among occupied ones the least recently used goes first.
    /// A repeated id counts as a hit after its first appearance.
    pub fn plan(&mut self, il: usize, ids: &[usize]) -> (Vec<usize>, Vec<(usize, usize)>) {
        let mut out = vec![usize::MAX; ids.len()];
        let mut protect: Vec<usize> = Vec::new();
        let mut miss: Vec<usize> = Vec::new();
        for (i, &e) in ids.iter().enumerate() {
            self.tick += 1;
            if let Some(&s) = self.map.get(&(il, e)) {
                self.used[s] = self.tick;
                self.hits += 1;
                out[i] = s;
                if !protect.contains(&s) {
                    protect.push(s);
                }
            } else if !miss.contains(&e) {
                self.misses += 1;
                miss.push(e);
            } else {
                self.hits += 1;
            }
        }
        let mut fills: Vec<(usize, usize)> = Vec::new();
        for &e in &miss {
            let s = (0..self.owner.len())
                .filter(|i| !protect.contains(i))
                .min_by_key(|&i| (self.owner[i].is_some(), self.used[i]))
                .expect("a free ring slot: raise the ring budget");
            if let Some(old) = self.owner[s] {
                self.map.remove(&old);
            }
            self.owner[s] = Some((il, e));
            self.map.insert((il, e), s);
            self.tick += 1;
            self.used[s] = self.tick;
            protect.push(s);
            fills.push((e, s));
        }
        for (i, &e) in ids.iter().enumerate() {
            if out[i] == usize::MAX {
                out[i] = self.map[&(il, e)];
            }
        }
        (out, fills)
    }
}

/// Layer boundaries for `n_dev` devices: `[0, split.., n_layer]`. `split[i - 1]` is the first layer of device `i`; devices without an entry
/// get an even share (`n_layer * i / n_dev`).
pub fn shard_bounds(n_layer: usize, n_dev: usize, split: &[usize]) -> Vec<usize> {
    let mut b = vec![0usize];
    for i in 1..n_dev {
        b.push(split.get(i - 1).copied().unwrap_or(n_layer * i / n_dev));
    }
    b.push(n_layer);
    b
}

/// True when the ranges are consecutive, start at 0 and end at `n_layer` (the shard layout `DevModel::new_sharded` accepts).
pub fn shards_tile<'r>(ranges: impl IntoIterator<Item = &'r Range<usize>>, n_layer: usize) -> bool {
    let r: Vec<&Range<usize>> = ranges.into_iter().collect();
    !r.is_empty() && r[0].start == 0 && r[r.len() - 1].end == n_layer && r.windows(2).all(|w| w[0].end == w[1].start)
}

/// Q5_0 blocks re-encoded as Q8_0 blocks (same f16 scale, values `q - 16` as int8): exact.
pub fn q5_0_to_q8_0(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() / 22 * 34);
    for b in bytes.as_chunks::<22>().0 {
        out.extend_from_slice(&b[0..2]);
        let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
        let mut q = [0i8; 32];
        for j in 0..16 {
            let byte = b[6 + j];
            q[j] = (((byte & 0x0f) as u32 | (((qh >> j) & 1) << 4)) as i32 - 16) as i8;
            q[j + 16] = (((byte >> 4) as u32 | (((qh >> (j + 16)) & 1) << 4)) as i32 - 16) as i8;
        }
        out.extend(q.iter().map(|&v| v as u8));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids_slots(r: &mut SlotRing, il: usize, ids: &[usize]) -> (Vec<usize>, Vec<(usize, usize)>) {
        r.plan(il, ids)
    }

    #[test]
    fn pack_slot_pads_each_part_to_four_bytes_little_endian() {
        let (g, u, d) = ([1u8, 2, 3, 4, 5], [6u8, 7], [8u8, 9, 10, 11]);
        // padded sizes 8 + 4 + 4
        let w = pack_slot([&g, &u, &d], 16);
        let want: [u8; 16] = [1, 2, 3, 4, 5, 0, 0, 0, 6, 7, 0, 0, 8, 9, 10, 11];
        assert_eq!(w.len(), 4);
        let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(bytes, want);
        assert_eq!(w[0], u32::from_le_bytes([1, 2, 3, 4]));
    }

    #[test]
    fn pack_slot_exact_fit_and_empty_parts() {
        let a = [7u8; 8];
        let w = pack_slot([&a, &[], &[]], 8);
        assert_eq!(w, vec![u32::from_le_bytes([7; 4]); 2]);
    }

    #[test]
    #[should_panic(expected = "padded parts need")]
    fn pack_slot_rejects_parts_that_do_not_fit() {
        // 5 + 5 bytes pad to 16, the slot says 12
        let a = [1u8; 5];
        pack_slot([&a, &a, &[]], 12);
    }

    #[test]
    fn slot_ring_fills_free_slots_then_evicts_least_recently_used() {
        let mut r = SlotRing::new(3);
        let (s, f) = ids_slots(&mut r, 1, &[10, 11, 12]);
        assert_eq!((r.hits, r.misses), (0, 3));
        assert_eq!(f.len(), 3);
        assert_eq!(s, f.iter().map(|x| x.1).collect::<Vec<_>>());
        let mut sorted = s.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2], "free slots are used before any eviction");
        // touch 10 and 12 again: 11 is now the least recently used
        let (s2, f2) = ids_slots(&mut r, 1, &[10, 12]);
        assert!(f2.is_empty());
        assert_eq!(s2, vec![s[0], s[2]]);
        assert_eq!((r.hits, r.misses), (2, 3));
        // a new expert evicts 11
        let (s3, f3) = ids_slots(&mut r, 1, &[13]);
        assert_eq!(f3, vec![(13, s[1])]);
        assert_eq!(s3, vec![s[1]]);
        assert_eq!(r.slot_of(1, 11), None);
        assert_eq!(r.slot_of(1, 13), Some(s[1]));
        assert_eq!((r.hits, r.misses), (2, 4));
        // 10 was touched before 12 above, so 10 goes next
        let (_, f4) = ids_slots(&mut r, 1, &[14]);
        assert_eq!(f4, vec![(14, s[0])]);
        assert_eq!(r.slot_of(1, 10), None);
        assert_eq!(r.slot_of(1, 12), Some(s[2]));
    }

    #[test]
    fn slot_ring_protects_slots_of_the_current_set() {
        let mut r = SlotRing::new(3);
        ids_slots(&mut r, 0, &[1, 2, 3]);
        // 3 is the most recently used, 1 the least; asking for {1, 9, 8} must keep 1 and evict 2 and 3 (not 1) for the two misses
        let (s, f) = ids_slots(&mut r, 0, &[1, 9, 8]);
        assert_eq!(f.len(), 2);
        assert!(f.iter().all(|&(e, _)| e == 9 || e == 8));
        assert_eq!(r.slot_of(0, 1), Some(s[0]), "a hit in the set is not evicted by the misses");
        assert_eq!(r.slot_of(0, 2), None);
        assert_eq!(r.slot_of(0, 3), None);
        let mut slots = s.clone();
        slots.sort();
        slots.dedup();
        assert_eq!(slots.len(), 3, "three distinct slots");
    }

    #[test]
    fn slot_ring_keys_on_layer_and_counts_repeats_as_hits() {
        let mut r = SlotRing::new(4);
        ids_slots(&mut r, 1, &[5]);
        let (_, f) = ids_slots(&mut r, 2, &[5]);
        assert_eq!(f.len(), 1, "same expert id in another layer is a miss");
        assert_eq!((r.hits, r.misses), (0, 2));
        let (s, f) = ids_slots(&mut r, 3, &[7, 7]);
        assert_eq!(f.len(), 1);
        assert_eq!(s[0], s[1]);
        assert_eq!((r.hits, r.misses), (1, 3), "a repeated missing id is one miss and one hit");
    }

    #[test]
    #[should_panic(expected = "free ring slot")]
    fn slot_ring_panics_when_the_set_is_larger_than_the_ring() {
        let mut r = SlotRing::new(2);
        ids_slots(&mut r, 0, &[1, 2, 3]);
    }

    #[test]
    fn shard_bounds_default_even_split_and_explicit_cuts() {
        assert_eq!(shard_bounds(27, 1, &[]), vec![0, 27]);
        assert_eq!(shard_bounds(27, 2, &[]), vec![0, 13, 27]);
        assert_eq!(shard_bounds(27, 3, &[]), vec![0, 9, 18, 27]);
        assert_eq!(shard_bounds(27, 2, &[10]), vec![0, 10, 27]);
        assert_eq!(shard_bounds(27, 3, &[10]), vec![0, 10, 18, 27], "devices without an entry get the even share");
        let b = shard_bounds(27, 4, &[]);
        let ranges: Vec<Range<usize>> = b.windows(2).map(|w| w[0]..w[1]).collect();
        assert!(shards_tile(&ranges, 27));
    }

    #[test]
    fn shards_tile_accepts_only_consecutive_full_cover() {
        assert!(shards_tile(std::iter::once(&(0..27)), 27));
        assert!(shards_tile(&[0..13, 13..27], 27));
        assert!(!shards_tile(&[], 27));
        assert!(!shards_tile(std::iter::once(&(1..27)), 27), "must start at 0");
        assert!(!shards_tile(&[0..13, 13..26], 27), "must end at n_layer");
        assert!(!shards_tile(&[0..13, 14..27], 27), "gap");
        assert!(!shards_tile(&[0..14, 13..27], 27), "overlap");
    }

    #[test]
    fn q5_0_to_q8_0_is_exact() {
        use half::f16;
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 32) as u8
        };
        let mut q5 = Vec::new();
        for b in 0..9 {
            q5.extend_from_slice(&f16::from_f32(0.01 * (b + 1) as f32).to_le_bytes());
            q5.extend((0..20).map(|_| next()));
        }
        let q8 = q5_0_to_q8_0(&q5);
        assert_eq!(q8.len(), 9 * 34);
        let (mut a, mut b) = (vec![0f32; 9 * 32], vec![0f32; 9 * 32]);
        lb_gguf::GgmlType::Q5_0.dequant_row(&q5, &mut a);
        lb_gguf::GgmlType::Q8_0.dequant_row(&q8, &mut b);
        assert_eq!(a, b, "the Q8_0 re-encode dequantises to exactly the Q5_0 values");
    }
}
