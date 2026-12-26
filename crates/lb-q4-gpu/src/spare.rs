//! The spare scratch buffers of a card, by size. A batch of a prompt has its own sizes for every buffer, and a server meets a new batch length with
//! nearly every prompt: kept by exact size only, each length would leave a full set of its own on the card until it is full.

use std::collections::BTreeMap;

/// A spare buffer may be this many times the size asked for. Without a bound a counter of 4 bytes could take the buffer of the experts, and the
/// next one to ask for that would allocate it again.
const TIMES: usize = 16;

pub struct Spare<T> {
    by_size: BTreeMap<usize, Vec<T>>,
}

impl<T> Default for Spare<T> {
    fn default() -> Self {
        Spare { by_size: BTreeMap::new() }
    }
}

impl<T> Spare<T> {
    /// The smallest spare buffer that holds `bytes`, with its own size.
    pub fn take(&mut self, bytes: usize) -> Option<(usize, T)> {
        self.by_size.range_mut(bytes..=bytes.saturating_mul(TIMES)).find_map(|(&s, v)| v.pop().map(|h| (s, h)))
    }

    /// Keep a buffer, at most `most` of one size.
    pub fn give(&mut self, size: usize, h: T, most: usize) {
        let v = self.by_size.entry(size).or_default();
        if v.len() < most {
            v.push(h);
        }
    }

    /// Drop the buffers too small for `bytes` when they hold more than `keep` bytes together (a larger batch has begun, which will not use them).
    /// Whether any were dropped.
    pub fn drop_outgrown(&mut self, bytes: usize, keep: usize) -> bool {
        let held: usize = self.by_size.range(..bytes).map(|(s, v)| s * v.len()).sum();
        if held <= keep {
            return false;
        }
        self.by_size = self.by_size.split_off(&bytes);
        true
    }

    pub fn len(&self) -> usize {
        self.by_size.values().map(Vec::len).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::Spare;

    /// What a card holds after batches of these lengths, as `Gpu::scratch` and `recycle` use the pool: (most ever, at the end), in bytes.
    fn run(lens: &[usize]) -> (usize, usize) {
        let mut p = Spare::<()>::default();
        let (mut held, mut most) = (0usize, 0);
        for &n in lens {
            let mut out = Vec::new();
            for row in [8192, 8192, 1 << 16, 1 << 18, 4096] {
                let b = n * row;
                let size = match p.take(b) {
                    Some((s, _)) => s,
                    None => {
                        let before: usize = p.by_size.iter().map(|(s, v)| s * v.len()).sum();
                        if p.drop_outgrown(b, 64 << 20) {
                            held -= before - p.by_size.iter().map(|(s, v)| s * v.len()).sum::<usize>();
                        }
                        held += b;
                        b
                    }
                };
                most = most.max(held);
                out.push(size);
            }
            out.into_iter().for_each(|s| p.give(s, (), 1024));
        }
        (most, held)
    }

    #[test]
    fn other_batch_lengths_do_not_pile_up() {
        let (one, _) = run(&[2048]);
        // a long prompt, then shorter batches of every length: next to nothing new
        let down: Vec<usize> = std::iter::once(2048).chain((130..2048).step_by(37)).collect();
        assert!(run(&down).0 < one + one / 10, "{} against {one}", run(&down).0);
        // prompts that grow turn by turn
        let up: Vec<usize> = (100..=2048).step_by(97).chain([2048]).collect();
        assert!(run(&up).0 < 2 * one + (64 << 20), "{} against {one}", run(&up).0);
        assert!(run(&up).1 < one + one / 4 + (64 << 20), "{} against {one}", run(&up).1);
    }

    #[test]
    fn a_small_buffer_does_not_take_a_large_one() {
        let mut p = Spare::default();
        p.give(1 << 29, 'b', 9);
        p.give(4096, 's', 9);
        assert_eq!(p.take(4), None);
        assert_eq!(p.take(4000), Some((4096, 's')));
        assert_eq!(p.take(1 << 28), Some((1 << 29, 'b')));
        assert_eq!(p.len(), 0);
    }
}
