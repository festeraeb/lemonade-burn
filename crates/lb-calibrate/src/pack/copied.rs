//! Drafts copied from the context: find where the last few tokens stood before and propose what followed. Replayed over
//! recorded answers: a draft counts as far as it is what the model really wrote (greedy or not, that text is the truth here).
//! Gives tokens a pass, not a speed: what a longer pass costs is the engine's to measure.

use super::turns::{Piece, Turn, NO_TOKEN};
use lb_qwen4::draft::{self, Copied, Price};
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, Serialize)]
pub struct Got {
    pub answers: u64,
    pub tokens: u64,
    /// Passes of the model, one token each plus what a draft got right.
    pub passes: u64,
    /// Passes that carried a draft, tokens drafted, drafted tokens that were right.
    pub drafted_passes: u64,
    pub drafted: u64,
    pub right: u64,
    /// Time in passes of one token, at the assumed price of a row.
    pub time: f64,
    /// Per class of match length: copied tokens right, copied tokens tested.
    pub by_match: BTreeMap<usize, [u64; 2]>,
}

/// `most`: tokens in a draft. `row`: what one more token adds to a pass, in passes of one token (0.15: every weight on the card;
/// 0.35: many experts on the processor); the pass times made from it are ASSUMED, `lb_qwen4::draft` decides on them as the engine
/// decides on measured ones.
pub fn run(v: &[Piece], turns: &[Turn], most: usize, row: f64) -> BTreeMap<String, Got> {
    let mut out: BTreeMap<String, Got> = BTreeMap::new();
    // context of the seat: everything it read and wrote since the last prompt that opened anew
    let (mut ctx, mut price) = (Copied::new(), Price::new(0.35, 0.03));
    let mut seat = "";
    for t in turns {
        let new = t.prompt.iter().any(|&i| v[i].text.contains("<|im_start|>system"));
        if new || seat != v[t.answer].seat {
            ctx = Copied::new();
        }
        seat = &v[t.answer].seat;
        t.prompt.iter().flat_map(|&i| &v[i].tokens).for_each(|&k| ctx.push(k));
        let a = &v[t.answer].tokens;
        if a.contains(&NO_TOKEN) {
            continue;
        }
        let mut g = Got { answers: 1, tokens: a.len() as u64, ..Default::default() };
        let mut i = 0;
        while i < a.len() {
            let (draft, matched) = ctx.find(most).map_or((Vec::new(), 0), |(d, m)| (d.to_vec(), m));
            let k = if draft.is_empty() { 0 } else { price.drafts(draft.len(), matched, None) };
            // a pass gives the drafted tokens that are right and one token of its own
            let right = draft[..k].iter().zip(&a[i..]).take_while(|(x, y)| x == y).count();
            let ended = i + right == a.len();
            let step = (right + 1).min(a.len() - i);
            let ms = 1.0 + row * k as f64;
            price.took(k + 1, ms);
            // a repeat of an earlier answer, or a draft past the answer's end, says nothing about copies
            if k > 0 && !t.repeat && !ended {
                price.was(matched, k, right);
                let c = g.by_match.entry(draft::class(matched)).or_default();
                c[0] += right as u64;
                c[1] += (right + (right < k) as usize) as u64;
            }
            g.passes += 1;
            g.time += ms;
            g.drafted_passes += (k > 0) as u64;
            g.drafted += k as u64;
            g.right += right as u64;
            a[i..i + step].iter().for_each(|&k| ctx.push(k));
            i += step;
        }
        price.next_request();
        if t.repeat {
            continue;
        }
        for key in ["all", t.duty.as_str()] {
            let o = out.entry(key.to_string()).or_default();
            o.answers += g.answers;
            o.tokens += g.tokens;
            o.passes += g.passes;
            o.time += g.time;
            o.drafted_passes += g.drafted_passes;
            o.drafted += g.drafted;
            o.right += g.right;
            for (k, c) in &g.by_match {
                let e = o.by_match.entry(*k).or_default();
                e[0] += c[0];
                e[1] += c[1];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(answer: bool, tokens: &[u32]) -> Piece {
        Piece { id: String::new(), seat: "s".into(), when: (0, 0), answer, text: "<|im_start|>system".into(), tokens: tokens.to_vec(), n_layer: 1, k: 1, rows: vec![0; tokens.len()] }
    }

    #[test]
    fn a_file_written_again_takes_few_passes_and_new_text_takes_one_a_token() {
        let file: Vec<u32> = (10..90).collect();
        let t = [Turn { prompt: vec![0], answer: 1, duty: "x".into(), repeat: false }];
        let g = &run(&[p(false, &file), p(true, &file)], &t, 7, 0.1)["all"];
        // three tokens to find the place, then up to eight a pass
        assert!(g.tokens == 80 && g.passes <= 3 + 77u64.div_ceil(8) + 3, "{} passes", g.passes);
        assert!(g.time < 40.0);
        let new: Vec<u32> = (100..140).collect();
        let g = &run(&[p(false, &file), p(true, &new)], &t, 7, 0.1)["all"];
        assert_eq!((g.passes, g.drafted), (40, 0));
    }
}
