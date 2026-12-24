//! Drafts copied from the context: find where the last few tokens stood before and propose what followed. Replayed over
//! recorded answers: a draft counts as far as it is what the model really wrote (greedy or not, that text is the truth here).
//! Gives tokens a pass, not a speed: what a longer pass costs is the engine's to measure.

use super::turns::{Piece, Turn, NO_TOKEN};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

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
}

/// `least`: tokens that must match before a copy is proposed. `most`: tokens in a draft.
pub fn run(v: &[Piece], turns: &[Turn], least: usize, most: usize) -> BTreeMap<String, Got> {
    let mut out: BTreeMap<String, Got> = BTreeMap::new();
    // context of the seat: everything it read and wrote since the last prompt that opened anew
    let mut ctx: Vec<u32> = Vec::new();
    let mut at: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut seat = "";
    let push = |ctx: &mut Vec<u32>, at: &mut HashMap<Vec<u32>, usize>, t: u32| {
        ctx.push(t);
        // where the text went on after these tokens; the newest place wins. The end itself is entered when the next token comes
        let n = ctx.len();
        if n > least {
            at.insert(ctx[n - 1 - least..n - 1].to_vec(), n - 1);
        }
    };
    for t in turns {
        let new = t.prompt.iter().any(|&i| v[i].text.contains("<|im_start|>system"));
        if new || seat != v[t.answer].seat {
            ctx.clear();
            at.clear();
        }
        seat = &v[t.answer].seat;
        t.prompt.iter().flat_map(|&i| &v[i].tokens).for_each(|&k| push(&mut ctx, &mut at, k));
        let a = &v[t.answer].tokens;
        if a.contains(&NO_TOKEN) {
            continue;
        }
        let mut g = Got { answers: 1, tokens: a.len() as u64, ..Default::default() };
        let mut i = 0;
        while i < a.len() {
            let from = (ctx.len() >= least).then(|| at.get(&ctx[ctx.len() - least..])).flatten().copied();
            let draft: Vec<u32> = from.map_or(Vec::new(), |f| ctx[f..].iter().take(most).copied().collect());
            // a pass gives the drafted tokens that are right and one token of its own
            let right = draft.iter().zip(&a[i..]).take_while(|(x, y)| x == y).count();
            let step = (right + 1).min(a.len() - i);
            g.passes += 1;
            g.drafted_passes += !draft.is_empty() as u64;
            g.drafted += draft.len() as u64;
            g.right += right as u64;
            a[i..i + step].iter().for_each(|&k| push(&mut ctx, &mut at, k));
            i += step;
        }
        if t.repeat {
            continue;
        }
        for key in ["all", t.duty.as_str()] {
            let o = out.entry(key.to_string()).or_default();
            o.answers += g.answers;
            o.tokens += g.tokens;
            o.passes += g.passes;
            o.drafted_passes += g.drafted_passes;
            o.drafted += g.drafted;
            o.right += g.right;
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
        let file: Vec<u32> = (10..50).collect();
        let t = [Turn { prompt: vec![0], answer: 1, duty: "x".into(), repeat: false }];
        let g = &run(&[p(false, &file), p(true, &file)], &t, 2, 8)["all"];
        // two tokens to find the place, then nine a pass
        assert_eq!((g.tokens, g.passes), (40, 2 + 38u64.div_ceil(9)));
        let new: Vec<u32> = (100..140).collect();
        let g = &run(&[p(false, &file), p(true, &new)], &t, 2, 8)["all"];
        assert_eq!((g.passes, g.drafted), (40, 0));
    }
}
