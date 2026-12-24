//! Recorded requests as turns: the prompt batches read before an answer, the answer, and the duty the prompt points to.
//! The duty is worked out here from the recording; nothing is written into the recording. Prompt text and token ids stay
//! in memory: what this module saves is `request id <TAB> duty`.

use super::fold::{time_of, NONE};
use anyhow::{Context, Result};
use rayon::prelude::*;
use serde::Deserialize;
use std::path::{Path, PathBuf};

pub const NO_TOKEN: u32 = u32::MAX;

#[derive(Deserialize)]
struct RawAct {
    layer: usize,
    #[serde(default)]
    token_pos: usize,
    #[serde(default)]
    expert_ids: Vec<u16>,
}

#[derive(Deserialize)]
struct Raw {
    model_id: String,
    request_id: String,
    #[serde(default)]
    class_id: String,
    #[serde(default)]
    phase: String,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    token_ids: Vec<u32>,
    activations: Vec<RawAct>,
}

/// One recording: a prompt batch or an answer.
#[derive(Clone, Debug)]
pub struct Piece {
    pub id: String,
    pub seat: String,
    pub when: (u64, u32),
    pub answer: bool,
    pub text: String,
    pub tokens: Vec<u32>,
    pub n_layer: usize,
    pub k: usize,
    /// `[token][layer][rank]`
    pub rows: Vec<u16>,
}

impl Piece {
    pub fn row(&self, t: usize, l: usize) -> &[u16] {
        let o = (t * self.n_layer + l) * self.k;
        &self.rows[o..o + self.k]
    }
    pub fn picks(&self, t: usize, l: usize) -> impl Iterator<Item = usize> + '_ {
        self.row(t, l).iter().filter(|e| **e != NONE).map(|e| *e as usize)
    }
}

fn piece(r: Raw) -> Option<Piece> {
    let k = r.activations.iter().map(|a| a.expert_ids.len()).max()?;
    let n_layer = r.activations.iter().map(|a| a.layer).max()? + 1;
    let mut pos: Vec<usize> = r.activations.iter().map(|a| a.token_pos).collect();
    pos.sort_unstable();
    pos.dedup();
    let mut rows = vec![NONE; pos.len() * n_layer * k];
    for a in &r.activations {
        let t = pos.binary_search(&a.token_pos).ok()?;
        let o = (t * n_layer + a.layer) * k;
        rows[o..o + a.expert_ids.len()].copy_from_slice(&a.expert_ids);
    }
    let tokens = pos.iter().map(|&p| r.token_ids.get(p).copied().unwrap_or(NO_TOKEN)).collect();
    let when = time_of(&r.request_id)?;
    Some(Piece { id: r.request_id, seat: r.class_id, when, answer: r.phase == "decode", text: r.prompt.unwrap_or_default(), tokens, n_layer, k, rows })
}

/// The recordings of one model (and seat) in `dirs`, oldest first.
pub fn read(dirs: &[PathBuf], model: &str, seat: Option<&str>) -> Result<Vec<Piece>> {
    let mut files = Vec::new();
    for d in dirs {
        for e in std::fs::read_dir(d).with_context(|| d.display().to_string())? {
            let p = e?.path();
            let n = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
            if n.ends_with(".json") && !n.ends_with("-request.json") {
                files.push(p);
            }
        }
    }
    let mut v: Vec<Piece> = files
        .par_iter()
        .filter_map(|p| {
            let r: Raw = serde_json::from_slice(&std::fs::read(p).ok()?).ok()?;
            (r.model_id == model && seat.is_none_or(|s| s == r.class_id)).then(|| piece(r)).flatten()
        })
        .collect();
    v.sort_by(|a, b| (&a.seat, a.when).cmp(&(&b.seat, b.when)));
    Ok(v)
}

/// `text to look for <TAB> duty`, the first line that matches decides. Lines starting with # are notes.
pub struct Rules(Vec<(String, String)>);

impl Rules {
    pub fn read(p: &Path) -> Result<Self> {
        let t = std::fs::read_to_string(p).with_context(|| p.display().to_string())?;
        Ok(Self(t.lines().filter(|l| !l.starts_with('#')).filter_map(|l| l.split_once('\t')).map(|(a, b)| (a.to_string(), b.trim().to_string())).collect()))
    }
    fn of(&self, text: &str) -> Option<&str> {
        self.0.iter().find(|(n, _)| text.contains(n.as_str())).map(|(_, d)| d.as_str())
    }
}

/// Prompt batches and the answer that followed (indexes into the pieces).
#[derive(Clone, Debug)]
pub struct Turn {
    pub prompt: Vec<usize>,
    pub answer: usize,
    pub duty: String,
    /// The same answer, token for token, was given before: learned from, never scored (an agent stuck in a loop flatters every way).
    pub repeat: bool,
}

/// Turns in time order. A prompt that no rule knows continues the duty of the turn before it on the same seat when it goes on
/// with a kept context (it does not open with a system text); else its duty is `other`.
pub fn turns(v: &[Piece], rules: &Rules) -> Vec<Turn> {
    let (mut out, mut open): (Vec<Turn>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut last: Option<(&str, String)> = None;
    let mut given: std::collections::HashSet<&[u32]> = Default::default();
    for (i, p) in v.iter().enumerate() {
        if !p.answer {
            if open.last().is_some_and(|&j| v[j].seat != p.seat) {
                open.clear();
            }
            open.push(i);
            continue;
        }
        let text: String = open.iter().map(|&j| v[j].text.as_str()).collect();
        let duty = match rules.of(&text) {
            Some(d) => d.to_string(),
            None => match &last {
                Some((seat, d)) if *seat == p.seat && !text.contains("<|im_start|>system") => d.clone(),
                _ => "other".into(),
            },
        };
        last = Some((&p.seat, duty.clone()));
        out.push(Turn { prompt: std::mem::take(&mut open), answer: i, duty, repeat: !given.insert(&p.tokens) });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(seq: u32, answer: bool, text: &str) -> Piece {
        Piece { id: format!("r-{seq}"), seat: "s".into(), when: (1, seq), answer, text: text.into(), tokens: vec![seq], n_layer: 1, k: 1, rows: vec![0] }
    }

    #[test]
    fn a_kept_context_keeps_its_duty_and_a_new_unknown_prompt_does_not() {
        let r = Rules(vec![("You are Bo".into(), "talk".into())]);
        let v = [p(1, false, "<|im_start|>system You are"), p(2, false, " You are Bo"), p(3, true, ""), p(4, false, "<|im_start|>user hello"), p(5, true, ""), p(6, false, "<|im_start|>system new"), p(7, true, "")];
        let t = turns(&v, &r);
        assert_eq!(t.iter().map(|x| x.duty.as_str()).collect::<Vec<_>>(), ["talk", "talk", "other"]);
        assert_eq!(t[0].prompt, [0, 1]);
        assert!(t.iter().all(|x| !x.repeat));
        let mut w = v.to_vec();
        w[4].tokens = w[2].tokens.clone();
        assert_eq!(turns(&w, &r).iter().map(|x| x.repeat).collect::<Vec<_>>(), [false, true, false]);
    }
}
