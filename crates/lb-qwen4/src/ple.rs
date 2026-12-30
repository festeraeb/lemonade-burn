//! PLE n-gram hash embeddings (llama.cpp `llm_graph_input_qwen4exp_ple::set_input`): each token gathers `n_heads` rows of one
//! shared table, row = `(xor of token_j * multiplier_j over the last n tokens) % vocab[h] + offset[h]`, heads `0..per_gram`
//! for the 2-gram, the next `per_gram` for the 3-gram. An EOS in the window resets everything at or before it, and a missing
//! predecessor (before the sequence start) reads as EOS; the token's own EOS does not cut its own context.

use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgufSet, QuantMat};

#[derive(Clone, Debug)]
pub struct PleConfig {
    pub layer: usize,
    pub ngram: usize,
    pub per_gram: usize,
    pub conv_kernel: usize,
    pub eos: u32,
    /// what a picture's cell is for the hash (`ple.image_token_id`; the EOS where the file does not say)
    pub image: u32,
    pub dim: usize,
    pub multipliers: Vec<u64>,
    pub offsets: Vec<u64>,
    pub vocabs: Vec<u64>,
}

impl PleConfig {
    pub fn from_gguf(g: &GgufSet, n_layer: usize) -> Result<Option<Self>> {
        let Some(layers) = g.meta_u64_array("qwen4exp.ple.layers") else { return Ok(None) };
        if layers.is_empty() {
            return Ok(None);
        }
        if layers.len() != 1 {
            bail!("qwen4exp.ple.layers lists {} layers, only one is supported", layers.len());
        }
        let u = |k: &str| g.meta_u64(&format!("qwen4exp.{k}")).map(|v| v as usize).ok_or_else(|| anyhow!("missing qwen4exp.{k}"));
        let arr = |k: &str| g.meta_u64_array(&format!("qwen4exp.{k}")).ok_or_else(|| anyhow!("missing qwen4exp.{k}"));
        let ngram = u("ple.ngram_size")?;
        let per_gram = u("ple.heads_per_ngram")?;
        let n_heads = (ngram - 1) * per_gram;
        let p = PleConfig {
            layer: layers[0] as usize,
            ngram,
            per_gram,
            conv_kernel: u("ple.conv_kernel")?,
            eos: u("ple.eos_token_id")? as u32,
            image: u("ple.image_token_id").or_else(|_| u("ple.eos_token_id"))? as u32,
            dim: u("embedding_length_per_layer_input")?,
            multipliers: arr("ple.layer_multipliers")?,
            offsets: arr("ple.head_offsets")?,
            vocabs: arr("ple.head_vocab_sizes")?,
        };
        if p.layer >= n_layer || ngram < 2 || p.multipliers.len() < ngram || p.offsets.len() < n_heads || p.vocabs.len() < n_heads || p.vocabs[..n_heads].contains(&0) {
            bail!("ple metadata out of range");
        }
        Ok(Some(p))
    }
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.per_gram
    }
    /// Columns of conv history the dilated kernel reaches back.
    pub fn hist(&self) -> usize {
        (self.conv_kernel - 1) * self.ngram
    }
    pub fn min_rows(&self) -> usize {
        (0..self.n_heads()).map(|h| (self.offsets[h] + self.vocabs[h]) as usize).max().unwrap_or(0)
    }
}

/// Table rows for the newest token of `toks` (all tokens of the sequence so far, newest last).
pub fn rows(p: &PleConfig, toks: &[u32]) -> Vec<usize> {
    let n = toks.len();
    let word = |i: usize| if crate::pics::is_pic(toks[i]) { p.image } else { toks[i] };
    let mut ctx = vec![p.eos as u64; p.ngram];
    ctx[0] = word(n - 1) as u64;
    let mut cut = false;
    for s in 1..p.ngram {
        let t = if cut || s > n - 1 { None } else { Some(word(n - 1 - s)) };
        cut = cut || t.map_or(true, |t| t == p.eos);
        ctx[s] = if cut { p.eos as u64 } else { t.unwrap() as u64 };
    }
    let mut out = Vec::with_capacity(p.n_heads());
    for gram in 2..=p.ngram {
        let mut mixed = ctx[0].wrapping_mul(p.multipliers[0]);
        for j in 1..gram {
            mixed ^= ctx[j].wrapping_mul(p.multipliers[j]);
        }
        let base = (gram - 2) * p.per_gram;
        for gi in 0..p.per_gram {
            let h = base + gi;
            out.push((mixed % p.vocabs[h] + p.offsets[h]) as usize);
        }
    }
    out
}

/// The newest token's `n_heads * dim` embedding values, head-major.
pub fn gather(p: &PleConfig, table: &QuantMat<'_>, toks: &[u32]) -> Vec<f32> {
    let r = rows(p, toks);
    let mut e = vec![0f32; r.len() * p.dim];
    for (i, &row) in r.iter().enumerate() {
        table.dequant_row(row, &mut e[i * p.dim..(i + 1) * p.dim]);
    }
    e
}

/// Where the table's rows come from: the mapped file, or a card that holds the table for every engine of the machine
/// (`LB_Q4_TABLE=tcp:127.0.0.1:8190`, see `lb-table-host`). `LB_Q4_TABLE_CHECK=1` compares every row from the card with the file.
pub struct TableRows {
    far: std::cell::RefCell<Option<lb_table_host::TableClient>>,
    check: bool,
}

impl TableRows {
    /// A host that is named but does not answer is an error: the operator asked for the table to be there.
    pub fn open(table: Option<&QuantMat<'_>>) -> Result<Self> {
        let far = match (std::env::var("LB_Q4_TABLE").ok().filter(|v| !v.is_empty()), table) {
            (Some(at), Some(t)) => {
                let c = lb_table_host::TableClient::connect(&at, t.rows, t.row_bytes())?;
                eprintln!("qwen4 device: n-gram table rows come from {at}");
                Some(c)
            }
            _ => None,
        };
        Ok(Self { far: std::cell::RefCell::new(far), check: std::env::var("LB_Q4_TABLE_CHECK").is_ok_and(|v| v == "1") })
    }
    pub fn is_far(&self) -> bool {
        self.far.borrow().is_some()
    }
    /// The values of `want`, one row after the other. When the host fails, this and every later call read the file.
    pub fn read(&self, table: &QuantMat<'_>, want: &[usize], out: &mut [f32]) {
        let dim = table.cols;
        let mut far = self.far.borrow_mut();
        if let Some(c) = far.as_mut() {
            let mut b = Vec::new();
            match c.fetch(want, &mut b) {
                Ok(()) => {
                    for ((&r, src), dst) in want.iter().zip(b.chunks_exact(table.row_bytes())).zip(out.chunks_exact_mut(dim)) {
                        assert!(!self.check || src == table.row(r), "n-gram table: row {r} from the card is not the row in the file");
                        table.ty.dequant_row(src, dst);
                    }
                    return;
                }
                Err(e) => {
                    eprintln!("qwen4 device: the table host failed ({e:#}); reading the n-gram table from the file from now on");
                    *far = None;
                }
            }
        }
        read_file(table, want, out)
    }
}

/// [`TableRows::read`] from the mapped file.
pub fn read_file(table: &QuantMat<'_>, want: &[usize], out: &mut [f32]) {
    let dim = table.cols;
        // a token's rows are all over the table: those that are only on the disk are asked for at once
        let some = |want: &[usize], out: &mut [f32]| {
            crate::stage::ask_rows(want.iter().map(|&r| table.row(r)));
            for (&r, dst) in want.iter().zip(out.chunks_exact_mut(dim)) {
                table.dequant_row(r, dst);
            }
        };
        // a prompt batch asks for tens of thousands of rows: four threads (a card waits for them)
        if want.len() < 4096 {
            return some(want, out);
        }
        let part = want.len().div_ceil(4);
        std::thread::scope(|s| {
            for (w, o) in want.chunks(part).zip(out.chunks_mut(part * dim)) {
                s.spawn(move || some(w, o));
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg() -> PleConfig {
        PleConfig { layer: 1, ngram: 3, per_gram: 2, conv_kernel: 4, eos: 9, image: 8, dim: 4, multipliers: vec![3, 5, 7], offsets: vec![0, 100, 200, 300], vocabs: vec![11, 13, 17, 19] }
    }
    #[test]
    fn missing_predecessors_read_as_eos() {
        let p = cfg();
        // first token t=4: ctx = [4, eos, eos]
        let r = rows(&p, &[4]);
        let m2 = (4u64 * 3) ^ (9 * 5);
        let m3 = m2 ^ (9 * 7);
        assert_eq!(r, vec![(m2 % 11) as usize, (100 + m2 % 13) as usize, (200 + m3 % 17) as usize, (300 + m3 % 19) as usize]);
    }
    #[test]
    fn eos_in_window_cuts_older_tokens() {
        let p = cfg();
        // [.., 2, EOS, 4]: window of the newest = [4, EOS, EOS] whatever came before the EOS
        assert_eq!(rows(&p, &[1, 2, 9, 4]), rows(&p, &[4]));
        assert_eq!(rows(&p, &[7, 2, 9, 4]), rows(&p, &[1, 2, 9, 4]));
        // the token's own EOS does not cut its predecessors
        assert_ne!(rows(&p, &[1, 2, 9]), rows(&p, &[5, 6, 9]));
        assert_eq!(rows(&p, &[1, 2, 9]), rows(&p, &[1, 2, 9]));
    }

    #[test]
    fn a_picture_is_the_picture_token_for_the_hash() {
        let p = cfg();
        let b = crate::pics::Book::default();
        let ids: Vec<u32> = b.add(&[3; 32], 3, 2).unwrap().ids().collect();
        let (mut with, mut plain) = (vec![1, 2], vec![1, 2]);
        with.extend(&ids);
        plain.extend([8; 6]);
        for t in [&mut with, &mut plain] {
            t.extend([4, 5]);
        }
        assert!((1..=with.len()).all(|n| rows(&p, &with[..n]) == rows(&p, &plain[..n])));
        assert_ne!(rows(&p, &with[..5]), rows(&p, &[1, 2, 7, 7, 7]));
    }
}
