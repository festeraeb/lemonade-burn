//! Inputs, the layer driver, the 3-pass loop, the output head and the forward pass (forward spec
//! sections 1, 2, 4, 5, 6). Each op is callable on its own with explicit inputs (`embed`,
//! `depth_mix`, `loop_control`, `norm_attn_inputs` + `attention`, `moe`, `output_head`); `layer`
//! and `run` only wire them.

use crate::attn::{conv_off_ffn, conv_region, conv_state_len, AttnInputs, SlotKv};
use crate::math::{control, convolve_step, mix, norm_row, softcap};
use crate::tap::{self, key};
use crate::weights::{mm, Model};
use crate::{Config, Taps};
use anyhow::{bail, Result};

/// Decode state: per-slot K/V and conv state (48 slots), and the number of tokens processed
/// (the absolute position of the next token).
#[derive(Clone, Debug)]
pub struct Cache {
    pub kv: Vec<SlotKv>,
    /// Per slot, `conv_state_len(cfg)` floats (layout in `attn.rs`).
    pub conv: Vec<Vec<f32>>,
    pub len: usize,
}

impl Cache {
    pub fn new(cfg: &Config) -> Self {
        let n = cfg.n_slots();
        Cache { kv: vec![SlotKv::new(); n], conv: vec![vec![0f32; conv_state_len(cfg)]; n], len: 0 }
    }
}

/// `mix(blocks, cur, query)` for `m` token rows: per token, attention over the RMS-normalised
/// states `blocks.. , cur` (each `m * e`) with `n_q` query columns (`query[q*e..]`). Returns
/// `m * n_q * e`, token t column q at `[(t*n_q + q)*e..]`.
pub fn depth_mix(blocks: &[&[f32]], cur: &[f32], query: &[f32], n_q: usize, m: usize, e: usize, eps: f32) -> Vec<f32> {
    assert_eq!(cur.len(), m * e);
    assert_eq!(query.len(), n_q * e);
    let mut out = Vec::with_capacity(m * n_q * e);
    for t in 0..m {
        let r = |s: &[f32]| -> Vec<f32> { s[t * e..(t + 1) * e].to_vec() };
        let rows: Vec<Vec<f32>> = blocks.iter().map(|b| r(b)).chain(std::iter::once(r(cur))).collect();
        let refs: Vec<&[f32]> = rows.iter().map(|v| v.as_slice()).collect();
        out.extend(mix(&refs, query, n_q, e, eps));
    }
    out
}

/// Column `j` of `m` rows holding `n_col` columns of `e` each: `m * e`.
pub fn column(x: &[f32], n_col: usize, j: usize, m: usize, e: usize) -> Vec<f32> {
    assert_eq!(x.len(), m * n_col * e);
    (0..m).flat_map(|t| x[(t * n_col + j) * e..(t * n_col + j + 1) * e].iter().copied()).collect()
}

fn put(taps: &mut Option<&mut Taps>, name: &str, slot: usize, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(key(name, slot), v.to_vec());
    }
}

fn put_bare(taps: &mut Option<&mut Taps>, name: &str, v: &[f32]) {
    if let Some(t) = taps.as_deref_mut() {
        t.insert(name.to_string(), v.to_vec());
    }
}

impl Model<'_> {
    /// Embedding rows (Q8_0 table, dequantised) through `token_embd_norm`; `tokens.len() * E`.
    /// Ids must be `< n_vocab` (the caller validates against `n_vocab_unpadded`).
    /// Taps: `INP_EMBD` (raw rows), `INP_NORM`.
    pub fn embed(&self, tokens: &[u32], mut taps: Option<&mut Taps>) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let mut x = vec![0f32; tokens.len() * e];
        for (row, &t) in x.chunks_exact_mut(e).zip(tokens) {
            self.token_embd.dequant_row(t as usize, row);
        }
        put_bare(&mut taps, tap::INP_EMBD, &x);
        x.chunks_exact_mut(e).for_each(|r| norm_row(r, &self.token_embd_norm, self.cfg.eps));
        put_bare(&mut taps, tap::INP_NORM, &x);
        x
    }

    /// Loop control of physical layer `ip` (a loop layer), head `j` = 0..4 (Q, K, V, FFN), for
    /// `m` rows of `cur` and of the matching message column `msg` (`m * E` each).
    pub fn loop_control(&self, ip: usize, j: usize, cur: &[f32], msg: &[f32], m: usize) -> Vec<f32> {
        let c = &self.cfg;
        let e = c.n_embd;
        let lc = self.layers[ip].loop_ctrl.as_ref().expect("loop layer has loop weights");
        let ct = [&lc.q, &lc.k, &lc.v, &lc.ffn][j];
        assert_eq!(cur.len(), m * e);
        assert_eq!(msg.len(), m * e);
        (0..m)
            .flat_map(|t| {
                let r = t * e..(t + 1) * e;
                control(&cur[r.clone()], &msg[r], &ct.down, &ct.gain, &ct.forget, c.loop_rank, c.eps)
            })
            .collect()
    }

    /// Loop messages for physical layer `ip`: `mix(bank, bank_out, loop_msg_query[ip])`,
    /// `m * 4 * E` (columns Q, K, V, FFN per token).
    pub fn loop_messages(&self, ip: usize, bank: &[&[f32]], bank_out: &[f32], m: usize) -> Vec<f32> {
        let lc = self.layers[ip].loop_ctrl.as_ref().expect("loop layer has loop weights");
        depth_mix(bank, bank_out, &lc.msg_query, 4, m, self.cfg.n_embd, self.cfg.eps)
    }

    /// Output head for `m` rows of the output depth-mix result `x`: `output_norm`, Q8_0 head,
    /// softcap, cut to `n_vocab_unpadded`. Returns `m * n_vocab_unpadded`.
    /// Taps: `RESULT_MIX` (the input), `RESULT_NORM`, `RESULT_OUTPUT`.
    pub fn output_head(&self, x: &[f32], m: usize, mut taps: Option<&mut Taps>) -> Vec<f32> {
        let c = &self.cfg;
        let e = c.n_embd;
        assert_eq!(x.len(), m * e);
        put_bare(&mut taps, tap::RESULT_MIX, x);
        let mut xn = x.to_vec();
        xn.chunks_exact_mut(e).for_each(|r| norm_row(r, &self.output_norm, c.eps));
        put_bare(&mut taps, tap::RESULT_NORM, &xn);
        let mut logits = mm(self.output, &xn, m);
        softcap(&mut logits, c.softcap);
        let (nv, nu) = (self.output.rows, c.n_vocab_unpadded);
        let out: Vec<f32> = logits.chunks_exact(nv).flat_map(|r| r[..nu].iter().copied()).collect();
        put_bare(&mut taps, tap::RESULT_OUTPUT, &out);
        out
    }

    /// One layer (spec sections 2-3) as cache slot `slot` for `m` tokens at positions `p0..`.
    /// `blocks` are the depth states so far (each `m * E`); a block-start layer
    /// (`phys % attn_res_block == 0`) appends its input and skips the attention residual.
    /// `messages` (`m * 4 * E`, loop passes 2-3 only) switch on loop control.
    #[allow(clippy::too_many_arguments)]
    pub fn layer(
        &self,
        slot: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[f32]>,
        m: usize,
        p0: usize,
        cache: &mut Cache,
        mut taps: Option<&mut Taps>,
    ) -> Vec<f32> {
        let c = &self.cfg;
        let ip = c.phys(slot);
        let l = &self.layers[ip];
        let (e, eps) = (c.n_embd, c.eps);
        let swa = c.is_swa_slot(slot);
        assert_eq!(cur.len(), m * e);
        put(&mut taps, tap::LAYER_INP, slot, &cur);
        if let Some(msg) = messages {
            put(&mut taps, tap::LOOP_MSG, slot, msg);
        }

        // Attention inputs: depth mix, loop control, norms.
        let mut inputs = [cur.clone(), cur.clone(), cur.clone()];
        if let Some(q) = &l.attn_res_query {
            let nq = if swa { 1 } else { 3 };
            let bref: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
            let mx = depth_mix(&bref, &cur, q, nq, m, e, eps);
            put(&mut taps, tap::ATTN_MIX, slot, &mx);
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = column(&mx, nq, if swa { 0 } else { j }, m, e);
            }
        }
        if let Some(msg) = messages {
            for (j, inp) in inputs.iter_mut().enumerate() {
                *inp = self.loop_control(ip, j, inp, &column(msg, 4, j, m, e), m);
                put(&mut taps, tap::ATTN_CTRL[j], slot, inp);
            }
        }
        let normed = self.norm_attn_inputs(slot, [&inputs[0], &inputs[1], &inputs[2]], messages.is_some());
        for (name, v) in tap::ATTN_NORM.iter().zip(&normed) {
            put(&mut taps, name, slot, v);
        }
        let a = self.attention(
            slot,
            AttnInputs { q: &normed[0], k: &normed[1], v: &normed[2] },
            m,
            p0,
            &mut cache.kv[slot],
            &mut cache.conv[slot],
            taps.as_deref_mut(),
        );
        let mut cur = if ip.is_multiple_of(c.attn_res_block) {
            blocks.push(cur);
            a
        } else {
            cur.iter().zip(&a).map(|(x, y)| x + y).collect()
        };
        put(&mut taps, tap::FFN_INP, slot, &cur);

        // FFN: depth mix, loop control, norm, MoE, post-conv, residual.
        let bref: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
        let mut x = depth_mix(&bref, &cur, &l.ffn_res_query, 1, m, e, eps);
        put(&mut taps, tap::FFN_MIX, slot, &x);
        if let Some(msg) = messages {
            x = self.loop_control(ip, 3, &x, &column(msg, 4, 3, m, e), m);
            put(&mut taps, tap::FFN_CTRL, slot, &x);
        }
        x.chunks_exact_mut(e).for_each(|r| norm_row(r, &l.ffn_norm, eps));
        let (y, _) = self.moe(ip, &x, m, taps.as_deref_mut(), slot);
        let conv = &mut cache.conv[slot];
        let mut ffn_out = Vec::with_capacity(m * e);
        for t in 0..m {
            ffn_out.extend(convolve_step(&y[t * e..(t + 1) * e], &l.ffn_post_conv, None, c.head_dim, conv_region(conv, conv_off_ffn(c), e)));
        }
        put(&mut taps, tap::FFN_OUT, slot, &ffn_out);
        cur.iter_mut().zip(&ffn_out).for_each(|(x, y)| *x += y);
        put(&mut taps, tap::L_OUT, slot, &cur);
        cur
    }

    /// Logits of the last token (`n_vocab_unpadded`). See [`Model::forward_all`].
    pub fn forward(&self, tokens: &[u32], cache: &mut Cache, taps: Option<&mut Taps>) -> Result<Vec<f32>> {
        self.run(tokens, cache, taps, false)
    }

    /// Logits of every token (`tokens.len() * n_vocab_unpadded`), tokens at absolute positions
    /// `cache.len ..`. An empty list or an id `>= n_vocab_unpadded` is an error and leaves the
    /// cache untouched.
    pub fn forward_all(&self, tokens: &[u32], cache: &mut Cache, taps: Option<&mut Taps>) -> Result<Vec<f32>> {
        self.run(tokens, cache, taps, true)
    }

    fn run(&self, tokens: &[u32], cache: &mut Cache, mut taps: Option<&mut Taps>, all: bool) -> Result<Vec<f32>> {
        let c = &self.cfg;
        if tokens.is_empty() {
            bail!("empty token list");
        }
        if let Some(&t) = tokens.iter().find(|&&t| t as usize >= c.n_vocab_unpadded) {
            bail!("token id {t} out of range (vocab {})", c.n_vocab_unpadded);
        }
        if cache.kv.len() != c.n_slots() || cache.conv.iter().any(|s| s.len() != conv_state_len(c)) {
            bail!("cache was not built for this model");
        }
        let (m, p0, e) = (tokens.len(), cache.len, c.n_embd);

        let mut cur = self.embed(tokens, taps.as_deref_mut());
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        for il in 0..c.loop_start {
            cur = self.layer(il, cur, &mut blocks, None, m, p0, cache, taps.as_deref_mut());
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        for pass in 0..c.loop_count {
            let mut msgs: Vec<Option<Vec<f32>>> = vec![None; c.loop_end - c.loop_start];
            if pass > 0 {
                // bank = blocks pushed during the previous pass after its first one; bank_out =
                // the previous pass output. Every pass restarts from the prelude.
                let bank: Vec<&[f32]> = blocks.get(prelude_blocks.len() + 1..).unwrap_or(&[]).iter().map(|b| b.as_slice()).collect();
                for (i, ip) in (c.loop_start..c.loop_end).enumerate() {
                    msgs[i] = Some(self.loop_messages(ip, &bank, &cur, m));
                }
                cur = prelude.clone();
                blocks = prelude_blocks.clone();
            }
            for (i, ip) in (c.loop_start..c.loop_end).enumerate() {
                let slot = c.slot_of(pass, ip);
                cur = self.layer(slot, cur, &mut blocks, msgs[i].as_deref(), m, p0, cache, taps.as_deref_mut());
            }
        }
        for il in c.loop_end..c.n_layer {
            cur = self.layer(il, cur, &mut blocks, None, m, p0, cache, taps.as_deref_mut());
        }

        // Output head over every token, or the last one only.
        let t0 = if all { 0 } else { m - 1 };
        let rows = m - t0;
        let bref: Vec<&[f32]> = blocks.iter().map(|b| &b[t0 * e..]).collect();
        let x = depth_mix(&bref, &cur[t0 * e..], &self.output_res_query, 1, rows, e, c.eps);
        let logits = self.output_head(&x, rows, taps);
        cache.len += m;
        Ok(logits)
    }
}
