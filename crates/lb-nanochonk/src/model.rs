//! One token through the `nemochonk` trunk on the processor (llama.cpp `llama_model_nemochonk::graph::build_trunk`).

use crate::prof;
use crate::config::{Config, FfnKind, Mixer};
use crate::math::{self, DeltaGeom};
use crate::tap::{self, Taps};
use crate::weights::{sub, Attn, Delta, Draft, FfnW, Indexer, Layer, MixerW, Moe, Weights};
use crate::cells::Cells;
use crate::engine::Engine;
use crate::tiers::Counts;
use anyhow::{anyhow, Result};
use lb_gguf::{act::act_round, GgufSet, QuantMat};
use rayon::prelude::*;
use std::sync::Mutex;

pub struct Model<'a> {
    pub cfg: Config,
    pub w: Weights<'a>,
    /// The model's own draft block, when its file was given ([`Model::add_draft`]).
    pub draft: Option<Draft<'a>>,
    /// Reproduce what llama.cpp's processor path does to the numbers on the way: the input of every product with a quantised
    /// matrix is rounded to that matrix's dot type (Q8_0 here), and the keys, values and queries of attention are rounded
    /// to half precision (its cache type). Off = exact f32 products.
    pub round: bool,
    /// Who does the big products instead of the processor (`dev.rs`: the cards). Used only with `round` off. While values are
    /// tapped or fed for the check tool, the experts of a layer stay on the processor (the engine hands out no values from
    /// inside them).
    pub engine: Option<Mutex<Box<dyn Engine>>>,
    /// When set: how often the router picked each expert, `(layer, expert) -> count` (what the tiers are planned from).
    pub picks: Option<Mutex<Counts>>,
    /// The NautiBurn routing scrape (`lb_capture::scrape`): every token's choice of experts is recorded when it is set; the
    /// server writes a request's records out. `at` is the position of the token the processor path is working on.
    pub scraper: Option<std::sync::Arc<lb_capture::scrape::Scraper>>,
    at: std::sync::atomic::AtomicUsize,
    /// The pictures its sequences may hold: whoever takes a picture in puts it there with its vectors.
    pub pics: std::sync::Arc<lb_pics::Book>,
}

/// What a sequence has built up: nothing but the mixers keep anything.
#[derive(Clone)]
pub struct State {
    /// tokens taken in
    pub pos: usize,
    /// per delta layer: the last `d_conv - 1` columns before the convolution
    pub(crate) conv: Vec<Vec<f32>>,
    /// per delta layer: `[head][value][key]`
    pub(crate) s: Vec<Vec<f32>>,
    /// per attention layer: keys and values of every cell
    pub(crate) kc: Vec<Cells>,
    pub(crate) vc: Vec<Cells>,
    /// per attention layer: the indexer's key of every cell
    pub(crate) ik: Vec<Cells>,
    /// the tokens themselves
    pub toks: Vec<u32>,
    /// with a draft block: what the head read of the last token (`result_norm`), which the block meets together with the token after it
    pub(crate) seen: Vec<f32>,
    /// An engine that keeps the delta-net layers' state on its cards marks here which of its states this sequence is (0: none)
    /// and whether `conv` and `s` above are still the newest (`Model::sync_state` fetches them). Copy a state only after a sync.
    pub(crate) card: u64,
    pub(crate) host_fresh: bool,
}

impl State {
    /// Memory it holds.
    pub fn bytes(&self) -> usize {
        self.pieces().iter().map(|p| p.1).sum()
    }

    /// The same as (address, bytes): copies of a state share the attention's cells, which then have one address.
    pub fn pieces(&self) -> Vec<(usize, usize)> {
        let own = 4 * (self.conv.iter().chain(&self.s).map(Vec::len).sum::<usize>() + self.toks.len() + self.seen.len());
        let mut p = vec![(self as *const State as usize, own)];
        p.extend(self.kc.iter().chain(&self.vc).chain(&self.ik).filter_map(Cells::piece));
        p
    }
}

/// Values of the reference put in place of ours inside one layer, for the check tool: what do the products AFTER them give on
/// the reference's own input? (ggml rounds the input of every product with a quantised matrix to 8 bits a block of 32; a
/// difference of 1e-7 before such a product can move one value over a rounding step, and after a squared ReLU one step
/// is up to 2.)
#[derive(Default, Clone, Copy)]
pub struct Feed<'f> {
    /// the plain or shared feed-forward after its activation (`ffn_sqr(relu)`)
    pub ffn_act: Option<&'f [f32]>,
    /// the routed experts' sum in the latent (`ffn_moe_out`)
    pub moe_out: Option<&'f [f32]>,
}

/// Cells of a sequence that one task of the indexer scores.
const CELLS_A_TASK: usize = 256;

/// `out[r] = W[r, :] . x`.
fn matvec_raw(w: &QuantMat<'_>, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len(), w.cols);
    let mut out = vec![0f32; w.rows];
    out.par_iter_mut().enumerate().for_each(|(r, o)| *o = w.dot(r, x));
    out
}

fn f16r(x: &mut [f32]) {
    x.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
}

impl<'a> Model<'a> {
    pub fn load(g: &'a GgufSet) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let w = Weights::load(g, &cfg)?;
        Ok(Model { cfg, w, draft: None, round: std::env::var("LB_NANOCHONK_ROUND").map(|v| v == "1").unwrap_or(false), engine: None, picks: None, scraper: None, at: std::sync::atomic::AtomicUsize::new(0), pics: Default::default() })
    }

    /// Take the draft block of the file `g` in (before an engine is attached). Every sequence then keeps the block's attention cells too.
    pub fn add_draft(&mut self, g: &'a GgufSet) -> Result<()> {
        self.cfg.add_draft(g)?;
        let (d, l) = Draft::load(g, &self.cfg)?;
        self.w.layers.push(l);
        self.draft = Some(d);
        Ok(())
    }

    pub fn new_state(&self) -> State {
        let c = &self.cfg;
        let n = self.w.layers.len();
        let delta = |il: usize| c.mixer[il] == Mixer::Delta;
        State {
            pos: 0,
            conv: (0..n).map(|il| if delta(il) { vec![0f32; (c.d_conv - 1) * c.conv_channels()] } else { Vec::new() }).collect(),
            s: (0..n).map(|il| if delta(il) { vec![0f32; c.groups * c.d_value * c.d_state] } else { Vec::new() }).collect(),
            kc: vec![Cells::default(); n],
            vc: vec![Cells::default(); n],
            ik: vec![Cells::default(); n],
            toks: Vec::new(),
            seen: self.draft.as_ref().map_or(Vec::new(), |_| vec![0f32; c.n_embd]),
            card: 0,
            host_fresh: true,
        }
    }

    /// A product with a matrix of the file, with llama.cpp's rounding of the input when [`Model::round`] is on.
    pub fn mm(&self, w: &QuantMat<'_>, x: &[f32]) -> Vec<f32> {
        if self.round {
            let mut xr = x.to_vec();
            act_round(w.ty, &mut xr, w.cols);
            matvec_raw(w, &xr)
        } else {
            matvec_raw(w, x)
        }
    }

    /// Whether the engine takes the products now.
    fn on_engine(&self) -> Option<&Mutex<Box<dyn Engine>>> {
        self.engine.as_ref().filter(|_| !self.round)
    }

    /// Several products on one input, in the order of `ws`: on the engine when there is one, else each as [`Model::mm`].
    pub fn group(&self, ws: &[&QuantMat<'_>], x: &[f32]) -> Vec<Vec<f32>> {
        let _t = prof::span(prof::PRODUCTS);
        match self.on_engine() {
            Some(e) => e.lock().unwrap().group(ws, x, &|w, x| matvec_raw(w, x)).unwrap_or_else(|err| panic!("the engine failed in a product: {err}")),
            None => ws.iter().map(|w| self.mm(w, x)).collect(),
        }
    }

    /// One product through [`Model::group`].
    fn mm1(&self, w: &QuantMat<'_>, x: &[f32]) -> Vec<f32> {
        self.group(&[w], x).pop().unwrap()
    }

    /// The streams a sequence starts a token with: the embedding in every stream (`ggml_repeat_4d` in `build_trunk`).
    pub fn embed(&self, tok: u32) -> Result<Vec<f32>> {
        let c = &self.cfg;
        if tok as usize >= c.n_vocab {
            return Err(anyhow!("token {tok} outside the vocabulary of {}", c.n_vocab));
        }
        let mut x = vec![0f32; c.n_embd];
        self.w.tok_embd.dequant_row(tok as usize, &mut x);
        Ok((0..c.n_stream).flat_map(|_| x.iter().copied()).collect())
    }

    /// The tokens `toks`, which come behind those of `st`, with the vectors of the pictures among them ([`lb_pics`]). An error when a picture has
    /// none yet.
    pub(crate) fn input<'t>(&self, st: &State, toks: &'t [u32]) -> Result<Input<'t>> {
        let mut places = None;
        if toks.iter().any(|&t| lb_pics::is_pic(t)) {
            let all = [&st.toks[..], toks].concat();
            let p = self.pics.places(&all).ok_or_else(|| anyhow!("a picture's cell, and no picture was ever announced"))?;
            if let Some(cell) = p.missing(st.toks.len()) {
                return Err(anyhow!("the picture at cell {cell} has no vectors"));
            }
            places = Some(p);
        }
        Ok(Input { toks, first: st.toks.len(), places })
    }

    /// The streams the `i`-th token of `inp` starts with: [`Model::embed`], or the vector of a picture's cell in every stream.
    pub(crate) fn embed_in(&self, inp: &Input<'_>, i: usize) -> Result<Vec<f32>> {
        let t = inp.toks[i];
        if !lb_pics::is_pic(t) {
            return self.embed(t);
        }
        let v = inp.places.as_ref().and_then(|p| p.emb(inp.first + i)).ok_or_else(|| anyhow!("a picture's cell without a vector"))?;
        if v.len() != self.cfg.n_embd {
            return Err(anyhow!("a picture's vectors have {} values, the model's tokens {}", v.len(), self.cfg.n_embd));
        }
        Ok((0..self.cfg.n_stream).flat_map(|_| v.iter().copied()).collect())
    }

    /// `read` of `build_trunk`: the weighted sum of the streams, RMS norm, the norm's weight.
    fn read(&self, streams: &[f32], w: &[f32], norm: &[f32]) -> Vec<f32> {
        let _t = prof::span(prof::READ);
        math::rms_norm_w(&math::hc_read(streams, w, self.cfg.n_embd), norm, self.cfg.eps)
    }

    /// `build_gdp`: the gated delta-net of one layer for one token.
    fn delta(&self, il: usize, d: &Delta<'_>, x: &[f32], st: &mut State, taps: &mut Option<&mut Taps>) -> Vec<f32> {
        let c = &self.cfg;
        let geo = DeltaGeom { heads: c.groups, d: c.d_state, v: c.d_value, r: c.updates };
        // the six products of the layer's input in one go (one trip to a card when an engine holds them)
        let mut six = self.group(&[&d.wq, &d.wk, &d.wv, &d.beta, &d.alpha, &d.wg], x).into_iter();
        let (q, k, v, beta, alpha, gate) = (six.next().unwrap(), six.next().unwrap(), six.next().unwrap(), six.next().unwrap(), six.next().unwrap(), six.next().unwrap());
        let t = prof::span(prof::DELTA);
        // q, k and v one after the other: the convolution's channels
        let mut qkv = q;
        qkv.extend(k);
        qkv.extend(v);
        tap::put(taps, tap::QKV, il, &qkv);
        let mixed = math::conv_step(&mut st.conv[il], &qkv, &d.conv, c.d_conv);
        let beta: Vec<f32> = beta.into_iter().map(math::sigmoid).collect();
        let mut g: Vec<f32> = alpha.iter().zip(&d.dt_b).zip(&d.a).map(|((a, b), s)| math::softplus(a + b) * s).collect();
        if c.decay_min < 0.0 {
            g.iter_mut().for_each(|v| *v = v.clamp(c.decay_min, 0.0));
        }
        let mut out = math::delta_token(&geo, &mixed, &beta, &g, &mut st.s[il]);
        tap::put(taps, tap::DELTA_OUT, il, &out);
        // the output gate, then an RMS norm of each head and the norm's weight
        out.iter_mut().zip(&gate).for_each(|(o, z)| *o *= math::silu(*z));
        let mut normed = Vec::with_capacity(out.len());
        for head in out.chunks_exact(geo.v) {
            normed.extend(math::rms_norm(head, c.eps));
        }
        normed.iter_mut().zip(&d.norm).for_each(|(o, w)| *o *= w);
        drop(t);
        self.mm1(&d.wo, &normed)
    }

    /// `build_indexer_mask`: stores this token's indexer key; when the sequence holds more cells than `idx_top_k`, the cells
    /// this token may attend to (ascending). NOT compared with llama.cpp yet: that needs a reference run of more than
    /// `idx_top_k` tokens.
    fn indexer(&self, ix: &Indexer<'_>, x: &[f32], keys: &mut Cells) -> Option<Vec<usize>> {
        self.indexer_with(ix, x, keys, self.round, &|w, x| self.mm(w, x))
    }

    /// [`Model::indexer`] with the products done by `mm` (the card path does them in exact f32 with vector code).
    pub(crate) fn indexer_with(&self, ix: &Indexer<'_>, x: &[f32], keys: &mut Cells, round: bool, mm: &(dyn Fn(&QuantMat<'_>, &[f32]) -> Vec<f32> + Sync)) -> Option<Vec<usize>> {
        keys.extend_from_slice(&self.indexer_key(ix, x, round, mm));
        self.indexer_cells(ix, x, keys, mm)
    }

    /// The key a token leaves in the indexer.
    pub(crate) fn indexer_key(&self, ix: &Indexer<'_>, x: &[f32], round: bool, mm: &(dyn Fn(&QuantMat<'_>, &[f32]) -> Vec<f32> + Sync)) -> Vec<f32> {
        let mut k = math::layer_norm(&mm(&ix.attn_k, x), &ix.k_norm, &ix.k_norm_b, self.cfg.eps_ln);
        if round {
            f16r(&mut k);
        }
        k
    }

    /// The cells the token with input `x` may attend to, from the keys of all tokens up to it; `None`: all of them.
    pub(crate) fn indexer_cells(&self, ix: &Indexer<'_>, x: &[f32], keys: &[f32], mm: &(dyn Fn(&QuantMat<'_>, &[f32]) -> Vec<f32> + Sync)) -> Option<Vec<usize>> {
        let c = &self.cfg;
        let (dim, heads) = (c.idx_dim, c.idx_heads);
        let cells = keys.len() / dim;
        if cells <= c.idx_top_k {
            return None;
        }
        let q = mm(&ix.attn_q, &math::layer_norm(x, &ix.q_norm, &ix.q_norm_b, c.eps_ln));
        let scale = 1.0 / ((dim * heads) as f32).sqrt();
        let w: Vec<f32> = mm(&ix.proj, x).into_iter().map(|v| v * scale).collect();
        let s = crate::fast::kern::simd();
        let mut scores = vec![0f32; cells];
        scores.par_chunks_mut(CELLS_A_TASK).zip(keys.par_chunks(CELLS_A_TASK * dim)).for_each(|(o, ks)| {
            for (o, kc) in o.iter_mut().zip(ks.chunks_exact(dim)) {
                *o = (0..heads).map(|h| crate::fast::kern::dot(s, &q[h * dim..(h + 1) * dim], kc).max(0.0) * w[h]).sum();
            }
        });
        let mut ids: Vec<usize> = (0..cells).collect();
        // which cells are the best is all that matters, not their order (sorting all of them, eight layers a token, was what made long
        // texts slow to write)
        ids.select_nth_unstable_by(c.idx_top_k - 1, |&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        ids.truncate(c.idx_top_k);
        ids.sort_unstable();
        Some(ids)
    }

    /// `build_mqa`: multi-query attention of one layer for one token. No positions are encoded here: the delta-net layers
    /// carry the order.
    fn attention(&self, il: usize, a: &Attn<'_>, x: &[f32], st: &mut State, taps: &mut Option<&mut Taps>) -> Vec<f32> {
        let c = &self.cfg;
        let mut three = self.group(&[&a.wq, &a.wk, &a.wv], x).into_iter();
        let (q, mut k, mut v) = (three.next().unwrap(), three.next().unwrap(), three.next().unwrap());
        // Measured against llama.cpp 2026-12-29 on four attention layers (what attention hands on, relative difference):
        // keys and values rounded to half precision as its cache holds them, queries and softmax weights left in f32:
        // 1.5e-6 to 1.0e-5; queries rounded too: 3.2e-5 to 9.6e-5; weights rounded too: 8.3e-5 to 1.6e-4; nothing rounded:
        // 1.9e-4 to 2.2e-4. So only the cache rounds.
        let t = prof::span(prof::ATTEND);
        if self.round {
            f16r(&mut k);
            f16r(&mut v);
        }
        st.kc[il].extend_from_slice(&k);
        st.vc[il].extend_from_slice(&v);
        let cells = self.indexer(&a.idx, x, &mut st.ik[il]);
        let o = math::attend(&q, &st.kc[il], &st.vc[il], c.n_head, 1, c.head_dim, cells.as_deref(), false);
        tap::put(taps, tap::KQV, il, &o);
        drop(t);
        self.mm1(&a.wo, &o)
    }

    /// The experts the router picks for `routed`, best first, with their weights.
    pub fn route(&self, il: usize, m: &Moe<'_>, routed: &[f32]) -> (Vec<f32>, Vec<usize>, Vec<f32>) {
        let c = &self.cfg;
        let _t = prof::span(prof::ROUTE);
        let logits = self.mm(&m.gate_inp, routed);
        let probs: Vec<f32> = logits.iter().map(|&l| math::sigmoid(l)).collect();
        let (ids, w) = math::route(&logits, &m.probs_b, c.n_expert_used[il], c.bias_on_logits, c.w_norm, c.w_scale);
        (probs, ids, w)
    }

    /// One expert in the latent: `down(relu_sqr(up(x)))`.
    pub fn expert(&self, m: &Moe<'_>, e: usize, latent: &[f32]) -> Vec<f32> {
        let c = &self.cfg;
        let mut h = self.mm(&sub(&m.up_exps, e * m.ff, m.ff), latent);
        math::relu_sqr(&mut h, c.relu_clamp);
        self.mm(&sub(&m.down_exps, e * c.latent, c.latent), &h)
    }

    /// `build_moe`: the routed experts work on a narrow copy of `routed` (the streams as they were before the mixer wrote),
    /// the shared expert on `x`.
    fn moe(&self, il: usize, m: &Moe<'_>, x: &[f32], routed: &[f32], taps: &mut Option<&mut Taps>, feed: &Feed<'_>) -> Vec<f32> {
        let c = &self.cfg;
        let (probs, ids, w) = self.route(il, m, routed);
        tap::put(taps, tap::MOE_PROBS, il, &probs);
        tap::put(taps, tap::MOE_TOPK, il, &ids.iter().map(|&i| i as f32).collect::<Vec<_>>());
        tap::put(taps, tap::MOE_WEIGHTS, il, &w);
        if let Some(p) = &self.picks {
            let mut p = p.lock().unwrap();
            ids.iter().for_each(|&e| *p.entry((il, e)).or_insert(0) += 1);
        }
        self.scrape(il, self.at.load(std::sync::atomic::Ordering::Relaxed), &ids, &w, &[], &[]);
        let t = prof::span(prof::NARROW);
        let narrow = self.mm(&m.latent_down, routed);
        drop(t);
        // with an engine: the experts wherever their tier holds them, and the shared expert, in two trips; the sums are made
        // here in the router's order, as below
        if let (Some(eng), true) = (self.on_engine(), taps.is_none() && feed.ffn_act.is_none() && feed.moe_out.is_none()) {
            let t = prof::span(prof::EXPERTS);
            let (ys, mut out) = eng.lock().unwrap().moe(il, m, x, &narrow, &ids, c.relu_clamp).unwrap_or_else(|err| panic!("the engine failed in the experts of layer {il}: {err}"));
            drop(t);
            let _t = prof::span(prof::WIDE);
            let mut sum = vec![0f32; c.latent];
            for (y, &we) in ys.iter().zip(&w) {
                sum.iter_mut().zip(y).for_each(|(s, y)| *s += y * we);
            }
            let wide = self.mm(&m.latent_up, &math::rms_norm_w(&sum, &m.routed_norm, c.eps));
            out.iter_mut().zip(&wide).for_each(|(o, w)| *o += w);
            return out;
        }
        let mut sum = vec![0f32; c.latent];
        for (&e, &we) in ids.iter().zip(&w) {
            // the same steps as [`Model::expert`], handed out one by one
            let mut h = self.mm(&sub(&m.up_exps, e * m.ff, m.ff), &narrow);
            tap::put(taps, tap::MOE_UP, il, &h);
            math::relu_sqr(&mut h, c.relu_clamp);
            tap::put(taps, tap::MOE_ACT, il, &h);
            let y = self.mm(&sub(&m.down_exps, e * c.latent, c.latent), &h);
            tap::put(taps, tap::MOE_DOWN, il, &y);
            sum.iter_mut().zip(&y).for_each(|(s, y)| *s += y * we);
        }
        tap::put(taps, tap::MOE_OUT, il, &sum);
        if let Some(theirs) = feed.moe_out {
            sum.copy_from_slice(theirs);
        }
        let normed = math::rms_norm_w(&sum, &m.routed_norm, c.eps);
        let mut h = self.mm(&m.up_shexp, x);
        tap::put(taps, tap::FFN_UP, il, &h);
        math::relu_sqr(&mut h, c.relu_clamp);
        tap::put(taps, tap::FFN_ACT, il, &h);
        if let Some(theirs) = feed.ffn_act {
            h.copy_from_slice(theirs);
        }
        let mut out = self.mm(&m.down_shexp, &h);
        let wide = self.mm(&m.latent_up, &normed);
        out.iter_mut().zip(&wide).for_each(|(o, w)| *o += w);
        out
    }

    /// One layer of `build_trunk` on `streams` (`[stream][n_embd]`), with the layer's own part of the state.
    pub fn layer(&self, il: usize, streams: &mut [f32], st: &mut State, taps: &mut Option<&mut Taps>) {
        self.layer_fed(il, streams, st, taps, &Feed::default())
    }

    /// [`Model::layer`] with values of the reference put in place of ours where `feed` holds them.
    pub fn layer_fed(&self, il: usize, streams: &mut [f32], st: &mut State, taps: &mut Option<&mut Taps>, feed: &Feed<'_>) {
        let c = &self.cfg;
        let l: &Layer<'_> = &self.w.layers[il];
        let cur = self.read(streams, &l.attn_port.read, &l.attn_norm);
        tap::put(taps, tap::ATTN_NORM, il, &cur);
        // read before the mixer writes
        let routed = match &l.ffn {
            FfnW::Moe { moe, .. } => Some(self.read(streams, &moe.read, &moe.pre_exp_norm)),
            _ => None,
        };
        let update = match &l.mixer {
            MixerW::Delta(d) => self.delta(il, d, &cur, st, taps),
            MixerW::Attn(a) => self.attention(il, a, &cur, st, taps),
        };
        let t = prof::span(prof::WRITE);
        math::hc_write(streams, &l.attn_port.mix, &l.attn_port.write, &update);
        drop(t);
        match &l.ffn {
            FfnW::None => debug_assert_eq!(c.ffn[il], FfnKind::None),
            FfnW::Dense { norm, port, up, down } => {
                let cur = self.read(streams, &port.read, norm);
                let mut h = self.mm1(up, &cur);
                tap::put(taps, tap::FFN_UP, il, &h);
                math::relu_sqr(&mut h, c.relu_clamp);
                tap::put(taps, tap::FFN_ACT, il, &h);
                if let Some(theirs) = feed.ffn_act {
                    h.copy_from_slice(theirs);
                }
                let update = self.mm1(down, &h);
                let _t = prof::span(prof::WRITE);
                math::hc_write(streams, &port.mix, &port.write, &update);
            }
            FfnW::Moe { norm, port, moe } => {
                let cur = self.read(streams, &port.read, norm);
                let update = self.moe(il, moe, &cur, routed.as_deref().unwrap(), taps, feed);
                let _t = prof::span(prof::WRITE);
                math::hc_write(streams, &port.mix, &port.write, &update);
            }
        }
        if taps.is_some() {
            tap::put(taps, tap::L_OUT, il, &interleave(streams, c.n_stream));
        }
    }

    /// The head of `build_trunk`: the last read with `output_norm`.
    pub fn head_norm(&self, streams: &[f32]) -> Vec<f32> {
        self.read(streams, &self.w.head_read, &self.w.output_norm)
    }

    /// The read a head makes after layer `il`: the trunk's after its last, the draft block's after its own.
    pub(crate) fn head_of(&self, il: usize) -> (&[f32], &[f32]) {
        match &self.draft {
            Some(d) if il >= self.cfg.n_layer => (&d.head_read, &d.head_norm),
            _ => (&self.w.head_read, &self.w.output_norm),
        }
    }

    /// What the draft block works on (`build_mtp`): the vector of a token (`e`, the first stream of [`Model::embed`]) and `seen`, what the head read of the token before it. As the streams of a
    /// layer, the first of which is the block's.
    pub(crate) fn draft_streams(&self, d: &Draft<'_>, e: &[f32], seen: &[f32]) -> Vec<f32> {
        let n = self.cfg.n_embd;
        let mut eh = math::rms_norm_w(&e[..n], &d.enorm, self.cfg.eps);
        eh.extend(math::rms_norm_w(seen, &d.hnorm, self.cfg.eps));
        let mut x = if self.round { self.mm(&d.eh_proj, &eh) } else { crate::fast::host::mv(crate::fast::kern::simd(), &d.eh_proj, &eh) };
        x.resize(n * self.cfg.n_stream, 0.0);
        x
    }

    /// The trunk went over tokens of `inp`, the `from`-th and those behind it, and its head read `hs` of them: the draft block's attention takes the same tokens in (its cells only; its
    /// experts matter to nobody but the token it guesses from).
    pub(crate) fn follow(&self, st: &mut State, inp: &Input<'_>, from: usize, hs: Vec<Vec<f32>>) {
        let (Some(d), il) = (&self.draft, self.cfg.n_layer) else { return };
        let MixerW::Attn(a) = &self.w.layers[il].mixer else { return };
        let s = crate::fast::kern::simd();
        let mm = |w: &QuantMat<'_>, x: &[f32]| if self.round { self.mm(w, x) } else { crate::fast::host::mv(s, w, x) };
        let first = std::mem::take(&mut st.seen);
        let cell = |i: usize| -> [Vec<f32>; 3] {
            let e = self.embed_in(inp, from + i).expect("a token the trunk has taken");
            let x = self.draft_streams(d, &e, if i == 0 { &first } else { &hs[i - 1] });
            let cur = math::rms_norm_w(&x[..self.cfg.n_embd], &self.w.layers[il].attn_norm, self.cfg.eps);
            let (mut k, mut v) = (mm(&a.wk, &cur), mm(&a.wv, &cur));
            if self.round {
                f16r(&mut k);
                f16r(&mut v);
            }
            [k, v, self.indexer_key(&a.idx, &cur, self.round, &mm)]
        };
        let cells: Vec<[Vec<f32>; 3]> = if hs.len() > 1 { (0..hs.len()).into_par_iter().map(cell).collect() } else { vec![cell(0)] };
        for [k, v, ik] in cells {
            st.kc[il].extend_from_slice(&k);
            st.vc[il].extend_from_slice(&v);
            st.ik[il].extend_from_slice(&ik);
        }
        st.seen = hs.into_iter().next_back().unwrap_or(first);
    }

    /// Forget the draft block's cells beyond the first `n`.
    pub(crate) fn unfollow(&self, st: &mut State, n: usize) {
        let il = self.cfg.n_layer;
        st.kc[il].truncate(n * self.cfg.head_dim);
        st.vc[il].truncate(n * self.cfg.head_dim);
        st.ik[il].truncate(n * self.cfg.idx_dim);
    }

    /// What the draft block expects behind `tok`, the token that comes next in `st`, and behind its own guesses: at most `most` tokens, each with
    /// how likely the block says it is, as long as `more` (given those so far) wants another. `st` is as it was afterwards. Empty without a block.
    pub fn draft(&self, st: &mut State, tok: u32, most: usize, more: &mut dyn FnMut(&[f32]) -> bool) -> Result<(Vec<u32>, Vec<f32>)> {
        let (mut toks, mut said) = (Vec::new(), Vec::new());
        let (Some(d), il) = (&self.draft, self.cfg.n_layer) else { return Ok((toks, said)) };
        let cells = st.kc[il].len() / self.cfg.head_dim;
        let (mut tok, mut seen) = (tok, st.seen.clone());
        let mut run = || -> Result<()> {
            while toks.len() < most && (toks.is_empty() || more(&said)) {
                let mut streams = self.draft_streams(d, &self.embed(tok)?, &seen);
                let on_cards = self.on_engine().and_then(|e| e.lock().unwrap().draft(self, st, &streams));
                let logits = match on_cards {
                    Some(r) => {
                        let (logits, after) = r.map_err(|e| anyhow!("the engine failed in the draft block: {e}"))?;
                        streams = after;
                        logits
                    }
                    None => {
                        self.layer(il, &mut streams, st, &mut None);
                        let (r, n) = self.head_of(il);
                        self.logits(&self.read(&streams, r, n))
                    }
                };
                let (r, n) = self.head_of(il);
                seen = self.read(&streams, r, n);
                let (t, p) = math::top_share(&logits);
                (tok, _) = (t as u32, toks.push(t as u32));
                said.push(p);
            }
            Ok(())
        };
        let done = run();
        self.unfollow(st, cells);
        done.map(|()| (toks, said))
    }

    /// The tokens `toks` with the logits after EACH, `[token][vocabulary]`: a token and its drafts. Up to `Engine::check_most` tokens; afterwards
    /// [`Model::take_back`] may forget the last ones. `None`: the engine cannot (or there is none), nothing was run.
    pub fn check(&self, st: &mut State, toks: &[u32]) -> Result<Option<Vec<f32>>> {
        let Some(e) = self.on_engine() else { return Ok(None) };
        let Some(r) = e.lock().unwrap().check(self, st, toks) else { return Ok(None) };
        let out = r.map_err(|e| anyhow!("the engine failed in {} tokens to check: {e}", toks.len()))?;
        st.pos += toks.len();
        st.toks.extend_from_slice(toks);
        Ok(Some(out))
    }

    /// Most tokens [`Model::check`] takes; 0: none.
    pub fn check_most(&self) -> usize {
        self.on_engine().map_or(0, |e| e.lock().unwrap().check_most())
    }

    /// Make `st` hold its first `keep` tokens only. The ones to go are among those of the last [`Model::check`], its first token stays.
    pub fn take_back(&self, st: &mut State, keep: usize) -> Result<()> {
        if keep == st.pos {
            return Ok(());
        }
        let e = self.on_engine().ok_or_else(|| anyhow!("nothing to take back without an engine"))?;
        e.lock().unwrap().take_back(self, st, keep).map_err(|e| anyhow!("taking tokens back: {e}"))?;
        let c = &self.cfg;
        for il in 0..self.w.layers.len() {
            if c.mixer[il] == Mixer::Attn {
                st.kc[il].truncate(keep * c.head_dim);
                st.vc[il].truncate(keep * c.head_dim);
                st.ik[il].truncate(keep * c.idx_dim);
            }
        }
        st.toks.truncate(keep);
        st.pos = keep;
        Ok(())
    }

    pub fn logits(&self, h: &[f32]) -> Vec<f32> {
        self.mm1(&self.w.output, h)
    }

    /// The tokens `toks` in order; the logits after the last one when asked for. An engine that runs whole layers takes them
    /// together (they follow each other through the layers and share the trips to the cards); otherwise one after the other.
    pub fn forward_all(&self, st: &mut State, toks: &[u32], want_logits: bool) -> Result<Option<Vec<f32>>> {
        if let Some(e) = self.on_engine() {
            if let Some(r) = e.lock().unwrap().tokens(self, st, toks, want_logits) {
                let out = r.map_err(|e| anyhow!("the engine failed in {} tokens: {e}", toks.len()))?;
                st.pos += toks.len();
                st.toks.extend_from_slice(toks);
                return Ok(out);
            }
        }
        let mut last = None;
        for (i, &t) in toks.iter().enumerate() {
            last = self.forward(st, t, want_logits && i + 1 == toks.len(), None)?;
        }
        Ok(last)
    }

    /// Hand one token's choice of experts in layer `il` to the routing scrape, when one is on: the picked experts with their
    /// weights, and (when the caller has them) the router's raw scores of all experts and the runners-up.
    pub fn scrape(&self, il: usize, pos: usize, ids: &[usize], w: &[f32], scores: &[f32], near: &[usize]) {
        if let Some(s) = &self.scraper {
            s.record(il, pos, &[lb_capture::scrape::Route { experts: ids.to_vec(), weights: w.to_vec(), logits: scores.to_vec(), near: near.to_vec() }]);
        }
    }

    /// Read blocks of every size class and write a few tokens in a sequence of its own, so that the cards have built every kernel before the
    /// first request: they build one when it is first used (2 s for those of a written token on two MI25s). Neither the pick counts nor
    /// the scraper see it. Nothing to do without an engine.
    pub fn warm_up(&mut self) -> Result<()> {
        if self.on_engine().is_none() {
            return Ok(());
        }
        self.unseen(|m| m.warm_up_run())
    }

    /// `f` with neither the pick counts nor the scraper seeing it.
    fn unseen<T>(&mut self, f: impl FnOnce(&Self) -> Result<T>) -> Result<T> {
        let (picks, scraper) = (self.picks.take(), self.scraper.take());
        let done = f(self);
        (self.picks, self.scraper) = (picks, scraper);
        done
    }

    /// Milliseconds of passes of these numbers of tokens (each checked and taken back to its first; the middle one of three) behind a text of
    /// some length, and of a draft of the draft block (0: there is none): what a server starts from when it weighs drafts.
    pub fn time_passes(&mut self, sizes: &[usize]) -> Result<(Vec<f64>, f64)> {
        self.unseen(|m| {
            let mut st = m.new_state();
            let tok = |i: usize| (i as u32 * 7919 + 13) % m.cfg.n_vocab as u32;
            m.forward_all(&mut st, &(0..128).map(tok).collect::<Vec<_>>(), true)?;
            let middle = |mut v: Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            let mut out = Vec::new();
            for &n in sizes {
                let mut ms = Vec::new();
                for _ in 0..3 {
                    let (at, t) = (st.pos, std::time::Instant::now());
                    let toks: Vec<u32> = (at..at + n).map(tok).collect();
                    if n == 1 {
                        m.forward(&mut st, toks[0], true, None)?;
                    } else {
                        m.check(&mut st, &toks)?.ok_or_else(|| anyhow!("a pass of {n} tokens to check: the engine takes {}", m.check_most()))?;
                        m.take_back(&mut st, at + 1)?;
                    }
                    ms.push(1e3 * t.elapsed().as_secs_f64());
                }
                out.push(middle(ms));
            }
            let mut ms = Vec::new();
            for i in 0..if m.draft.is_some() { 5 } else { 0 } {
                let t = std::time::Instant::now();
                m.draft(&mut st, tok(i), 1, &mut |_| false)?;
                ms.push(1e3 * t.elapsed().as_secs_f64());
            }
            Ok((out, if ms.is_empty() { 0.0 } else { middle(ms) }))
        })
    }

    fn warm_up_run(&self) -> Result<()> {
            let mut st = self.new_state();
            let mut next = 0u32;
            // a prime step through the vocabulary: other tokens pick other experts, also in other numbers
            for n in [64usize, 24, 8, 1, 1, 1] {
                let toks: Vec<u32> = (0..n)
                    .map(|_| {
                        next = (next + 7919) % self.cfg.n_vocab as u32;
                        next
                    })
                    .collect();
                self.forward_all(&mut st, &toks, true)?;
            }
            for n in 2..=self.check_most() {
                let toks: Vec<u32> = (0..n as u32).map(|i| (next + 7919 * (i + 1)) % self.cfg.n_vocab as u32).collect();
                let at = st.pos;
                self.check(&mut st, &toks)?;
                self.take_back(&mut st, at + n / 2)?;
                self.draft(&mut st, toks[0], 2, &mut |_| true)?;
            }
            Ok(())
    }

    /// Make `st` hold everything of its sequence: an engine that keeps the delta-net layers' state on its cards hands it over.
    /// To be called before a state is copied (a checkpoint); cheap when nothing is out.
    pub fn sync_state(&self, st: &mut State) -> Result<()> {
        if st.host_fresh {
            return Ok(());
        }
        match &self.engine {
            Some(e) => e.lock().unwrap().save_state(st).map_err(|e| anyhow!("fetching the state from the engine: {e}")),
            None => Err(anyhow!("the newest state of this sequence is with an engine that is gone")),
        }
    }

    /// One token. Returns the logits when asked for them (the head costs a product with the whole vocabulary).
    pub fn forward(&self, st: &mut State, tok: u32, want_logits: bool, mut taps: Option<&mut Taps>) -> Result<Option<Vec<f32>>> {
        // an engine that runs whole layers takes the token (nothing can be tapped inside it)
        if let (Some(e), true) = (self.on_engine(), taps.is_none()) {
            if let Some(r) = e.lock().unwrap().token(self, st, tok, want_logits) {
                let out = r.map_err(|e| anyhow!("the engine failed in a token: {e}"))?;
                st.pos += 1;
                st.toks.push(tok);
                return Ok(out);
            }
        }
        // this pass moves the state held here on: fetch it first if an engine has the newest, and the engine's copy is then old
        self.sync_state(st)?;
        st.card = 0;
        self.at.store(st.pos, std::sync::atomic::Ordering::Relaxed);
        let toks = [tok];
        let inp = self.input(st, &toks)?;
        let mut streams = self.embed_in(&inp, 0)?;
        for il in 0..self.cfg.n_layer {
            self.layer(il, &mut streams, st, &mut taps);
        }
        st.pos += 1;
        st.toks.push(tok);
        if self.draft.is_some() {
            let h = self.head_norm(&streams);
            self.follow(st, &inp, 0, vec![h]);
        }
        let done = |m: &Self| -> Result<()> {
            match m.on_engine() {
                Some(e) => e.lock().unwrap().token_done().map_err(|e| anyhow!("the engine at the end of a token: {e}")),
                None => Ok(()),
            }
        };
        if !want_logits {
            done(self)?;
            return Ok(None);
        }
        let h = self.head_norm(&streams);
        tap::put_bare(&mut taps, tap::RESULT_NORM, &h);
        let logits = self.logits(&h);
        tap::put_bare(&mut taps, tap::RESULT_OUTPUT, &logits);
        done(self)?;
        Ok(Some(logits))
    }
}

/// Tokens on their way into a sequence, with the pictures among them ([`Model::input`]).
pub(crate) struct Input<'t> {
    pub toks: &'t [u32],
    /// the cell of the first
    first: usize,
    places: Option<lb_pics::Places>,
}

/// Our streams (`[stream][n]`) in llama.cpp's layout (`[n][stream]`).
pub fn interleave(streams: &[f32], ns: usize) -> Vec<f32> {
    let n = streams.len() / ns;
    let mut out = vec![0f32; streams.len()];
    for s in 0..ns {
        for e in 0..n {
            out[e * ns + s] = streams[s * n + e];
        }
    }
    out
}

/// llama.cpp's layout (`[n][stream]`) as our streams (`[stream][n]`).
pub fn deinterleave(flat: &[f32], ns: usize) -> Vec<f32> {
    let n = flat.len() / ns;
    let mut out = vec![0f32; flat.len()];
    for s in 0..ns {
        for e in 0..n {
            out[s * n + e] = flat[e * ns + s];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_two_stream_layouts_are_each_others_inverse() {
        let ours = vec![1.0f32, 2.0, 10.0, 20.0, 100.0, 200.0];
        let theirs = interleave(&ours, 3);
        assert_eq!(theirs, vec![1.0, 10.0, 100.0, 2.0, 20.0, 200.0]);
        assert_eq!(deinterleave(&theirs, 3), ours);
    }
}
