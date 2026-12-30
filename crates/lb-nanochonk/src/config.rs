//! The numbers of a `nemochonk` file, read from its metadata (llama.cpp `llama_model_nemochonk::load_arch_hparams`).

use anyhow::{anyhow, bail, Result};
use lb_gguf::{GgufSet, MetaValue};

/// What a layer mixes tokens with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mixer {
    /// gated delta-net (`n_head_kv == 0`)
    Delta,
    /// multi-query attention: `n_head` query heads over one key/value head
    Attn,
}

/// What follows the mixer in a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnKind {
    None,
    /// plain feed-forward of this width
    Dense(usize),
    /// routed experts of this width, in the latent
    Moe(usize),
}

#[derive(Clone, Debug)]
pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_head: usize,
    /// width of one attention head (key and value)
    pub head_dim: usize,
    /// hyper-connection streams
    pub n_stream: usize,
    /// `attention.layer_norm_rms_epsilon`: every RMS norm
    pub eps: f32,
    /// `attention.layer_norm_epsilon`: the two layer norms of the indexer
    pub eps_ln: f32,
    pub mixer: Vec<Mixer>,
    pub ffn: Vec<FfnKind>,
    pub n_expert: usize,
    pub n_expert_used: Vec<usize>,
    /// width of the latent the experts work in
    pub latent: usize,
    pub w_scale: f32,
    pub w_norm: bool,
    /// the router's bias is added to the logits (true) or to the sigmoid scores (false) before the top-k
    pub bias_on_logits: bool,
    pub idx_heads: usize,
    pub idx_dim: usize,
    /// cells an attention token may see; with no more cells than this the indexer selects nothing
    pub idx_top_k: usize,
    pub d_conv: usize,
    /// delta-net heads (`ssm.group_count`)
    pub groups: usize,
    /// key width of a delta-net head (`ssm.state_size`)
    pub d_state: usize,
    /// value width of a delta-net head (`ssm.inner_size / groups`)
    pub d_value: usize,
    /// delta updates a token (llama.cpp sets `ssm_householder_count = 3` for this family)
    pub updates: usize,
    /// lower bound of the decay exponent; 0 = none
    pub decay_min: f32,
    /// `relu(limit * tanh(x / limit))` before the square (llama.cpp sets `relu_clamp = 16`)
    pub relu_clamp: f32,
}

fn per_layer(g: &GgufSet, key: &str, n: usize) -> Result<Vec<usize>> {
    match g.meta().get(key) {
        Some(MetaValue::Array(a)) => {
            if a.len() < n {
                bail!("{key}: {} values, {n} layers", a.len());
            }
            a[..n].iter().map(|v| v.as_u64().map(|x| x as usize).ok_or_else(|| anyhow!("{key}: not a whole number"))).collect()
        }
        Some(v) => Ok(vec![v.as_u64().ok_or_else(|| anyhow!("{key}: not a whole number"))? as usize; n]),
        None => bail!("missing {key}"),
    }
}

impl Config {
    pub fn from_gguf(g: &GgufSet) -> Result<Self> {
        let arch = g.meta_str("general.architecture").unwrap_or("");
        if arch != "nemochonk" {
            bail!("architecture {arch:?}, expected \"nemochonk\"");
        }
        let u = |k: &str| g.meta_u64(&format!("nemochonk.{k}")).map(|v| v as usize).ok_or_else(|| anyhow!("missing nemochonk.{k}"));
        let f = |k: &str| g.meta_f64(&format!("nemochonk.{k}")).map(|v| v as f32).ok_or_else(|| anyhow!("missing nemochonk.{k}"));
        let n_layer = u("block_count")?;
        if g.meta_u64("nemochonk.nextn_predict_layers").unwrap_or(0) != 0 {
            bail!("this file holds a draft (MTP) block; the trunk decoder does not run it");
        }
        let n_embd = u("embedding_length")?;
        let head_kv = per_layer(g, "nemochonk.attention.head_count_kv", n_layer)?;
        let ff = per_layer(g, "nemochonk.feed_forward_length", n_layer)?;
        let ff_exp = per_layer(g, "nemochonk.expert_feed_forward_length", n_layer)?;
        let mixer = head_kv
            .iter()
            .enumerate()
            .map(|(i, &k)| match k {
                0 => Ok(Mixer::Delta),
                1 => Ok(Mixer::Attn),
                _ => Err(anyhow!("layer {i}: {k} key/value heads, this family has 0 (delta-net) or 1")),
            })
            .collect::<Result<Vec<_>>>()?;
        let ffn = (0..n_layer).map(|i| if ff_exp[i] > 0 { FfnKind::Moe(ff_exp[i]) } else if ff[i] > 0 { FfnKind::Dense(ff[i]) } else { FfnKind::None }).collect();
        let groups = u("ssm.group_count")?;
        let d_state = u("ssm.state_size")?;
        let inner = u("ssm.inner_size")?;
        let bias = g.meta_str("nemochonk.router_bias_space").unwrap_or("");
        if bias != "score" && bias != "logit" {
            bail!("router bias space {bias:?}, expected \"score\" or \"logit\"");
        }
        let w_norm = matches!(g.meta().get("nemochonk.expert_weights_norm"), Some(MetaValue::Bool(true)));
        let c = Config {
            n_layer,
            n_embd,
            n_vocab: g.meta_u64("nemochonk.vocab_size").map(|v| v as usize).or_else(|| g.tensor("token_embd.weight").map(|t| t.n_elems() / n_embd)).ok_or_else(|| anyhow!("no vocabulary size"))?,
            n_head: u("attention.head_count")?,
            head_dim: u("attention.key_length")?,
            n_stream: u("hyper_connection.count")?,
            eps: f("attention.layer_norm_rms_epsilon")?,
            eps_ln: f("attention.layer_norm_epsilon")?,
            mixer,
            ffn,
            n_expert: u("expert_count")?,
            n_expert_used: per_layer(g, "nemochonk.expert_used_count", n_layer)?,
            latent: u("moe_latent_size")?,
            w_scale: f("expert_weights_scale")?,
            w_norm,
            bias_on_logits: bias == "logit",
            idx_heads: u("attention.indexer.head_count")?,
            idx_dim: u("attention.indexer.key_length")?,
            idx_top_k: u("attention.indexer.top_k")?,
            d_conv: u("ssm.conv_kernel")?,
            groups,
            d_state,
            d_value: inner / groups.max(1),
            updates: 3,
            decay_min: g.meta_f64("nemochonk.ssm.decay_min").unwrap_or(0.0) as f32,
            relu_clamp: 16.0,
        };
        // the same refusals as llama.cpp's loader
        if c.d_state != 128 || u("ssm.time_step_rank")? != c.groups || c.groups == 0 || inner != 64 * c.groups || c.d_conv != 4 || c.n_stream != 3 {
            bail!("unsupported NemoChonk configuration");
        }
        if u("expert_gating_func")? != 2 {
            bail!("the router of this family is a sigmoid (expert_gating_func 2)");
        }
        if u("expert_shared_count")? != 1 {
            bail!("this family has one shared expert");
        }
        if g.meta_f64("nemochonk.expert_weights_norm_eps").unwrap_or(0.0) != 0.0 {
            bail!("expert_weights_norm_eps is not handled");
        }
        if c.d_value > c.d_state {
            bail!("delta-net value width {} above its key width {}", c.d_value, c.d_state);
        }
        Ok(c)
    }

    /// Take in the layer of the draft file `g` as layer `n_layer`, behind the trunk's (`n_layer` stays the trunk's number).
    pub fn add_draft(&mut self, g: &GgufSet) -> Result<()> {
        if g.meta_str("general.architecture") != Some("nemochonk") || g.meta_u64("nemochonk.nextn_predict_layers") != Some(1) {
            bail!("not a file with the draft (MTP) block of a nemochonk model");
        }
        let n = g.meta_u64("nemochonk.block_count").unwrap_or(0) as usize;
        let same = |k: &str, v: usize| g.meta_u64(&format!("nemochonk.{k}")) == Some(v as u64);
        if n != self.n_layer + 1 || !same("embedding_length", self.n_embd) || !same("expert_count", self.n_expert) || !same("moe_latent_size", self.latent) || !same("attention.head_count", self.n_head) || !same("attention.indexer.top_k", self.idx_top_k) {
            bail!("the draft block belongs to another model ({n} blocks, this one has {} and the draft)", self.n_layer);
        }
        let ff = per_layer(g, "nemochonk.expert_feed_forward_length", n)?[self.n_layer];
        self.mixer.push(Mixer::Attn);
        self.ffn.push(FfnKind::Moe(ff));
        self.n_expert_used.push(per_layer(g, "nemochonk.expert_used_count", n)?[self.n_layer]);
        Ok(())
    }

    /// channels of the delta-net's convolution: q, then `updates` keys, then `updates` values, each for every head
    pub fn conv_channels(&self) -> usize {
        self.groups * (self.d_state + self.updates * (self.d_state + self.d_value))
    }
}
