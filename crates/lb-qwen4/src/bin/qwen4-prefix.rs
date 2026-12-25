//! `qwen4-prefix`: prefix reuse on the device path, measured on a two-turn chat. Turn 1 = system context + user message; its state is
//! checkpointed at the end of the prompt; the assistant answer is generated greedily. Turn 2 = the same context + user message, a (re-rendered)
//! shorter answer, a new user message. Turn 2 is run twice: from position 0, and from the checkpoint. The logits of its last position must agree.
//!
//! `--long FILE` instead: a chain of checkpoints of one long text (each shares the cells of the one before) and the ways back to them: with
//! the text still on the card (only the running state is written) and after another text has run there. Every way must give the logits the
//! text gives when it is simply run again from the start, and a chain must write the same file as one checkpoint of everything. With all
//! expert products on the card (`LB_Q4_EXPERT_MB`) "the same" is bit by bit; where the CPU does some of them, which ones depends on what the
//! card held at that moment, and the differences are printed beside those of the plain second run. `rc` 1: a file, a top-1 or (with
//! `--bits`) a bit is not the same.
use anyhow::Result;
use clap::Parser;
use lb_gguf::GgufSet;
use lb_qwen4::dev::{DevModel, Want};
use lb_qwen4::{argmax, Model};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    model: PathBuf,
    /// token files (u32 LE) concatenated into the shared context
    #[arg(long, value_delimiter = ',')]
    sys: Vec<PathBuf>,
    #[arg(long, required_unless_present = "long")]
    user1: Option<PathBuf>,
    #[arg(long, required_unless_present = "long")]
    user2: Option<PathBuf>,
    /// a token file for the chain of checkpoints
    #[arg(long)]
    long: Option<PathBuf>,
    /// where the chain's checkpoints are taken (ascending; the text goes on for 40 tokens after the last)
    #[arg(long, value_delimiter = ',', default_value = "701,1402,2303")]
    at: Vec<usize>,
    #[arg(long, default_value_t = 2048)]
    ctx: usize,
    /// every logit of the chain must have the same bits
    #[arg(long)]
    bits: bool,
    #[arg(long, default_value_t = 32)]
    gen: usize,
    #[arg(long, default_value_t = 10000)]
    budget_mb: usize,
}

fn rd(p: &PathBuf) -> Result<Vec<u32>> {
    Ok(std::fs::read(p)?.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn prompt(dev: &mut DevModel, toks: &[u32], from: usize) -> Result<Vec<f32>> {
    let nb = dev.batch_cap();
    let mut s = from;
    let mut last = Vec::new();
    while s < toks.len() {
        let e = (s + nb).min(toks.len());
        let w = if e == toks.len() { Want::Last } else { Want::None };
        last = dev.forward_batch(&toks[s..e], s, &toks[..e], w)?;
        s = e;
    }
    Ok(last)
}

/// The text after the last checkpoint: 32 tokens as a batch, then 8 one by one. The logits after the batch and after the last token.
fn end(dev: &mut DevModel, text: &[u32], from: usize) -> Result<Vec<f32>> {
    let mut l = prompt(dev, &text[..from + 32], from)?;
    for i in from + 32..from + 40 {
        let x = dev.forward(text[i], i, &text[..i + 1])?;
        if i == from + 39 {
            l.extend(x);
        }
    }
    Ok(l)
}

/// How two runs of logits (`vocab` a position) differ: (values with other bits, the largest difference, positions with another top-1).
fn compare(a: &[f32], b: &[f32], vocab: usize) -> (usize, f32, usize) {
    assert_eq!(a.len(), b.len());
    let bits = a.iter().zip(b).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
    let most = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    (bits, most, a.chunks(vocab).zip(b.chunks(vocab)).filter(|(x, y)| argmax(x) != argmax(y)).count())
}

fn chain(dev: &mut DevModel, vocab: usize, text: &[u32], at: &[usize], strict: bool) -> Result<bool> {
    let other: Vec<u32> = text[..at[0].min(300)].iter().rev().copied().collect();
    let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
    let _ = prompt(dev, &other, 0)?; // compiles the shaders
    let mut cps: Vec<lb_qwen4::dev::DevCheckpoint> = Vec::new();
    let mut from = 0;
    for &p in at {
        let _ = prompt(dev, &text[..p], from)?;
        let t = Instant::now();
        let cp = dev.checkpoint_after(p, cps.last())?;
        println!("checkpoint after {p} tokens: {:.1} ms, {:.1} MB, of which {:.1} MB shared", ms(t), cp.bytes() as f64 / 1e6, cps.last().map_or(0, |b| b.pieces()[1..].iter().map(|x| x.1).sum()) as f64 / 1e6);
        cps.push(cp);
        from = p;
    }
    let last = cps.len() - 1;
    let t = Instant::now();
    let whole = dev.checkpoint(from)?;
    let t_whole = ms(t);
    let (mut a, mut b) = (Vec::new(), Vec::new());
    whole.write_to(&mut a, lb_qwen4::dev::KvEnc::F32)?;
    cps[last].write_to(&mut b, lb_qwen4::dev::KvEnc::F32)?;
    let mut good = a == b;
    println!("one checkpoint of all {from} tokens: {t_whole:.1} ms; the chain writes the same {} bytes: {}", a.len(), a == b);
    let want = end(dev, text, from)?;
    let mut say = |what: String, got: &[f32], want: &[f32]| {
        let (bits, most, top) = compare(want, got, vocab);
        good &= top == 0 && (bits == 0 || !strict);
        println!("{what}: {bits} of {} logits have other bits, at most {most:.5} apart, {top} of {} top-1 differ", want.len(), want.len() / vocab);
    };
    // the yardstick: the same text, from the start, with the same stops
    let stops = |dev: &mut DevModel, i: usize| at[i..].windows(2).try_for_each(|w| prompt(dev, &text[..w[1]], w[0]).map(|_| ()));
    for _ in 0..2 {
        let _ = prompt(dev, &text[..at[0]], 0)?;
        stops(dev, 0)?;
        let got = end(dev, text, from)?;
        say("from the start again".into(), &got, &want);
    }
    // (which checkpoint, whether the text is still on the card)
    let ways: Vec<(usize, bool)> = [last, 0, last].into_iter().map(|i| (i, true)).chain((0..=last).rev().map(|i| (i, false))).collect();
    for (i, same) in ways {
        if !same {
            let _ = prompt(dev, &other, 0)?;
        }
        let t = Instant::now();
        if same {
            dev.restore_same(&cps[i]);
        } else {
            dev.restore(&cps[i]);
        }
        let t_back = ms(t);
        stops(dev, i)?;
        let got = end(dev, text, from)?;
        say(format!("back to {} tokens in {t_back:.1} ms, {}", at[i], if same { "the text still on the card" } else { "after another text" }), &got, &want);
    }
    // and the other text is not disturbed by what lies behind it
    let clean = prompt(dev, &other, 0)?;
    dev.restore(&cps[0]);
    let again = prompt(dev, &other, 0)?;
    say("the other text from the start, before and after".into(), &again, &clean);
    println!("{}", if good { "ALL THE SAME" } else { "NOT THE SAME" });
    Ok(good)
}

fn main() -> Result<()> {
    let a = Args::parse();
    let g = GgufSet::open(&a.model).map_err(|e| anyhow::anyhow!("{e}"))?;
    let m = Model::load(&g)?;
    let mut dev = DevModel::new(&m, lb_qwen4::dev::open_gpu()?, a.ctx, a.budget_mb)?;
    if let Some(f) = &a.long {
        let text = rd(f)?;
        anyhow::ensure!(a.at.is_sorted() && a.at.last().is_some_and(|p| p + 40 <= text.len().min(a.ctx)), "--at must ascend and end 40 tokens before the text and the context do");
        if !chain(&mut dev, m.cfg.vocab, &text, &a.at, a.bits)? {
            std::process::exit(1);
        }
        return Ok(());
    }
    let (Some(user1), Some(user2)) = (&a.user1, &a.user2) else { unreachable!("clap asks for them") };
    let mut sys = Vec::new();
    for f in &a.sys {
        sys.extend(rd(f)?);
    }
    let (u1, u2) = (rd(user1)?, rd(user2)?);
    let t1: Vec<u32> = [&sys[..], &u1[..]].concat();
    // warm-up (shader compile) on a throwaway sequence
    let _ = prompt(&mut dev, &t1[..t1.len().min(40)], 0)?;
    // turn 1
    let t = Instant::now();
    let mut logits = prompt(&mut dev, &t1, 0)?;
    let t_p1 = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let cp = dev.checkpoint(t1.len())?;
    let t_cp = t.elapsed().as_secs_f64();
    println!("turn 1: {} prompt tokens in {:.2}s ({:.1} tok/s); checkpoint of {} tokens: {:.2}s, {:.1} MB in host memory", t1.len(), t_p1, t1.len() as f64 / t_p1, cp.len, t_cp, cp.bytes() as f64 / 1e6);
    let mut seq = t1.clone();
    let mut ans = Vec::new();
    let t = Instant::now();
    for _ in 0..a.gen {
        let nx = argmax(&logits) as u32;
        ans.push(nx);
        seq.push(nx);
        logits = dev.forward(nx, seq.len() - 1, &seq)?;
    }
    println!("turn 1 answer: {} tokens in {:.2}s ({:.1} tok/s)", a.gen, t.elapsed().as_secs_f64(), a.gen as f64 / t.elapsed().as_secs_f64());
    // turn 2: context + user 1 + the first half of the answer (history re-rendered) + user 2
    let t2: Vec<u32> = [&t1[..], &ans[..a.gen / 2], &u2[..]].concat();
    let t = Instant::now();
    let l_full = prompt(&mut dev, &t2, 0)?;
    let t_full = t.elapsed().as_secs_f64();
    let t = Instant::now();
    dev.restore(&cp);
    let t_rs = t.elapsed().as_secs_f64();
    let l_res = prompt(&mut dev, &t2, cp.len)?;
    let t_res = t.elapsed().as_secs_f64();
    let maxd = l_full.iter().zip(&l_res).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("turn 2 ({} tokens, {} shared with the checkpoint):", t2.len(), cp.len);
    println!("  from position 0: {:.2}s ({:.1} tok/s)", t_full, t2.len() as f64 / t_full);
    println!("  from the checkpoint: restore {:.2}s + {} new tokens, {:.2}s in total ({:.1}x faster)", t_rs, t2.len() - cp.len, t_res, t_full / t_res);
    println!("  last-position logits: top-1 {} vs {}, max |dlogit| {:.5}", argmax(&l_full), argmax(&l_res), maxd);
    Ok(())
}
