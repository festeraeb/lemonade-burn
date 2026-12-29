//! glimmer-run: write text with the CPU reference decoder. It is the yardstick, not the fast path: every token goes through all
//! 28 billion weights on the processor.
//!
//!   glimmer-run --model FILE (--prompt TEXT | --prompt-file FILE) [--n 32] [--bos]
//!
//! The prompt is taken as it is (no chat format: a server renders that from the file's own template). Greedy: the top token each
//! time. Stops at `--n` tokens or at the end-of-text token. Prints the text as it comes, then tokens and seconds.

use anyhow::{bail, Result};
use clap::Parser;
use lb_glimmer::model::argmax;
use lb_glimmer::{text, Cache, Model};
use lb_gguf::GgufSet;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(about = "Muse Glimmer on the processor: greedy text from a prompt")]
struct Args {
    #[arg(long)]
    model: PathBuf,
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    /// Most tokens to write.
    #[arg(long, default_value_t = 32)]
    n: usize,
    /// Put the begin-of-text token before the prompt (llama.cpp's tokenizer adds it for this model).
    #[arg(long)]
    bos: bool,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let prompt = match (&a.prompt, &a.prompt_file) {
        (Some(p), None) => p.clone(),
        (None, Some(f)) => std::fs::read_to_string(f)?,
        _ => bail!("give --prompt or --prompt-file, one of the two"),
    };
    let g = GgufSet::open(&a.model)?;
    let model = Model::load(&g)?;
    let tk = text::tokenizer(&g)?;
    let mut ids = text::encode(&tk, &prompt)?;
    if a.bos {
        ids.insert(0, model.cfg.bos);
    }
    if ids.is_empty() {
        bail!("the prompt has no tokens");
    }
    let mut cache = Cache::new(model.cfg.n_layer);
    let t0 = Instant::now();
    let mut logits = model.forward(&ids, &mut cache, None, false);
    let read_s = t0.elapsed().as_secs_f64();
    eprintln!("[glimmer-run] read {} tokens in {read_s:.1} s ({:.2} a second)", ids.len(), ids.len() as f64 / read_s);
    print!("{prompt}");
    let (t1, mut written) = (Instant::now(), Vec::new());
    for _ in 0..a.n {
        let top = argmax(&logits) as u32;
        if top == model.cfg.eos {
            break;
        }
        written.push(top);
        // print what the tokens so far say beyond what was printed: a token may be half a character
        let all = text::decode(&tk, &written)?;
        let before = text::decode(&tk, &written[..written.len() - 1])?;
        if all.len() >= before.len() && all.is_char_boundary(before.len()) {
            print!("{}", &all[before.len()..]);
            std::io::stdout().flush()?;
        }
        logits = model.forward(&[top], &mut cache, None, false);
    }
    println!();
    let write_s = t1.elapsed().as_secs_f64();
    eprintln!("[glimmer-run] wrote {} tokens in {write_s:.1} s ({:.2} a second)", written.len(), written.len() as f64 / write_s.max(1e-9));
    Ok(())
}
