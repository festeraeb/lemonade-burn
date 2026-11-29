//! shader-debug: `golden` = every quant type in a GGUF (largest tensor of each, or --tensor NAME), N real
//! blocks, lb-gguf's CPU decoder vs the ggml reference port. Exit 1 on any FAIL, 2 on errors.
use clap::{Parser, Subcommand};
use lb_shader_debug::quant_golden as qg;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "shader-debug", about = "Correctness tools for lemonade-burn kernels")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Decode real blocks with each backend and compare with the ggml reference port.
    Golden {
        #[arg(long)]
        gguf: PathBuf,
        /// Tensor name (repeatable). Default: the largest tensor of each quant type.
        #[arg(long)]
        tensor: Vec<String>,
        #[arg(long, default_value_t = 2048)]
        blocks: usize,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.cmd {
        Cmd::Golden { gguf, tensor, blocks } => golden(&gguf, &tensor, blocks),
    };
    std::process::exit(code);
}

fn golden(gguf: &std::path::Path, tensors: &[String], blocks: usize) -> i32 {
    let backends: Vec<Box<dyn qg::DecodeBackend>> = vec![Box::new(qg::LbGgufCpu)];
    let reports = match qg::run_suite(gguf, tensors, blocks, &backends, &|_, _| qg::Tolerance::default()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let mut fails = 0;
    for r in &reports {
        println!("{r}");
        if matches!(r.verdict, qg::Verdict::Fail) {
            fails += 1;
        }
    }
    println!("golden: {} reports, {fails} FAIL", reports.len());
    (fails > 0) as i32
}
