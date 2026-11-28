//! shader_debug: correctness tools for the engine's kernels and forward pass.
//! See docs/SHADER_DEBUGGING.md.
//!
//!   shader_debug golden     --gguf F [--tensor T]... [--backend B]... [--blocks N]
//!   shader_debug validate   [--dir shaders]         naga-validate every WGSL (and .spv)
//!   shader_debug wgsl2spv   IN.wgsl OUT.spv          compile + validate with naga
//!   shader_debug logit-diff --gguf F --ref URL --prompt TEXT [--k 10] [--gpu 0]
//!   shader_debug ledger     [--file docs/fix_ledger.toml] [--gguf F] [--all]

use clap::{Parser, Subcommand};
use std::path::{Path, PathBuf};

use cesarops_inference::shader_synth::{fix_ledger, logit_diff, quant_golden as qg};

#[derive(Parser)]
#[command(name = "shader_debug")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Decode real GGUF blocks with each backend and compare with ggml's formulas.
    Golden {
        #[arg(long)]
        gguf: PathBuf,
        /// Tensor names; default = the largest tensor of each supported type.
        #[arg(long)]
        tensor: Vec<String>,
        /// engine-cpu | engine-cpu-safe | wgsl | spirv (repeatable; default all)
        #[arg(long)]
        backend: Vec<String>,
        #[arg(long, default_value_t = 512)]
        blocks: usize,
        /// Override a kernel's SPIR-V binary: TYPE=path.spv (e.g. Q6_K=out/q6k.spv)
        #[arg(long)]
        spv: Vec<String>,
        #[arg(long, default_value = "shaders")]
        shader_dir: PathBuf,
    },
    /// Validate every .wgsl (and .spv) under a directory with naga.
    Validate {
        #[arg(long, default_value = "shaders")]
        dir: PathBuf,
    },
    /// Compile WGSL to SPIR-V with naga (validated). Feed the result to `golden --spv`.
    Wgsl2spv { input: PathBuf, output: PathBuf },
    /// Engine top-k next-token log-probs vs llama-server on the same GGUF.
    LogitDiff {
        #[arg(long)]
        gguf: PathBuf,
        /// llama-server base URL, e.g. http://127.0.0.1:18977
        #[arg(long = "ref")]
        reference: String,
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value_t = 10)]
        k: usize,
        #[arg(long, default_value_t = 0)]
        gpu: usize,
        /// Only query the reference (no engine run); useful when no GPU has room.
        #[arg(long)]
        ref_only: bool,
    },
    /// Re-run every test in the fix ledger.
    Ledger {
        #[arg(long, default_value = "docs/fix_ledger.toml")]
        file: PathBuf,
        #[arg(long)]
        gguf: Option<PathBuf>,
        /// Run entries even when their `needs` are not detected.
        #[arg(long)]
        all: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    let code = match cli.cmd {
        Cmd::Golden { gguf, tensor, backend, blocks, spv, shader_dir } => golden(&gguf, &tensor, &backend, blocks, &spv, &shader_dir),
        Cmd::Validate { dir } => validate(&dir),
        Cmd::Wgsl2spv { input, output } => match std::fs::read_to_string(&input).map_err(|e| e.to_string()).and_then(|s| qg::wgsl_to_spirv(&s)) {
            Ok(words) => {
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&output, bytes).expect("write spv");
                println!("wrote {} ({} words, naga-validated)", output.display(), words.len());
                0
            }
            Err(e) => {
                eprintln!("{}: {e}", input.display());
                1
            }
        },
        Cmd::LogitDiff { gguf, reference, prompt, k, gpu, ref_only } => logit(&gguf, &reference, &prompt, k, gpu, ref_only),
        Cmd::Ledger { file, gguf, all } => ledger(&file, gguf.as_deref(), all),
    };
    std::process::exit(code);
}

fn golden(gguf: &Path, tensors: &[String], backends: &[String], blocks: usize, spv: &[String], shader_dir: &Path) -> i32 {
    let want = |b: &str| backends.is_empty() || backends.iter().any(|x| x == b);
    let mut kernels = qg::default_gpu_kernels(shader_dir);
    for s in spv {
        let (t, p) = s.split_once('=').expect("--spv TYPE=path");
        let ty = qg::GgmlType::from_name(t).unwrap_or_else(|| panic!("unknown type {t}"));
        match kernels.iter_mut().find(|k| k.ty == ty) {
            Some(k) => k.spirv_override = Some(PathBuf::from(p)),
            None => panic!("no GPU kernel registered for {t}; add one in default_gpu_kernels"),
        }
    }
    let mut bs: Vec<Box<dyn qg::DecodeBackend>> = vec![];
    if want("engine-cpu") {
        bs.push(Box::new(qg::EngineBridgeCpu));
    }
    if want("engine-cpu-safe") {
        bs.push(Box::new(qg::EngineSafeLoaderCpu));
    }
    for (name, lang) in [("wgsl", qg::ShaderLang::Wgsl), ("spirv", qg::ShaderLang::SpirV)] {
        if want(name) {
            match qg::WgpuDecodeBackend::new(lang, kernels.clone()) {
                Ok(b) => bs.push(Box::new(b)),
                Err(e) => eprintln!("backend {name} unavailable: {e}"),
            }
        }
    }
    let tol = |_b: &str, _t: qg::GgmlType| qg::Tolerance::default();
    // f16-output kernels get an f16-sized tolerance.
    let tol_f16 = |b: &str, t: qg::GgmlType| {
        if b.starts_with("gpu:") && kernels.iter().any(|k| k.ty == t && k.output == qg::OutputMode::F16) {
            qg::Tolerance { abs: 1e-4, rel: 2e-3 }
        } else {
            tol(b, t)
        }
    };
    match qg::run_suite(gguf, tensors, blocks, &bs, &tol_f16) {
        Ok(reps) => {
            let mut bad = 0;
            for r in &reps {
                println!("{r}");
                if matches!(r.verdict, qg::Verdict::Fail | qg::Verdict::Error(_)) {
                    bad += 1;
                }
            }
            println!("{} checks, {} failing", reps.len(), bad);
            (bad > 0) as i32
        }
        Err(e) => {
            eprintln!("{e}");
            2
        }
    }
}

fn validate(dir: &Path) -> i32 {
    let mut bad = 0;
    let mut n = 0;
    let mut entries: Vec<_> = std::fs::read_dir(dir).expect("read dir").flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
        let res = match ext {
            "wgsl" => std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|s| qg::wgsl_to_spirv(&s).map(|_| ())),
            "spv" => qg::read_spv(&p).and_then(|w| qg::validate_spirv(&w)),
            _ => continue,
        };
        n += 1;
        match res {
            Ok(()) => println!("ok    {}", p.display()),
            Err(e) => {
                bad += 1;
                println!("FAIL  {}: {}", p.display(), e.lines().next().unwrap_or(""));
            }
        }
    }
    println!("{n} shaders, {bad} failing naga validation");
    (bad > 0) as i32
}

fn logit(gguf: &Path, url: &str, prompt: &str, k: usize, gpu: usize, ref_only: bool) -> i32 {
    let r = match logit_diff::LlamaServerRef::new(url) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let tokens = match r.tokenize(prompt) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("reference tokenize: {e}");
            return 2;
        }
    };
    println!("prompt {prompt:?} -> reference tokens {tokens:?}");
    let reference = match r.next_topk(&tokens, k) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("reference completion: {e}");
            return 2;
        }
    };
    if ref_only {
        for (i, c) in reference.cands.iter().enumerate() {
            println!("{i:>3} {:>8} {:>9.4} {:?}", c.id, c.logprob, c.text);
        }
        return 0;
    }
    let runner = match cesarops_inference::gemma4_runner::Gemma4Runner::load(gguf, gpu) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("engine load: {e}");
            return 2;
        }
    };
    let logits = match runner.prefill_last_logits(&tokens) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("engine forward: {e}");
            return 2;
        }
    };
    let mut eng = logit_diff::topk_from_logits("engine", &logits, k);
    for c in eng.cands.iter_mut() {
        c.text = r.detokenize(&[c.id]).unwrap_or_default();
    }
    let d = logit_diff::diff(&eng, &reference);
    for l in &d.lines {
        println!("{l}");
    }
    println!("argmax match: {}  top-{} overlap: {}  max |d logprob|: {:.4}", d.argmax_match, d.k, d.overlap, d.max_dlogprob);
    (!d.argmax_match) as i32
}

fn ledger(file: &Path, gguf: Option<&Path>, all: bool) -> i32 {
    let l = match fix_ledger::load(file) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let default_gguf = PathBuf::from("/mnt/raid0/models/Gemma-4-26B-MoE-IQ4_XS-celeste.gguf");
    let avail = fix_ledger::detect_available(Some(gguf.unwrap_or(&default_gguf)));
    println!("available: {avail:?}");
    let repo = file.parent().and_then(|p| p.parent()).filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut fails = 0;
    for f in &l.fixes {
        let o = fix_ledger::run_fix(repo, f, &avail, all);
        let tag = match &o {
            fix_ledger::Outcome::Pass => "PASS".to_string(),
            fix_ledger::Outcome::Fail(m) => {
                fails += 1;
                format!("FAIL ({m})")
            }
            fix_ledger::Outcome::Skip(m) => format!("SKIP ({m})"),
            fix_ledger::Outcome::NoTest => "NO-TEST".to_string(),
        };
        println!("{:28} {:12} {:13} {}", f.id, f.source, f.verdict, tag);
    }
    (fails > 0) as i32
}
