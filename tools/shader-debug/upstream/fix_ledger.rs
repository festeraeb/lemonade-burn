//! Fix ledger: every past fix, what it claimed, our verdict, and the test that
//! proves it. `shader_debug ledger` re-runs every test, so a later change that
//! undoes an old fix (or exposes one that only compensated for another bug)
//! shows up as a FAIL on that fix's line instead of as vague "garbage again".
//!
//! File: docs/fix_ledger.toml. One `[[fix]]` table per fix.

use serde::Deserialize;
use std::path::Path;
use std::process::Command;

#[derive(Debug, Deserialize, Clone)]
pub struct Ledger {
    #[serde(rename = "fix")]
    pub fixes: Vec<Fix>,
}

#[derive(Debug, Deserialize, Clone)]
pub struct Fix {
    pub id: String,
    /// Commit hash, or a doc reference when the history was squashed.
    pub source: String,
    pub claim: String,
    /// correct | wrong | compensating | partial | unverified
    pub verdict: String,
    #[serde(default)]
    pub note: String,
    /// Arguments after `cargo test --release`, e.g. ["--lib", "rope_tests"].
    /// Empty = no automated proof yet (reported as NO-TEST, never as PASS).
    #[serde(default)]
    pub test: Vec<String>,
    /// Resources the test needs: "gguf" (model file on disk), "vulkan"
    /// (any adapter, lavapipe is fine), "gpu-vram" (a real GPU with room for
    /// the 13 GB model). Missing resources -> SKIP unless --all.
    #[serde(default)]
    pub needs: Vec<String>,
}

pub fn load(path: &Path) -> Result<Ledger, String> {
    let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    toml::from_str(&s).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    Pass,
    Fail(String),
    Skip(String),
    NoTest,
}

/// Run one ledger entry's test from `repo` (the crate root).
pub fn run_fix(repo: &Path, fix: &Fix, available: &[&str], run_all: bool) -> Outcome {
    if fix.test.is_empty() {
        return Outcome::NoTest;
    }
    let missing: Vec<&String> = fix.needs.iter().filter(|n| !available.contains(&n.as_str())).collect();
    if !missing.is_empty() && !run_all {
        return Outcome::Skip(format!("needs {missing:?}"));
    }
    let mut cmd = Command::new(std::env::var("CARGO").unwrap_or_else(|_| "cargo".into()));
    cmd.current_dir(repo).arg("test").arg("--release").args(&fix.test);
    match cmd.output() {
        Ok(o) => {
            let text = String::from_utf8_lossy(&o.stdout).to_string() + &String::from_utf8_lossy(&o.stderr);
            // A filter that matches nothing "passes" with 0 tests: treat as failure.
            let ran = text.lines().any(|l| l.starts_with("test result: ok.") && !l.contains(" 0 passed"));
            if o.status.success() && ran {
                Outcome::Pass
            } else if o.status.success() {
                Outcome::Fail("no test matched the filter (0 passed)".into())
            } else {
                let tail: Vec<&str> = text.lines().filter(|l| l.contains("panicked") || l.contains("FAILED") || l.starts_with("error")).take(4).collect();
                Outcome::Fail(tail.join(" | "))
            }
        }
        Err(e) => Outcome::Fail(format!("spawn cargo: {e}")),
    }
}

/// Detect which `needs` are satisfiable on this host.
pub fn detect_available(gguf: Option<&Path>) -> Vec<&'static str> {
    let mut v = vec![];
    if gguf.map_or(false, |p| p.exists()) {
        v.push("gguf");
    }
    let inst = wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::VULKAN, ..Default::default() });
    if let Some(a) = pollster::block_on(inst.request_adapter(&Default::default())) {
        v.push("vulkan");
        if a.get_info().device_type != wgpu::DeviceType::Cpu && std::env::var("LEDGER_GPU_VRAM_OK").is_ok() {
            v.push("gpu-vram");
        }
    }
    v
}
