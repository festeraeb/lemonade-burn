# shader-debug (lemonade-burn port)

Correctness tools for engine kernels and the forward pass, judged by output only:

- **`golden`**: decodes N real blocks of a GGUF tensor with a line-for-line port of ggml's
  `dequantize_row_*` and compares each backend (CPU decoder, WGSL, SPIR-V). Reports max abs/rel
  error, the first mismatch as (block, sub-block, index) and bad counts per sub-block, which
  usually names the bug (every odd index wrong = nibble order; one sub-block wrong = scale packing).
- **`logit-diff`**: engine top-k next-token log-probs vs llama.cpp on the same GGUF.

## Provenance

`upstream/` is a verbatim snapshot (do not edit it; port into `src/`):

| File | Source |
|---|---|
| `quant_golden.rs`, `logit_diff.rs`, `fix_ledger.rs`, `shader_debug.rs`, `SHADER_DEBUGGING.md` | `festeraeb/backup-festeraeb-cesarops-inference@4db532d` (`src/shader_synth/`, `src/bin/`, `docs/`) |
| `forge_collab_tools/*` | `festeraeb/wreckhunter2000-clean@cbef38e` `var/forge_collab/tools/` (Gemma-4 layer bisect vs `llama-debug`) |

Upstream is wired to the `cesarops_inference` engine (Gemma-4). The port below swaps those seams
for lemonade-burn crates; everything else stays as upstream wrote it.

## Port spec (crate `lb-shader-debug`, bin `shader-debug`)

Workspace member `tools/shader-debug` (add to `members`, NOT `default-members`).
Deps: `lb-gguf`, `lb-inkling2` (workspace), `clap`, `serde`, `serde_json`, `anyhow`, `half`,
`reqwest = { version = "0.12", default-features = false, features = ["json", "rustls-tls", "blocking"] }`.
No tokio: use `reqwest::blocking` in `LlamaServerRef`. GPU backends (`wgsl`, `spirv`: wgpu/naga)
go behind a `gpu` feature that is off by default; it is fine to leave them out in the first pass.

`src/quant_golden.rs` = upstream with these changes only:
1. Delete `EngineBridgeCpu` and `EngineSafeLoaderCpu`. Add `LbGgufCpu`: `name() = "lb-gguf"`,
   `decode(t, raw)` = `lb_gguf::GgmlType::from_id(t.id()).dequant_row(raw, &mut out)` where
   `out.len() = raw.len() / t.block_bytes() * t.block_elems()`; return `Ok(None)` if lb-gguf has
   no block layout for the type (`block()` is `None`).
2. `run_suite`: open with `lb_gguf::GgufSet::open(gguf)`; iterate its tensor infos for the
   "largest tensor per quant type" default; bytes from `GgufSet::tensor_bytes(name)`.
3. Add reference decoders for the types Inkling uses that upstream lacks: `NVFP4` (and `MXFP4`
   if trivial), ported line for line from ggml (`ggml/src/ggml-quants.c` `dequantize_row_nvfp4`
   in `/data/builds/llama-nautiburn-mainline` on the T440). Add a unit test with one hand-built block.

`src/logit_diff.rs` = upstream, with `LlamaServerRef` on `reqwest::blocking` and `tokenize(text, add_special: bool)`.
Add an offline reference: `RefLogits { path: logits.f32, ids: ids.txt, n_vocab }` that returns the
row for a given global token position (rows are `[n_tokens_total][n_vocab]` LE f32, prompts concatenated
in `ids.txt` order).

`src/main.rs` subcommands:
- `golden --gguf X [--tensor NAME]... [--blocks 2048] [--backend lb-gguf|wgsl|spirv]...` (exit 1 on any FAIL).
- `logit-diff --gguf X --k 10 (--ref URL --prompt TEXT | --ref-logits logits.f32 --ids ids.txt [--prompt-index i] [--positions last|all|a,b,c])`
  Engine = `lb_inkling2::Model::load(&GgufSet)` + `forward_all(tokens, &mut Cache::new(cfg), None)`
  (see `crates/lb-inkling2/src/bin/inkling2-check.rs` ~line 1183 for the exact load sequence).
  Inkling has no BOS: pass `add_special=false` to `/tokenize`. Print upstream's per-position table and a
  summary line `argmax match a/b  mean top-k overlap  max |d logprob|`; exit 1 if any argmax differs.

Tests: `cargo test -p lb-shader-debug` must pass offline (no model, no server): reference-decoder
unit tests from upstream, the NVFP4 block test, `topk_from_logits`/`diff` tests, `RefLogits` row indexing
on a tiny synthetic file.

## Running it

See `.claude/skills/shader-debug/SKILL.md`.
