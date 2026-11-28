# Inference / shader debug toolkit

Bisect native GPU inference vs llama.cpp reference. Designed for Gemma-4 MoE IQ4_XS first; env vars generalize to new models.

## One-knob layer bisect

```bash
MOE_SLICE_LAYER=0 bash var/forge_collab/tools/capture_attn_sweep.sh
MAX_LAYER=5 bash var/forge_collab/tools/bisect_layers.sh
```

## Umbrella runner

```bash
bash var/forge_collab/tools/run_inference_bisect.sh logit   # logit audit
bash var/forge_collab/tools/run_inference_bisect.sh sweep   # single layer compare
bash var/forge_collab/tools/run_inference_bisect.sh bisect  # layers 0..MAX_LAYER
bash var/forge_collab/tools/run_inference_bisect.sh matvec q   # CPU Q-proj check
bash var/forge_collab/tools/run_inference_bisect.sh matvec o   # CPU O-proj check
```

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `GEMMA4_MODEL` | `/mnt/t440/models/Gemma-4-26B-MoE-IQ4_XS.gguf` | GGUF path |
| `MOE_SLICE_LAYER` | `0` | **Primary bisect knob** |
| `MOE_SLICE_POS` | `4` | Query position (`3x3=` → `=` at pos 4) |
| `MOE_SLICE_SWEEP` | `0` | Set `1` to sweep `MOE_SLICE_POS_LIST` |
| `MOE_SLICE_DIMS` | `16` | Floats per MOE_SLICE line |
| `MOE_COMPARE_TOL` | `0.10` | Relative tolerance for compare |
| `PROMPT` | `3x3=` | Prefill prompt |
| `LLAMA_DEBUG_BIN` | `~/src/llama.cpp/build/bin/llama-debug` | Reference binary |
| `NATIVE_TEST` | `test_gemma4_attn_bisect` | Cargo test crate for native slices |
| `NATIVE_TEST_FN` | `attn_bisect_multi_pos_prefill` | Test function name |
| `MAX_LAYER` | `5` | `bisect_layers.sh` upper bound |
| `GEMMA4_GPU` | `0` | wgpu adapter index |

## llama-debug requirements

- `--tensor-filter '^$'` — avoids cb_eval stderr races with MOE_SLICE lines
- `--flash-attn off` — exposes `kq` / `kqv` tensors (flash path hides scores)

## Compare caveats (do not treat as native bugs)

- `post_q_rope` / `post_k_rope`: llama `Qcur_pos`/`Kcur_pos` slice indexing wrong for head-0
- `attn_scores_h0_*`: llama logs **unscaled** `kq`; native logs scaled by `attention_scale` (1.0 for Gemma-4)

## OpenMemory

```bash
bash scripts/ingest_gemma4_inference_context.sh
```

Records: `data/forge/openmemory_gemma4_inference_records.jsonl`
