# Captures: looking inside a model while it runs

The engine can write out two things about a request:

- the **routing scrape**: which experts each token was routed to (MoE models). NautiBurn
  ingests these files. Unchanged by this work; the writer only moved crates.
- a **value capture**: the numbers at chosen points of chosen layers for chosen token
  positions, dense or MoE, written as one safetensors file.

Both live in `crates/lb-capture`.

## Asking for a capture

Start the server with `LB_CAPTURE_DIR=/some/dir` (its own directory, never the routing
scrape directory: the scrape puller empties that one). Without it every capture request is
refused. `LB_CAPTURE_MAX_VALUES` (default 2^26) limits the size of one capture.

Run a text without generating:

```sh
curl -s localhost:8130/v1/capture -H 'Content-Type: application/json' -d '{
  "text": "The boat left the harbour at dawn.",
  "capture": {"layers": [4, 8], "taps": ["l_out", "ffn_out"], "positions": "all", "scope": "prompt"}
}'
```

Or add the same `capture` object to a `/v1/chat/completions` or `/v1/completions` request to
capture while it generates. The reply carries
`"lb_capture": {"path": ..., "n_tokens": ..., "bytes": ..., "tensors": [{"name", "shape"}]}`,
or `{"error": ...}`. `/v1/models` shows `"lb_capture": true` when the server takes captures.

| Field | Values |
|---|---|
| `layers` | layer numbers; empty or absent = every layer |
| `taps` | any of the names below |
| `positions` | `"all"`, `"mean"`, `{"every": k}`, `{"last": k}` |
| `scope` | `"prompt"`, `"generated"`, `"all"` (default) |
| `tag` | free text copied into the file |

A request is checked before it runs: unknown layer, a router tap on a dense model, or an
estimated size over the limit is a 400. A capture request runs alone like any other request
and runs its whole prompt (no prompt-cache reuse). On lfm2 / lfm2moe it runs on the device
paths (decode and prefill) like a plain request, at a small cost (see below); a family whose
device path has no taps yet refuses the request.

## Taps

Names follow llama.cpp's eval-callback names so a capture can be laid beside a llama.cpp
dump; a family whose graph names a point differently keeps its own alias table.

| Tap | What it is | Row width |
|---|---|---|
| `l_out` | residual stream after the layer | n_embd |
| `ffn_inp` | residual stream after the layer's mixer (attention, conv), before the FFN | n_embd |
| `attn_out` | what the mixer added to the residual stream | n_embd |
| `ffn_out` | what the FFN or MoE block added to the residual stream | n_embd |
| `ffn_moe_logits` | router logits | n_expert |
| `ffn_moe_topk` | selected expert ids (U32) | top-k |
| `ffn_moe_weights` | weights of the selected experts | top-k |

`l_out[N-1] + attn_out[N] = ffn_inp[N]` and `ffn_inp[N] + ffn_out[N] = l_out[N]`. A device
path that never holds `attn_out` or `ffn_out` by itself computes them from those sums on the
host and lists them in the file's `derived` metadata.

## The file

`<LB_CAPTURE_DIR>/cap-<epoch>-<seq>.safetensors`, written through a temporary file.

- `token_ids` U32[n]: prompt then generated tokens.
- `positions` U32[p]: the token positions kept (shared by all taps; if taps kept different
  positions each gets `positions/<name>`).
- `<tap>-<layer>` F32[p, width] (U32 for `ffn_moe_topk`); with `positions: "mean"` one row.
- metadata: `schema` (`lb-capture/1`), `model_id`, `arch`, `request_id`, `n_prompt`,
  `n_tokens`, `positions`, `scope`, `rows` (rows per tensor), `derived`, `tag`, `engine`.

The last generated token is sampled but never fed back, so positions stop one before the
end of `token_ids` when a request generates.

Read it in Python with `safetensors.numpy.load_file(path)` or, with numpy alone,
`scripts/capture/read_capture.py`.

## What has taps today

| Family | Path | Taps |
|---|---|---|
| lfm2 / lfm2moe | host (CPU) | `l_out`, `ffn_inp`, `attn_out`, `ffn_out`, `ffn_moe_topk`, `ffn_moe_weights` |
| lfm2 / lfm2moe | device decode and device prefill (CUDA and wgpu builds) | `l_out`, `ffn_inp`, `ffn_moe_topk`, `ffn_moe_weights`; `attn_out`, `ffn_out` derived (listed in `derived`) |
| qwen35moe | host (CPU) reference decoder, `Model::forward_hub` and `qwen35-hidden --capture` (not wired into the server) | `l_out`, `ffn_inp`, `attn_out`, `ffn_out`, `ffn_moe_topk`, `ffn_moe_weights` (checked on a synthetic model only) |
| mimo2 | check binary only (`mimo2-check --capture`, not the server) | `l_out` only, rows of n_embd |
| deepseek4 | check binary only (`ds4-check --capture`, not the server) | `l_out` only, rows of hc * n_embd (all 4 hyper-connection streams) |
| others | | not yet: a capture request is refused |

The qwen35moe CPU taps were checked against the pass's own tracer values on a small synthetic model (bit for bit, both sum
identities, logits unchanged when armed). `qwen35-hidden --capture` has not yet been run on a real model beside llama.cpp's
callback dump (`ref_hidden.bin`), so by the rule below the family is not done.

`ffn_moe_logits` has no tap on any lfm2 path (the device routers never keep the logits in a
buffer, the host router returns only the chosen experts): a request for it alone ends with
"the capture collected no rows".

The older in-memory capture (`Lfm2::set_capture`, `CapturedLayer`) still sends every pass to the
host path; only the hub (`lb_capture`) has device taps.

### How the lfm2 device paths tap (`device_decode.rs`, `device_prefill.rs`)

The fused device kernels hold only the residual stream `x`, updated in place: after a layer's
second `add_rms_norm` it is that layer's `ffn_inp`, after the next layer's pre-norm (or the final
norm) it is that layer's `l_out`. An armed pass asks the hub once what it wants (`TapPlan`) and
copies `x` at those points:

- **decode**: into one persistent `[2 * n_layer, n_embd]` buffer (row `2L` = `ffn_inp`, `2L+1` =
  `l_out`), read together with the token's logits and routes. No extra sync. A token with a
  capture armed runs un-graphed under `LB_DD_GRAPH`, so the recorded graph is the plain token's.
- **prefill**: `ffn_inp` into a buffer of the chunk's size, and the layer's closing fence
  (`sync_recycle`) becomes a read of that buffer, of `x` (`l_out`) and of the routes for a tapped
  layer. Same number of syncs; layers not tapped keep the fence.
- `attn_out[N] = ffn_inp[N] - l_out[N-1]` (the embedding for layer 0) and
  `ffn_out[N] = l_out[N] - ffn_inp[N]` on the host. Asking for either makes the pass copy the
  residual points it needs, wanted or not.
- Routes come from the read-back the scraper already uses (the same rows the scrape file gets).
- A device pass that is abandoned and re-run on the host rolls its staged rows back.
- With nothing armed the cost is one atomic load per pass (`hub_armed`).

Measured 2026-12-05 on one Tesla P100 (CUDA build, whole-layer residency, LFM2.5-24B-A2B Q4_0;
42 prompt tokens then 8 decode tokens): the pass takes 0.68 s unarmed, 0.70 s with every tap
on 5 layers armed, 0.76 s with every tap on all 40 layers. The same check also passed on the
same card through the wgpu build (Vulkan). Not run on hardware: the prefill card split
(`LB_PREFILL_CARD`), the E2 expert cache decode, in-box cards; their tap code is the same
copies of `x`, but no test has covered them.

Checked by `lfm2-tapcheck` (below). The derived taps lose precision where the residual stream is
large next to what the block added (worst seen: `attn_out` at the BOS position, about 2.5e-4
relative L2 against the host's directly computed value, where the residual taps agree to 4e-6).

## Checked on c1's AMD cards (2026-12-05, wgpu/Vulkan, RADV)

Bundle `/mnt/models/engines/lemonade-burn/20261205-capture-e420df2` on c1, LFM2.5-24B-A2B Q4_0.
Logs and the scripts that produced them: `docs/capture-results/c1-2026-12-05/`.

| Check | Result |
|---|---|
| `lfm2-tapcheck`, WX 9100 (all layers on the card; device prefill + decode) | pass; worst residual 2.6e-6, worst derived 1.6e-4 relative L2; routes identical; armed logits == unarmed, bit for bit |
| `lfm2-tapcheck`, RX 6700 XT (`--host-moe`, 9000 MB; device decode, host-run MoE layers) | pass; worst residual 9.2e-7, worst derived 1.9e-6 |
| `lfm2-tapcheck --w2w-placement`, two cards (RX 6700 XT trunk, WX 5100 layers 28-39) | pass; worst residual 9.1e-7, derived 1.8e-6; routes of in-box layers identical |
| `c1_agree.sh` (322 positions against the CUDA reference), old bundle vs new, WX 9100 | both 322/322 top-1, max logit diff 1.764e-5, same KLD |
| `c1_short.sh` decode speed, nothing armed, old/new alternating x3, WX 9100 | old 9.02 / 8.85 / 9.02 tok/s; new 9.22 / 9.15 / 9.22 (the new build also carries later kernel commits, so this shows no loss, not what captures cost) |
| Server, two-card seat layout, capture vs a CPU-only server on the same text | same tensors, positions and routes; residual taps within 1e-5 relative L2 |
| Server, two-card layout, chat with and without a capture | same text; 21.3 tok/s with, 21.9 without (one run each) |
| Routing scrape files, old server vs new, same requests | byte-identical apart from the request id, after the first request (see below) |
| Through lemond's adapter (`user.lfm25-burn-vk`): load, chat, chat with `capture` | loads in 175 s; lemond passes the `capture` field and returns `lb_capture` |

Two faults found by these checks and fixed:
- Capture: on decode tokens the routes of layers on an in-box (second) card were written as zeros,
  because that card's routes were fetched only when the routing scrape was on. The residual taps
  were right. `lfm2-tapcheck --w2w-placement` now covers the layout.
- Routing scrape, older than this work: the server's warm-up pass left its routes pending, so the
  first request after every start wrote them into its scrape files (a 22-token prompt's prefill
  file held 1672 rows, 836 of them the warm-up's). The server now drops them after the warm-up.
  Files from later requests are unchanged.

2026-12-06, RX 6700 XT (0c:00.0), same model: the E2 expert-cache decode with a capture armed
(`lfm2-tapcheck --cache-mb 4096`, new option: no resident layers, 801 unseeded cache slots, misses on
the host): PASS, 8 device decode tokens per run, no fallback, logits armed == unarmed bit for bit,
28/28 tensors in tolerance, worst residual 9.2e-7, worst derived 1.9e-6; 3.11 s armed vs 3.22-3.26 s
unarmed (one run each). Log: `docs/capture-results/c1-2026-12-06/rx6700xt-cache.log`.
Not checked on c1: a capture armed mid-sequence. The RX 570 is no longer in c1 (a second MI25 took
its slot on 12-06), so that item is dropped.

## Adding taps to a forward pass

```rust
if let Some(hub) = self.hub_armed() {            // one atomic load when nothing is armed
    if hub.want(layer, Tap::LOut) {
        hub.put(layer, Tap::LOut, pos0, n_embd, &rows);   // rows.len() / n_embd tokens from pos0
    }
}
// end of a pass that will not be run again:
hub.commit();          // or hub.rollback() when the pass is abandoned and re-run elsewhere
```

- Ask `want` before copying or reading anything back from a device.
- `put` rows for the same position twice is harmless (a re-run pass): the later row wins,
  and a mean counts each position once.
- A model takes its hub in `attach_hub` and calls `hub.set_model(..)` with its sizes; the
  server does the rest (`Decoder::attach_capture`).
- A new family is not done until a test shows its capture file equals an independent
  reference (llama.cpp's callback dump where one exists, the family's own CPU reference
  otherwise) and that arming a capture changes no logit.

## Tests

- `cargo test -p lb-capture`: pinned bytes of a routing scrape file, safetensors layout,
  the hub against a plain re-computation (seeded), refusals.
- `cargo test -p lb-lfm2 --test capture`: on the synthetic model, the file equals the
  in-memory `CapturedLayer` bit for bit, taps add up to the residual stream, no logit changes.
- `lfm2-tapcheck` (`--features cuda` or `gpu`, a real model on a card): one prefill plus
  teacher-forced decode tokens, run on the device paths unarmed (twice), on the device paths
  armed, and on the host path armed. Gates: arming changes no device logit (bit for bit); per
  tap and layer, max relative L2 of device against host within `--tol-residual` (1e-2) for
  `l_out` / `ffn_inp` and `--tol-derived` (5e-2) for `attn_out` / `ffn_out`; routes identical or
  every differing position a near tie of the host router's selection scores; the device file
  marks the derived taps. `--graph` (graph replay in the unarmed runs), `LB_PREFILL_UBATCH=16`
  (several chunks, GEMM and rows kernels), `--host-moe --gpu-budget-mb 9000` (host-run MoE
  layers inside the device token) cover the other branches. `lfm2-check` has no numeric logit
  tolerance (its gates are top-1 agreement and greedy identity); the tolerances above are this
  check's own, and on a P100 the measured values are three to four orders of magnitude inside them.

## qwen4exp (CPU path)

`lb-qwen4` has taps on its CPU forward (`Model::forward_hub`), served by `lemonade-burn-server --features qwen4`. Rows are
`hc * n_embd` = 8192 values wide, because the residual stream is 4 hyper-connection streams: `l_out` / `ffn_inp` are the whole stream
state (stream `s` at offset `s * 2048`), `attn_out` / `ffn_out` are what the block ADDED to each stream (`block * 2 sigmoid(inject_s)`), so
`ffn_inp = layer input + attn_out` and `l_out = ffn_inp + ffn_out` hold per stream. Router taps as for the other MoE models. Checked
against llama.cpp b12973's callback dump and for "arming changes no logit" (bit-identical): see `docs/QWEN4.md`.
