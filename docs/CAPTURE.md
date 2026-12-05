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
estimated size over the limit is a 400. A capture request runs alone like any other request,
runs its whole prompt (no prompt-cache reuse), and on the device paths that do not have taps
yet falls back to the host path, so it is slower than a plain request.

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
| lfm2 / lfm2moe | device decode and prefill | not yet: a capture request runs the host path |
| qwen35moe, others | | not yet: a capture request is refused |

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
