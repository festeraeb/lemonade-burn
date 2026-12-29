# Nano Chonk: hand-over, 2026-12-29 10:23 UTC

Branch `cesarops/nanochonk-card-2026-12-29` (local, never pushed). Nothing of this work is running; no card was ever used.

## Done, and how it was seen

| What | Command | Result |
|---|---|---|
| Server on the reference decoder (24f8d7f) | `cargo test --release -p lb-server --features nanochonk` | 67 passed; 36 prompts equal to jinja2's (one of them a refusal) |
| Tool conversation, real model, c4 | `tool_check.py 10.44.0.14:18432` (the weather was made up by the script) | right: `get_weather {"city": "Bergen"}`, then "Yes, it is 4°C in Bergen right now." |
| Its speed, 40 threads | the server's own timings | read 2.28 and 2.37 tok/s, wrote 2.19 tok/s; turn 2 read 32 of 128 tokens (96 kept) |
| Streaming; role "developer" | `tool_check.py`; one request to v2 | "144" and "391", both right |
| Vector products (b6a842c, unfinished) | `cargo test --release -p lb-nanochonk --lib` on t440 | 16 passed, plain and AVX2; the AVX-512 code has NEVER run |

The conversation and the stream ran on binary v1, built just before the last edit ("developer" read as "system"); v2 is b6a842c and answered one question.

## Worth knowing

- **The router reads the streams BEFORE the mixer writes.** A layer's ten experts are known from its input alone, a whole mixer ahead of their use.
- An expert is 3.34 MB (`up` rows `e*4096..`, 768 wide; `down` rows `e*768..`, 4096 wide), 14,336 of them, 280 a token = 0.94 GB. Everything else is
  4.44 GB of Q8_0 a token (delta-net 2.08, attention 0.24, plain feed-forward 0.32, dense part of the expert layers 0.94, head 0.86). Worked out from sizes, not measured.
- MXFP4: 17 bytes for 32 values, exponent byte `e` (scale `2^(e-128)`), low nibble = value j, high = j+16, levels 0 1 2 3 4 6 8 12 and negatives.
  `lb-gguf` has only scalar products for MXFP4 and Q8_0.
- Delta-net rows: q `[head][128]`, k `[update][head][128]`, v `[update][head][64]`. Its state cannot be taken back: 31.6 MB a copy, plus 20 KB a token of keys and values (computed).
- `spin::SpinPool` hands tasks out through one counter; it neither pins threads nor knows the two sockets. `swiglu_jobs` does not fit (no gate here, squared ReLU).
- `nanochonk-check` needs llama.cpp's rounding (`Model::round`), the server runs without it. A fast path needs the same switch to be checked.
- Thinking off = `[THINK][/THINK]` after `[/INST]`; the next turn does not repeat it, so the kept state must lie before it.
- Traps: `wt/` does not build directly (relative path to movidius-rust), use the path below. `ssh c4 'cd X && cmd &'` hangs; use a script.
  c4 has 99 GB available, but 51 GB of that is the model's page cache: no room for a second copy of the experts.

## Where

- t440 `/mnt/ssd5/work/burn-nanochonk-1229/`: `env.sh` (source it), `wt`, `target`; build with `--manifest-path .../x/y/wt/Cargo.toml`.
- t440 `/mnt/fast/burn-nanochonk-1229/` = c4 `/mnt/t440/fast/burn-nanochonk-1229/`: `bin/` (v1, v2), `start-by-hand.txt`, `ask.py`, `tool_check.py`, `tool-check.txt`, logs.
- `ref-long/` beside `wt`: prompt of 2,628 tokens and `run.sh` for the indexer's reference. Stopped after 4 minutes; `dump/` is partial, a new run overwrites it.
- Reference of the three short prompts: `/data/builds/nanochonk-ref-20261229`.

## Not done

Usable speed (processor or card), card path, expert placement, the indexer past 2048 tokens (never run by us at all), prompts of thousands of tokens,
thinking on and `tool_choice` with the real model, five questions in a row, a cut-off request, comparison with llama.cpp (c4, `127.0.0.1:8001`, reachable on c4 only).
