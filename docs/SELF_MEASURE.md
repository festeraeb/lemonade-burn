# The engine measures itself

`crates/lb-server/src/learned.rs`. Every model the server loads gets it; no model has to know about it.

**`GET /v1/memory`** says what this process uses now:

| field | what | from |
|---|---|---|
| `devices[].bytes`, `peak_bytes`, `pci`, `uuid` | card memory of this process, now and at most | NVIDIA: driver library (NVML). AMD: the kernel (`/proc/self/fdinfo`, under HIP `/sys/class/kfd`) |
| `pinned_host` | RAM page-locked for the cards | counted where the lock is made (`lb_card_profile::PAGE_LOCKED`) |
| `ram.own`, `shared`, `mapped_file` | the process's own RAM, shared RAM, pages of the model file | `/proc/self/status` |
| `pushed_out` | bytes the AMD driver moved from the card to RAM because the card was too full | `/proc/self/fdinfo`: asked for minus resident |
| `learned` | what it wrote down the last time it ran this way | the file below |

A card that neither source knows is left out, never guessed. The driver's own reserve for the whole card is not in it.

**What it writes down.** One line of JSON for each way of running (model file, cards, context, settings) in `LB_LEARNED_DIR`
(default `/var/lib/lemonade/burn-learned`; `0`: none): card memory after loading and at most, what the work added, RAM, reading speed by
prompt length, the middle writing speed, number of requests, the longest prompt. `cesarops-fleet recipe gather` collects the files,
`lb-pack pick` ranks with them.

**What the next start does with it (Qwen 4).** The room kept free for the work was a rule: 1.0 GB + 0.15 MB a batch token. With at least 3
requests behind it, one of them at least a batch long, the engine keeps what it measured + 10 % + 200 MB, and the rest goes to hot
experts. `LB_Q4_SPARE_MB` still wins. After "out of memory" it keeps half more than the last time, never less than the rule.
Not used with pictures.

**A full AMD card gives no error.** The driver moves part of the memory to RAM and the work gets slower. When more than 64 MB stays out while
requests run, the next start keeps that much more room, and 200 MB (`needs_mb`), and later runs do not forget it.

**Free memory on AMD.** `Gpu::free_memory` now reads the amdgpu driver's `mem_info_vram_*`, so the engine sizes the experts to the card there
too, as on CUDA. Before, it took `--gpu-budget-mb` at its word.

**Several agents on one copy.** `lb-pack pick --model FILE --agents 2 --ctx 65536`: one engine per agent, each with its own context and hot
experts, all reading one model file, so the experts are in RAM once. It prints sizes only; the engines then measure themselves.

`LB_LEARNED=FILE` with `LB_GEARS=1` is something else: it compares kernel settings while the engine answers (docs/QWEN4.md).

## Measured
**Quadro P1000 (t440, 4 GB), Qwen 4 IQ2_M, context 4,096, batch 64, no usage list, 2026-12-31.** Two starts, 4 prompts of 488 tokens each.
The engine's own number and all-smi's for the whole card differ by 32 MiB both times.

| | room kept | hot experts | card (own / all-smi) | read | write |
|---|---|---|---|---|---|
| start 1, the rule | 1,009 MB | 0 | 3,346 / 3,378 MiB | 14.3 tok/s | 3.6 tok/s |
| start 2, learned | 206 MB | 510 (547 MB) | 3,868 / 3,900 MiB | 14.0 tok/s | 3.5 tok/s |

No faster: without a usage list the 510 are a guess. All 8 requests passed.

**RX 6700 XT (c4, 12 GB), Qwen 4 IQ2_M, context 16,384, usage list, 2026-12-31.** 3 prompts of about 1,400 tokens and 120 written, each start;
nothing else on the card. The writing speed is the middle one.

| | room kept | experts on the card | pushed out | read | write |
|---|---|---|---|---|---|
| the rule | 1,038 MB | 8,653 MB | not read | 275-363 tok/s | 56 tok/s |
| learned from work alone | 238 MB | 9,453 MB | 335 MiB | 277-311 tok/s | 33 tok/s |
| learned from the push-out | 789 MB | 8,902 MB | 0 | 308-360 tok/s | 61 tok/s |

**Two agents on that one card**, context 32,768 each, 2,200 MB of experts asked for each (the second got 1,836). The second engine took 0.6 GB
more RAM and 5.7 GB of the card. One alone wrote 44 tok/s; both at work at the same time 25 to 40 tok/s each. Two of the six prompts were
still in memory from before, so the total time says nothing about reading. One engine with more experts, asked one after the other, was not compared.

**Push-out counts only when it lasts.** The driver also moves small amounts for a moment (72 MB on a WX 5100 with 1.1 GB free). Only what stays
out over four looks, two seconds apart, makes the next start keep more room.

**More cards, Qwen 4 IQ2_M, 2026-12-31.** Start 1 is the rule, start 2 what the engine learned. Prompts of about 940 tokens on c3.

| card | room kept | hot experts | read | write |
|---|---|---|---|---|
| WX 5100 (c2, 8 GB, Vulkan), start 1 | rule | 3,393 | 54 tok/s | 14.2 tok/s |
| the same, start 2 | 281 MB | 4,071 | 54 tok/s | 14.5 tok/s |
| GTX 1070 (c3, 8 GB, Rust driver), start 1 | rule | 2,654 | 170 tok/s | 24.6-25.8 tok/s |
| the same, start 2 | 225 MB | 3,325 | 176 tok/s | 26.1-26.4 tok/s |
| GTX 1070 + RTX 2060 SUPER, one engine, start 1 | 1,038 MB each | not noted | 256 tok/s | 35.3-36.1 tok/s |
| the same, start 2 | 227 MB each | 9,392 | 277-280 tok/s | 36.3-36.8 tok/s |

The first prompt after a start reads slower (111 tok/s on both cards). The gain in writing is small: the usage list already puts the busiest
experts on the card first.

**Pictures.** The room for a picture of the largest size is learned apart from the text's (`picture_bytes`): only one of at least nine tenths
of the largest size counts, with a tenth and 100 MB on top. Until one was seen the rule stays (650 KB a token and 300 MB).

**Nano Chonk with `LB_NC_EXPERT_MB=auto`.** After the dense matrices are on the card, the engine asks what is free and takes off: the whole
context (`--ctx`), pictures, and the work. The rest is for experts. The cells never grow past `--ctx`; when old and new do not fit
together, the old ones go first and come back from RAM. A number instead of `auto` works as before.

| 2026-12-31 | room kept for the work | experts on the card | read | write |
|---|---|---|---|---|
| MI25 (c4, 16 GB), context 131,072, set by hand | - | 3.4 GB | 120-125 tok/s | 23.2-23.4 tok/s |
| the same, `auto`, start 1 (the rule) | 2,675 MB | 5.6 GB | 125-127 tok/s | 21.7-24.2 tok/s |
| the same, `auto`, start 2 (learned) | 1,948 MB | 6.4 GB | 126-127 tok/s | 24.1-26.2 tok/s |
| Agent-Venus with pictures, P100 (c1, 16 GB), by hand | 10,600 MB asked for, 23 layers whole | - | 208 tok/s | 30.9-31.9 tok/s |
| the same, start 1 (the rule) | 2,713 MB | 8.2 GB | 208-209 tok/s | 30.4-30.7 tok/s |
| the same, start 2 (learned) | 1,905 MB | 9.0 GB | 215-217 tok/s | 31.8-32.4 tok/s |

A text of 110,951 tokens on that MI25: read at 120 tok/s, card at 14.9 of 17.2 GB, writing at 4 tok/s that far in. With a picture of
2,116 tokens after it: 16.4 GB, nothing pushed out.

**Two engines with one copy of the experts** (`LB_NC_SHARE`) must be started alike: another draft file makes another copy, 48 GB for this model.
