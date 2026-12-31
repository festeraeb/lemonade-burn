# The engine measures itself

`crates/lb-server/src/learned.rs`. Every model the server loads gets it; no model has to know about it.

**`GET /v1/memory`** says what this process uses now:

| field | what | from |
|---|---|---|
| `devices[].bytes`, `peak_bytes`, `pci`, `uuid` | card memory of this process, now and at most | NVIDIA: driver library (NVML). AMD: the kernel (`/proc/self/fdinfo`, under HIP `/sys/class/kfd`) |
| `pinned_host` | RAM page-locked for the cards | counted where the lock is made (`lb_card_profile::PAGE_LOCKED`) |
| `ram.own`, `shared`, `mapped_file` | the process's own RAM, shared RAM, pages of the model file | `/proc/self/status` |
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
