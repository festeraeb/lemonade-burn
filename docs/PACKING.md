# Expert packing from our own routing recordings (`lb-pack`)

Which experts of a mixture-of-experts model belong on the card, and what the rest of the model needs where. Written 2026-12-21.
**Every percentage here is a replay of recorded routing: the share of expert lookups the card would have served. None of it is a speed.**

## The tool (`crates/lb-calibrate`, `src/pack/`, binary `lb-pack`)

* `lb-pack fold` turns routing scrapes (folders, or `zstd -dc DAY.tar.zst |` with `--tar`) into one compact file per model. Picks only: no prompt text, no token ids.
* `lb-pack replay` builds layouts on the earlier recordings and scores them on the later ones. The cut is at a day change if one leaves 40-90 % of the
  tokens before it, else between two answers. Later records that repeat an earlier one exactly are left out. Raw counts, nothing smoothed.
* `lb-pack plan` takes a file's real tensor sizes, the free card memory (`--live` reads all-smi, `--snapshot` a saved reading, or `--free-mib`), RAM, context,
  K/V format and the recordings, and prints what goes on the card, into RAM and stays on disk, with bytes per line. `--write DIR` saves the profile per model and card kind.
* `lb-pack show FILE` prints a saved profile.

One planner: the expert choice is `lb_lfm2::moe::Placement`, now also right for layers of different expert size and for looped models (`plan_with_passes`).
`packing/<model>.use.txt` holds the counts as `layer expert count`; `lemonade-burn-server --placement-from-scrapes` takes that file as well as a scrape folder,
and Nauti-Strata's `--expert-profile` reads the same lines (give it a copy: it writes back). `packing/<model>.lbq4prf` is the form `LB_Q4_PROFILE` reads.
Speeds in a plan are labelled `measured` (card-speeds.json) or `outside-estimate` (outside-recipes.json); an outside number shows only when nothing was measured.

**Qwen 4 since 2026-12-25:** the plan is no whole layers and the most used experts of every layer on the card (`LB_Q4_RES=0`, `--gpu-budget-mb`), which was fastest on
an MI25, an RX 6700 XT and a GTX 1070 (docs/QWEN4.md rounds 22 to 24). On a CUDA card that holds every expert all layers stay whole; on the AMD cards not even then. The
plan no longer names `LB_Q4_SLOTS`, which turns the engine's measured path off. `--reserve-mib` in `packing/` is what makes the budget the one that ran on that card: MI25 2847,
RX 6700 XT 1993, GTX 1070 2586. The two RTX 2060 plans take the GTX 1070's reserve and have not run. The next section is about the engine of 12-07; `--layout whole-ring` still makes that plan.

## Does the planner agree with what was measured?

For Qwen4 the plan replays every split between whole layers and cache ring, and ranks them by host passes and copies, priced with the per-pass and per-copy
times of docs/QWEN4.md round 7. With the expert budgets of that round's MI25 speed table (6, 8 and 12 GB) it picks **10, 19 and 38 whole layers: the fastest
row of the table each time**. The recordings are from 12-19..12-21, the speed table from 12-07, so the routing was not fitted to it; the prices do come from the
same round, and the table only tried two to four splits a budget. The engine's own rule takes 12 whole layers at 8 GB (measured 8.5-9.7 tok/s against 9.7-10.9).

## Replay

Card budget = card size - weights outside the experts - 16K context at f16 - 1 GiB. *even*: the same number from every layer. *by use*: most used per byte over all layers.
*fixed ceiling*: a layout built on the scored tokens themselves, the most a fixed layout could reach. *cache*: the engine's SLRU ring over all layers, seeded with the
most used, and how many experts it copies to the card per token. *swaps*: fixed layout corrected every 3 tokens, up to 32 experts, counts decaying 0.98 a token
(the settings reported for Basalt). *14% held* is the reported Basalt case (about 70 % of lookups).

### Generated tokens

| model (days; tokens built on + scored on; share of experts that serve 80 % of the later picks) | card | held % | even | by use | by use per layer | fixed ceiling | cache (copies/token) | swaps | 1-(1-f)^3 |
|---|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b (12-19..12-21; 46,181 + 16,849; 47 %) | 8 GiB | 42.8 | 42.2 | 75.6 | 75.3 | 90.4 | 92.8 (23) | 91.4 | 81.3 |
|  | 12 GiB | 77.3 | 78.0 | 97.9 | 97.5 | 99.5 | 99.4 (2) | 99.5 | 98.8 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.5 | 27.4 | 27.8 | 56.6 | 69.5 (98) | 63.2 | 36.4 |
| qwen3.6-35b-a3b-q5_k_m (12-19..12-20; 125,096 + 49,556; 50 %) | 8 GiB | 23.6 | 22.2 | 53.6 | 53.7 | 59.1 | 73.1 (86) | 70.2 | 55.3 |
|  | 12 GiB | 42.3 | 40.8 | 74.0 | 73.8 | 78.7 | 88.2 (38) | 86.1 | 80.8 |
|  | 16 GiB | 61.1 | 60.9 | 87.9 | 87.4 | 91.1 | 95.3 (15) | 94.7 | 94.1 |
|  | 14% held | 14.0 | 13.4 | 39.5 | 39.0 | 44.4 | 59.2 (131) | 56.7 | 36.4 |
| qwen3.6-35b-a3b (11-03..12-07; 1,498,846 + 224,617; 58 %) | 8 GiB | 23.6 | 23.2 | 42.7 | 42.3 | 56.0 | 72.4 (88) | 67.7 | 55.3 |
|  | 12 GiB | 42.3 | 42.5 | 65.2 | 65.2 | 77.3 | 87.7 (39) | 85.6 | 80.8 |
|  | 16 GiB | 61.1 | 60.9 | 82.6 | 82.6 | 91.0 | 95.5 (14) | 95.2 | 94.1 |
|  | 14% held | 14.0 | 13.6 | 28.1 | 27.8 | 40.8 | 58.7 (132) | 53.4 | 36.4 |
| inkling-2-mini (11-24..12-09; 168,523 + 19,124; 49 %) | 8 GiB | 46.8 | 47.9 | 82.3 | 79.1 | 86.4 | 90.5 (36) | 91.5 | 84.9 |
|  | 12 GiB | 82.0 | 82.1 | 97.5 | 96.8 | 98.7 | 98.5 (6) | 99.3 | 99.4 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.2 | 47.2 | 43.4 | 51.6 | 63.4 (141) | 60.2 | 36.4 |
| lfm2.5-24b-a2b (11-15..11-15; 2,154 + 654; 67 %) | 8 GiB | 50.5 | 50.3 | 63.8 | 63.1 | 88.2 | 85.1 (21) | 85.3 | 87.9 |
|  | 12 GiB | 83.8 | 85.1 | 92.0 | 92.5 | 99.8 | 99.0 (1) | 98.8 | 99.6 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 12.8 | 18.7 | 18.2 | 45.2 | 43.7 (78) | 43.9 | 36.4 |
| gemma-4-26b-a4b (11-03..12-03; 201,032 + 55,565; 43 %) | 8 GiB | 41.6 | 42.3 | 78.8 | 78.6 | 85.2 | 93.3 (16) | 93.0 | 80.1 |
|  | 12 GiB | 76.4 | 76.6 | 97.2 | 96.9 | 99.3 | 99.9 (0) | 99.8 | 98.7 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.7 | 44.5 | 44.2 | 49.8 | 61.4 (93) | 62.9 | 36.4 |
| gemma-4-26b-a4b-bugtraceai (10-19..11-12; 77,656 + 29,892; 35 %) | 8 GiB | 41.6 | 43.1 | 86.1 | 85.3 | 91.6 | 94.0 (14) | 94.5 | 80.1 |
|  | 12 GiB | 76.4 | 76.0 | 99.4 | 98.7 | 99.9 | 99.9 (0) | 99.9 | 98.7 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.5 | 50.7 | 49.7 | 58.5 | 68.4 (76) | 69.1 | 36.4 |
| kat-coder-v2.5-35b-a3b (10-20..11-14; 244,778 + 112,270; 67 %) | 8 GiB | 29.8 | 29.5 | 44.1 | 43.8 | 54.8 | 78.1 (70) | 77.1 | 65.4 |
|  | 12 GiB | 51.8 | 51.4 | 66.6 | 66.5 | 76.6 | 91.6 (27) | 91.7 | 88.8 |
|  | 16 GiB | 73.9 | 73.1 | 85.4 | 85.1 | 91.8 | 97.5 (8) | 98.0 | 98.2 |
|  | 14% held | 14.0 | 14.3 | 24.6 | 24.2 | 33.3 | 59.0 (131) | 56.6 | 36.4 |
| tiel-coder-35b-a3b (11-04..11-16; 135,762 + 56,172; 55 %) | 8 GiB | 21.1 | 21.0 | 45.9 | 45.6 | 50.6 | 62.6 (120) | 63.2 | 50.9 |
|  | 12 GiB | 39.1 | 39.7 | 66.2 | 66.1 | 71.6 | 79.2 (66) | 81.1 | 77.4 |
|  | 16 GiB | 57.0 | 57.0 | 81.4 | 81.2 | 85.6 | 88.8 (36) | 91.5 | 92.1 |
|  | 14% held | 14.0 | 13.8 | 35.1 | 34.6 | 39.3 | 52.5 (152) | 52.5 | 36.4 |
| tiel-ornith-1.5-35b-a3b (10-19..11-11; 189,697 + 81,017; 48 %) | 8 GiB | 29.8 | 30.8 | 62.8 | 62.9 | 70.7 | 76.4 (76) | 74.9 | 65.4 |
|  | 12 GiB | 51.8 | 52.2 | 82.7 | 82.4 | 88.8 | 90.8 (29) | 90.4 | 88.8 |
|  | 16 GiB | 73.9 | 74.0 | 94.3 | 93.9 | 97.2 | 97.1 (9) | 97.7 | 98.2 |
|  | 14% held | 14.0 | 14.0 | 40.0 | 39.7 | 47.5 | 55.0 (144) | 53.5 | 36.4 |
| mixtral-8x7b-instruct (10-19..10-27; 44,658 + 19,641; 75 %) | 8 GiB | 17.2 | 17.9 | 22.4 | 22.1 | 22.7 | 0.9 (63) | 24.7 | 43.3 |
|  | 12 GiB | 34.2 | 34.1 | 41.0 | 40.5 | 41.5 | 23.4 (49) | 44.0 | 71.5 |
|  | 16 GiB | 51.1 | 50.3 | 57.9 | 57.5 | 58.6 | 55.6 (28) | 61.1 | 88.3 |
|  | 14% held | 14.0 | 14.3 | 18.3 | 18.0 | 18.5 | 0.4 (64) | 20.2 | 36.4 |
| qwen3-coder-next (11-09..11-12; 115,330 + 45,793; 42 %) | 8 GiB | 15.9 | 14.5 | 48.6 | 48.4 | 50.4 | 71.2 (138) | 62.1 | 40.4 |
|  | 12 GiB | 28.2 | 26.1 | 66.2 | 66.1 | 68.0 | 84.5 (75) | 76.6 | 62.9 |
|  | 16 GiB | 40.5 | 38.6 | 78.8 | 78.6 | 80.6 | 91.4 (41) | 86.2 | 78.9 |
|  | 14% held | 14.0 | 12.8 | 45.3 | 45.1 | 47.1 | 68.3 (152) | 59.2 | 36.4 |
| qwen3.6-14b-a3b-fablevibes (11-21..11-21; 10,778 + 3,516; 70 %) | 8 GiB | 60.0 | 59.8 | 70.7 | 70.7 | 85.6 | 91.6 (27) | 89.6 | 93.6 |
|  | 12 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.1 | 21.0 | 20.8 | 35.0 | 36.5 (203) | 43.7 | 36.4 |
| groot-19b-a3b (11-21..12-07; 142,540 + 53,696; 62 %) | 8 GiB | 60.1 | 60.5 | 78.7 | 78.4 | 82.9 | 91.0 (29) | 91.3 | 93.6 |
|  | 12 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.0 | 33.0 | 32.6 | 35.9 | 48.0 (166) | 48.6 | 36.4 |
| instella-moe-16b-a3b-think (11-21..11-24; 71,478 + 30,863; 65 %) | 8 GiB | 52.2 | 51.6 | 68.9 | 68.5 | 71.3 | 81.1 (29) | 83.8 | 89.1 |
|  | 12 GiB | 91.7 | 91.6 | 98.0 | 97.4 | 98.3 | 98.6 (2) | 99.5 | 99.9 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.8 | 25.6 | 24.7 | 29.1 | 9.2 (142) | 42.5 | 36.4 |
| ling-3.0-tiny (11-21..11-21; 27,004 + 2,317; 65 %) | 8 GiB | 80.7 | 79.0 | 93.7 | 92.9 | 96.8 | 99.2 (1) | 98.9 | 99.3 |
|  | 12 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.4 | 20.6 | 20.4 | 32.9 | 56.1 (81) | 53.4 | 36.4 |
| qwen3-vl-30b-a3b-thinking (11-19..12-05; 156,907 + 52,348; 35 %) | 8 GiB | 24.1 | 23.7 | 68.6 | 68.4 | 73.6 | 64.0 (138) | 75.2 | 56.3 |
|  | 12 GiB | 45.0 | 45.0 | 87.2 | 86.6 | 91.4 | 85.8 (54) | 92.1 | 83.4 |
|  | 16 GiB | 65.9 | 65.5 | 94.9 | 94.8 | 98.1 | 94.9 (20) | 98.2 | 96.0 |
|  | 14% held | 14.0 | 13.7 | 49.6 | 49.2 | 55.1 | 45.4 (210) | 57.0 | 36.4 |
| granite-4.0-h-tiny (11-06..12-03; 9,324 + 3,875; 56 %) | 8 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.6 | 29.3 | 28.9 | 33.5 | 16.6 (200) | 50.6 | 36.4 |
| mimo-v2.6-flash (11-21..11-21; 10,067 + 4,024; 33 %) | 8 GiB | 1.1 | 1.3 | 10.2 | 9.6 | 11.2 | 0.6 (374) | 13.6 | 3.2 |
|  | 12 GiB | 4.6 | 5.6 | 28.4 | 27.9 | 30.8 | 17.5 (310) | 35.6 | 13.3 |
|  | 16 GiB | 8.2 | 9.1 | 39.9 | 39.4 | 43.4 | 43.5 (212) | 48.4 | 22.7 |
|  | 14% held | 14.0 | 15.0 | 53.9 | 53.8 | 57.8 | 58.6 (156) | 62.3 | 36.4 |
| lfm2.5-8b-a1b (11-11..12-11; 49,623 + 21,290; 58 %) | 8 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.8 | 27.7 | 27.0 | 28.6 | 9.2 (80) | 42.7 | 36.4 |

### Prompt tokens

| model (days; tokens built on + scored on; share of experts that serve 80 % of the later picks) | card | held % | even | by use | by use per layer | fixed ceiling | cache (copies/token) | swaps | 1-(1-f)^3 |
|---|---|---|---|---|---|---|---|---|---|
| qwen4-35b-a3b (12-19..12-21; 302,933 + 340,381; 50 %) | 8 GiB | 42.8 | 41.2 | 73.3 | 72.4 | 83.9 | 89.7 (32) | 89.4 | 81.3 |
|  | 12 GiB | 77.3 | 75.9 | 97.3 | 96.6 | 98.8 | 99.2 (3) | 99.3 | 98.8 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.7 | 30.0 | 29.3 | 47.2 | 61.0 (122) | 58.0 | 36.4 |
| qwen3.6-35b-a3b-q5_k_m (12-19..12-20; 202,801 + 75,606; 59 %) | 8 GiB | 23.6 | 24.1 | 43.7 | 43.7 | 62.3 | 78.3 (69) | 75.3 | 55.3 |
|  | 12 GiB | 42.3 | 43.1 | 65.6 | 65.4 | 82.3 | 91.3 (28) | 90.2 | 80.8 |
|  | 16 GiB | 61.1 | 61.1 | 82.3 | 82.3 | 93.2 | 96.8 (10) | 96.7 | 94.1 |
|  | 14% held | 14.0 | 13.9 | 30.4 | 30.2 | 45.9 | 65.2 (111) | 60.9 | 36.4 |
| qwen3.6-35b-a3b (10-14..12-07; 1,483,080 + 230,600; 51 %) | 8 GiB | 23.6 | 23.3 | 52.4 | 52.1 | 56.9 | 74.2 (83) | 70.3 | 55.3 |
|  | 12 GiB | 42.3 | 42.1 | 72.5 | 72.6 | 77.0 | 88.4 (37) | 86.7 | 80.8 |
|  | 16 GiB | 61.1 | 60.9 | 87.3 | 86.9 | 90.1 | 95.4 (15) | 95.2 | 94.1 |
|  | 14% held | 14.0 | 13.6 | 37.8 | 37.4 | 42.0 | 61.3 (124) | 56.5 | 36.4 |
| inkling-2-mini (11-24..12-09; 1,136,082 + 370,364; 50 %) | 8 GiB | 46.8 | 46.9 | 81.6 | 78.1 | 83.6 | 88.9 (43) | 89.2 | 84.9 |
|  | 12 GiB | 82.0 | 81.9 | 97.3 | 96.5 | 98.0 | 97.9 (8) | 99.0 | 99.4 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.1 | 46.5 | 41.9 | 48.8 | 60.8 (151) | 57.4 | 36.4 |
| lfm2.5-24b-a2b (11-13..11-17; 94,787 + 24,917; 76 %) | 8 GiB | 50.5 | 50.8 | 54.9 | 55.1 | 71.4 | 82.6 (26) | 82.4 | 87.9 |
|  | 12 GiB | 83.8 | 83.9 | 86.9 | 86.8 | 95.4 | 98.1 (3) | 98.1 | 99.6 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.1 | 15.9 | 15.6 | 28.1 | 38.2 (91) | 40.3 | 36.4 |
| gemma-4-26b-a4b (10-14..12-03; 1,323,925 + 620,916; 42 %) | 8 GiB | 41.6 | 43.3 | 79.4 | 78.8 | 90.6 | 94.6 (13) | 94.9 | 80.1 |
|  | 12 GiB | 76.4 | 76.8 | 97.5 | 97.3 | 99.5 | 99.8 (0) | 99.8 | 98.7 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.9 | 45.4 | 45.5 | 59.6 | 63.6 (85) | 68.8 | 36.4 |
| gemma-4-26b-a4b-bugtraceai (10-19..11-12; 337,860 + 220,210; 28 %) | 8 GiB | 41.6 | 43.2 | 90.1 | 89.4 | 90.7 | 93.6 (15) | 93.8 | 80.1 |
|  | 12 GiB | 76.4 | 76.2 | 99.4 | 99.0 | 99.5 | 99.7 (1) | 99.7 | 98.7 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.9 | 59.0 | 58.8 | 60.4 | 64.1 (85) | 67.7 | 36.4 |
| kat-coder-v2.5-35b-a3b (10-20..11-14; 1,785,754 + 365,128; 57 %) | 8 GiB | 29.8 | 28.7 | 55.0 | 54.8 | 62.0 | 73.5 (85) | 73.5 | 65.4 |
|  | 12 GiB | 51.8 | 50.9 | 76.1 | 76.0 | 81.3 | 88.8 (36) | 89.3 | 88.8 |
|  | 16 GiB | 73.9 | 73.3 | 91.2 | 90.7 | 93.6 | 96.4 (11) | 97.1 | 98.2 |
|  | 14% held | 14.0 | 13.7 | 34.5 | 34.1 | 40.6 | 53.7 (148) | 52.7 | 36.4 |
| tiel-coder-35b-a3b (11-04..11-16; 378,637 + 144,650; 55 %) | 8 GiB | 21.1 | 21.0 | 46.3 | 45.9 | 47.3 | 59.6 (126) | 61.0 | 50.9 |
|  | 12 GiB | 39.1 | 38.3 | 66.4 | 66.0 | 67.8 | 76.6 (73) | 79.2 | 77.4 |
|  | 16 GiB | 57.0 | 56.7 | 81.5 | 80.8 | 82.7 | 86.9 (41) | 90.4 | 92.1 |
|  | 14% held | 14.0 | 13.7 | 36.0 | 35.7 | 36.8 | 49.0 (159) | 50.4 | 36.4 |
| tiel-ornith-1.5-35b-a3b (10-19..11-11; 771,025 + 324,029; 65 %) | 8 GiB | 29.8 | 29.6 | 46.7 | 46.3 | 49.8 | 68.9 (99) | 68.4 | 65.4 |
|  | 12 GiB | 51.8 | 51.6 | 69.0 | 68.6 | 71.9 | 85.8 (45) | 86.1 | 88.8 |
|  | 16 GiB | 73.9 | 74.2 | 86.5 | 86.1 | 88.5 | 95.1 (16) | 95.9 | 98.2 |
|  | 14% held | 14.0 | 14.1 | 26.9 | 26.6 | 29.2 | 47.4 (168) | 47.2 | 36.4 |
| mixtral-8x7b-instruct (10-19..10-27; 1,819,249 + 327,242; 75 %) | 8 GiB | 17.2 | 18.3 | 20.6 | 21.1 | 20.7 | 1.1 (61) | 25.3 | 43.3 |
|  | 12 GiB | 34.2 | 34.8 | 39.7 | 40.0 | 39.9 | 26.4 (46) | 45.4 | 71.5 |
|  | 16 GiB | 51.1 | 50.7 | 57.6 | 57.0 | 57.8 | 57.6 (26) | 63.2 | 88.3 |
|  | 14% held | 14.0 | 14.5 | 16.4 | 17.0 | 16.5 | 0.5 (62) | 20.8 | 36.4 |
| qwen3-coder-next (11-09..11-12; 937,248 + 381,060; 45 %) | 8 GiB | 15.9 | 15.0 | 45.4 | 44.9 | 46.8 | 70.8 (137) | 64.3 | 40.4 |
|  | 12 GiB | 28.2 | 26.5 | 62.9 | 62.1 | 64.1 | 84.2 (74) | 78.6 | 62.9 |
|  | 16 GiB | 40.5 | 38.6 | 76.0 | 75.1 | 77.0 | 91.2 (41) | 87.8 | 78.9 |
|  | 14% held | 14.0 | 13.2 | 42.3 | 41.7 | 43.6 | 67.8 (151) | 61.3 | 36.4 |
| qwen3.6-14b-a3b-fablevibes (11-21..11-21; 8,490 + 3,591; 65 %) | 8 GiB | 60.0 | 59.3 | 75.2 | 73.9 | 84.2 | 93.4 (21) | 91.7 | 93.6 |
|  | 12 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.4 | 23.8 | 23.4 | 34.3 | 45.7 (169) | 47.0 | 36.4 |
| groot-19b-a3b (11-21..12-07; 227,498 + 102,563; 59 %) | 8 GiB | 60.1 | 59.6 | 80.7 | 79.6 | 82.7 | 91.8 (26) | 91.8 | 93.6 |
|  | 12 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.4 | 32.2 | 31.5 | 34.0 | 50.7 (154) | 49.6 | 36.4 |
| instella-moe-16b-a3b-think (11-21..11-24; 79,223 + 33,810; 52 %) | 8 GiB | 52.2 | 51.9 | 80.1 | 77.6 | 81.7 | 83.7 (24) | 87.2 | 89.1 |
|  | 12 GiB | 91.7 | 91.4 | 99.6 | 98.6 | 99.8 | 99.3 (1) | 99.9 | 99.9 |
|  | 16 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 14.1 | 40.1 | 39.2 | 41.0 | 26.8 (110) | 47.6 | 36.4 |
| ling-3.0-tiny (11-21..11-21; 15,556 + 7,010; 30 %) | 8 GiB | 80.7 | 81.0 | 99.5 | 99.0 | 99.5 | 99.8 (0) | 99.8 | 99.3 |
|  | 12 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 15.2 | 59.8 | 59.0 | 60.0 | 64.8 (62) | 69.5 | 36.4 |
| qwen3-vl-30b-a3b-thinking (11-19..12-05; 38,924 + 28,104; 56 %) | 8 GiB | 24.1 | 23.0 | 49.2 | 48.4 | 58.8 | 60.8 (147) | 61.2 | 56.3 |
|  | 12 GiB | 45.0 | 44.0 | 71.0 | 70.0 | 80.1 | 81.0 (71) | 80.4 | 83.4 |
|  | 16 GiB | 65.9 | 64.7 | 87.0 | 85.8 | 92.8 | 89.9 (38) | 93.3 | 96.0 |
|  | 14% held | 14.0 | 13.0 | 35.4 | 34.8 | 43.4 | 42.3 (217) | 47.4 | 36.4 |
| granite-4.0-h-tiny (11-06..12-03; 4,731 + 3,724; 46 %) | 8 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 13.4 | 40.9 | 40.3 | 44.1 | 22.4 (182) | 51.0 | 36.4 |
| mimo-v2.6-flash (11-21..11-21; 3,131 + 1,313; 27 %) | 8 GiB | 1.1 | 1.4 | 13.4 | 13.3 | 14.1 | 1.1 (364) | 15.5 | 3.2 |
|  | 12 GiB | 4.6 | 5.2 | 37.0 | 36.6 | 38.9 | 25.8 (273) | 39.5 | 13.3 |
|  | 16 GiB | 8.2 | 8.9 | 49.6 | 49.0 | 52.5 | 43.8 (207) | 52.5 | 22.7 |
|  | 14% held | 14.0 | 14.9 | 62.7 | 62.2 | 66.2 | 60.0 (147) | 65.5 | 36.4 |
| lfm2.5-8b-a1b (11-06..12-11; 4,320 + 1,147; 46 %) | 8 GiB and up | all | | | | | | | |
|  | 14% held | 14.0 | 16.8 | 42.1 | 41.5 | 42.3 | 24.1 (64) | 42.9 | 36.4 |

### Layout per prompt kind (30 kinds, recorded 11-04/11-05, each kind cut in two by itself; same tokens for both columns)

| model | card | pooled layout | layout of the kind | kinds that gain | largest gain |
|---|---|---|---|---|---|
| gemma-4-26b-a4b | 8 GiB | 80.0 | 88.6 | 29 of 30 | code_rust 40.7 -> 93.8 |
| gemma-4-26b-a4b | 12 GiB | 97.4 | 98.9 | 26 of 30 | multilingual 78.5 -> 91.6 |
| gemma-4-26b-a4b | 14% held | 44.1 | 55.7 | 30 of 30 | code_rust 14.9 -> 69.2 |
| kat-coder-v2.5-35b-a3b | 8 GiB | 62.7 | 73.7 | 29 of 30 | code_rust 31.3 -> 70.2 |
| kat-coder-v2.5-35b-a3b | 12 GiB | 83.9 | 89.4 | 27 of 30 | code_rust 56.2 -> 85.8 |
| kat-coder-v2.5-35b-a3b | 16 GiB | 95.3 | 96.8 | 24 of 30 | code_rust 85.7 -> 95.4 |
| kat-coder-v2.5-35b-a3b | 14% held | 38.6 | 51.8 | 30 of 30 | code_rust 15.8 -> 51.5 |
| tiel-coder-35b-a3b | 8 GiB | 53.2 | 63.7 | 29 of 30 | code_python 27.8 -> 56.3 |
| tiel-coder-35b-a3b | 12 GiB | 75.7 | 82.7 | 28 of 30 | code_python 48.6 -> 75.1 |
| tiel-coder-35b-a3b | 16 GiB | 88.9 | 92.3 | 26 of 30 | code_python 69.9 -> 87.1 |
| tiel-coder-35b-a3b | 14% held | 40.6 | 51.7 | 29 of 30 | code_python 20.4 -> 45.9 |

## What the recordings say

* The most used experts beat an even split for every model with enough data. The gain is large at 8-12 GB and shrinks as the card holds more.
* Use drifts from day to day: a fixed layout stays below its ceiling, and following the use (cache or swaps) wins it back. Mixtral is nearly flat, and a cache smaller than a few
  layers' picks thrashes there (and at 14 % for Instella, Granite and LFM2.5 8B): the fixed list or swaps are better in those cases.
* "Only Gemma is skewed enough" does not hold on this data: Qwen3-VL and Qwen3-Coder-Next are as skewed as Gemma or more; Qwen4 is very skewed within a day and much less so the next day.
* 1-(1-f)^3 against the fixed layout by use on an 8 GiB card (generated tokens): within 6 points for Qwen4, Qwen3.6 Q5_K_M, Inkling, Gemma, Tiel and Ling; 13 to 24 points too high for Qwen3.6 (November recordings), KAT, Mixtral,
  Groot, Instella, FableVibes and LFM2.5 24B; 6 to 12 points too low for the most skewed (Gemma BugTraceAI, Qwen3-Coder-Next, MiMo, Qwen3-VL). Not a rule to plan with: use the recordings.
* A lookup served is not the whole cost. On Qwen4 in Burn, layers that need the host set the speed (docs/QWEN4.md round 7), so the plan counts host passes first.

## Not covered

* Thin: LFM2.5 24B (2,808 generated tokens), MiMo V2.6 Flash, FableVibes, Ling (one day each), Granite and LFM2.5 8B (fit whole anyway). OLMoE and Qwen1.5-MoE have only repeated probe prompts: no score, no profile.
* No recordings: Qwen3-Coder-30B, POCKET-Darwin-180B. `gemma-4-26b-a4b-bugtraceai` is scored with the plain Gemma file's sizes, `tiel-ornith-1.5` with the Ornith 1.5 file's.
* Left out for size: the recordings of 2026-11-12 (30 GB) and 2026-12-04 (45 GB; the Inkling set used here holds 49 % of the generated-token picks the routing store counts for it), and some October days of KAT, Tiel-Ornith and Mixtral.
* The replay ring is SLRU and starts filled; the Qwen4 engine's ring is plain LRU and starts empty.
* Host-pass and copy times exist for the MI25 (both) and the P100 (copy only). Other cards are ranked with the MI25 numbers, and the plan says so.

## Speed test, not run yet

`packing/speed-test-qwen4.sh` runs Qwen4 UD-IQ2_M with 8000 MB of experts on one card, before (engine's rule) and after (planned split), twice each.
Until it has run, the only speeds behind the planned split are the MI25 rows of docs/QWEN4.md round 7.

## 2026-12-22: the experts off the card by use (RAM, a fast disk, the file), how uneven the use is, and a fault in the fold

Operator: "build histograms for all MoEs that suggest what experts to pin to the cards ... what ones to keep in memory and what ones on SSD or Optane".
The card's part was there (above). The plan gave the rest as one size; now it says which experts:

* `lb-pack plan` ranks the experts that are not on the card with the planner's own order (`Placement::plan_with_passes`) and fills RAM
  (`--ram-mib`), then a fast disk (`--optane-mib`: Optane, or an SSD beside a file on spinning disks), and leaves the least used in the file.
  Each line gives the number of experts, their share of the recorded picks and picks a token. The profile keeps the lists of the two lower
  tiers (`host[].list`, per physical layer); RAM holds the rest.
* One line says how uneven the use is (experts that take 50, 80, 95 and 99 % of the picks, and how many were never picked), one what the
  least used half of the experts off the card gets: what a smaller RAM would send to disk first.
* A file of counts (`.use.txt`) names no tokens; picks a token then come from the counts (a token picks `top_k` experts each time a layer runs).

| model, card (recordings) | experts that take 50 / 80 / 95 / 99 % of the picks | never picked |
|---|---|---|
| Qwen4 UD-Q4_K_XL, lemonade-burn on c1 (12-22, 56,660 generated tokens) | 16 / 39 / 65 / 83 % of 10,240 | 87 |
| Qwen4 UD-IQ2_M, llama.cpp on c3 (12-19..12-21, 63,030) | 10 / 27 / 52 / 72 % of 10,240 | 268 |
| Inkling 2 mini UD-Q3_K_XL (11-24..12-09, 187,647) | 16 / 44 / 74 / 90 % of 3,072 | 0 |

With room made short on purpose (the fleet's machines hold these files in RAM):

| model, card, RAM and fast disk given | RAM | fast disk | file |
|---|---|---|---|
| Qwen4 UD-Q4_K_XL, P100 (15 whole layers + ring), 8 GB + 4 GB | 3,681 experts, 185.0 picks a token | 1,901 experts, 14.1 a token | 818 experts, 0.9 a token (65 never picked) |
| Qwen4 UD-IQ2_M, GTX 1070 (ring only), 6 GB + 3 GB | 4,956 experts, 300.5 a token | 2,582 experts, 16.9 a token | 2,702 experts, 2.6 a token (268 never picked) |

These are counts of recorded picks, not speeds: what a pick from Optane or from the file costs was not measured here.

**Fault found in `lb-pack fold`:** a record's tokens were taken as its highest position + 1. lemonade-burn numbers positions from the start
of the kept context, so its records came out with thousands of empty tokens (c1, 12-22: 2,186,754 tokens folded where 355,356 were computed),
and every rate a token was too low by that factor. The plan for c1 changed from 25 whole layers + 164 ring slots (1.0 copies a token) to
15 whole layers + 2,446 slots (13.3 copies a token). llama.cpp records number from 0: the tables above this section are not touched by it.

Not done: the plan does not know the measured-miss mode of docs/QWEN4.md round 12 (pins from the profile, misses on the CPU): its whole-layers
and ring split is the mode before it. Recordings are folded per model id, so two seats with different quants of one model share counts;
on 12-22 the experts c3's llama.cpp seat used most served 62 % of the picks of c1's Burn seat (`nautiburn-histodb` tallies). Nano Chonk
(three seats, llama.cpp) has no recordings: its adapter sets no scrape folder.

## 2026-12-24: layouts by duty, drafts copied from the context, RAM as the cache over a disk

Operator: "a better histogram, and layer layouts for the models we run in the way we run them with dynamic updating ... a general base
layout that switches by suspected duty". Everything here is a REPLAY of recorded routing: Qwen 4 (UD-IQ2_M, llama.cpp) on c3, 12-22 to 12-24,
one seat, three days. Counts of lookups and tokens a pass, not speeds.

**Layouts by duty** (`lb-pack duties --rules packing/duties.tsv`; the duty is worked out from the text afterwards, never written into a
record). 338 answers, 31,792 tokens; exact repeats of an answer are learned from but not scored. Share of an answer's expert lookups the
card would have served, and experts copied in an answer:

| room on the card | base | duty known | duty guessed from the prompt's picks | most recent use | our engine's few swaps | the same + duty layout when writing starts | best possible fixed set |
|---|---|---|---|---|---|---|---|
| 12.5 % of the experts | 43.0 (7) | 55.9 (66) | 51.4 (129) | 69.6 (143,265) | 60.1 (4,406) | 62.1 (4,646) | 71.8 |
| 25 % | 64.9 (10) | 75.5 (102) | 70.7 (202) | 84.6 (77,539) | 78.4 (4,615) | 80.5 (4,934) | 89.3 |
| 50 % | 89.0 (14) | 93.4 (134) | 89.4 (258) | 95.6 (21,237) | 94.4 (3,989) | 95.4 (4,320) | 98.9 |

* A layout per duty gives most of what swapping while writing gives, for about a fortieth of the copies.
* The prompt's own picks name the duty in 74 % of the answers (talk 96, chess 85, board work 84, cases 58, short exams 19).
* On top of swapping, the duty layout only helps at one moment: when reading ends and writing starts (at most 512 exchanges; 2,048 give no
  more). Chess gains most: 80.4 to 87.4 % at 25 % room.
* That exchange is about 320 copies an answer for about 620 lookups at 25 % room. Where a miss runs on a fast processor (0.2 ms on t440
  against 1.1 ms for a copy) it does not pay. It pays where a miss comes from a disk or a slow processor.

**Drafts copied from the context** (`lb-pack copied`, the engine's own code: `lb_qwen4::draft`): find where the last tokens stood before,
check what followed there in one longer pass. No room on the card for a second model; the number of drafts follows the measured price of a
pass. Tokens a unit of time against plain passes, at an ASSUMED price of one more token in a pass:

| at most 3 drafts | 15 % of a pass | 35 % | 60 % |
|---|---|---|---|
| all | 1.34 | 1.18 | 1.06 |
| board work | 1.53 | 1.28 | 1.10 |
| cases | 1.34 | 1.17 | 1.04 |
| talk | 1.18 | 1.08 | 1.01 |
| chess | 1.07 | 1.02 | 0.99 |

One draft gives 1.23 / 1.13 / 1.05, seven give 1.36 / 1.17 / 1.05: three is the place to stop, since every further one keeps a copy of the
recurrent state on the card. After a match of 3 tokens a copied token was right 58 to 63 % of the time, after 8 82 %, after 32 93 %.

**RAM as the cache over a disk** (`lb-pack ahead`, 12-23, 16,586 tokens; guesses from tables, not from the hidden state). With half of the
experts in RAM a token misses 12.3 of its picks (a quarter: 46.2, three quarters: 1.74). Named before the token starts: 17.4 % of them for
8.2 reads a token; four layers ahead 18.6 % for 9.0; one layer ahead 23.0 % for 11.4. So a few layers of warning are worth no more than a
whole token of warning, and three of four reads are for nothing. An older run on LFM2.5 24B that asked the later layers' own routers named 64 % four layers
ahead: that is the way to go on. t440's SATA SSDs give 247 MiB/s for one read of an expert at a time (4.7 ms each), and two of them add up fully (302 + 285): files
spread over both disks are worth more than better guesses.

## 2026-12-27: which recipe for which work (`lb-pack pick`)

`lb-pack pick --model FILE` looks at the cards (all-smi), the RAM and the file, and gives the best measured recipe for each kind of work:
chat, code, edit, agent, long-read, many. `--work long-read` ranks all of them; `--read`, `--write`, `--callers` change the job;
`--snapshot FILE --ram-mib N` answers for another machine; `--empty` counts the cards as free; `--json` is for programs.

* **Ranked by seconds for the job**, from measured reading and writing speeds (`packing/measured-recipes.json`, and the single-card runs of
  card-speeds.json). Between two measured prompt lengths the time is interpolated; beyond them the nearest speed is used and the line says so.
  With several callers an engine takes one job after the other.
* **Other engines count the same.** When Nauti-Strata or llama.cpp is faster, that is the answer.
* **A speed belongs to one file type on one set of card kinds.** A fine-tune or another file size never borrows it. A run with wrong answers ranks
  behind every run without.
* **Untried ways** are listed apart, from sizes only, with no speed. Measure one, add its row, and it is ranked.
* The kernel settings per card are lb-card-profile's (docs/CARD_PROFILES.md); the engine takes them by itself and `pick` shows them.

Not covered: it starts nothing, it does not know power or heat, and a row measured with two engines at work is used as it is for one caller.
