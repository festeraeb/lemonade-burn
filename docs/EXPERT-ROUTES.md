# Where an expert is computed that no card holds

A mixture-of-experts model that is larger than its card keeps some experts elsewhere. When the router picks one of those (a miss), there are
several ways to its answer. Which one is fastest depends on the machine, on the model's number format and on how many experts the layer
misses at once. The engine therefore times every way when the model is loaded and lets one rule choose, layer by layer.

| way | what moves | when it wins |
|---|---|---|
| computed here, where it lies in RAM | the layer's input to the processor and the answer back | few misses, slow bus |
| copied to the card | the weights over the bus | fast bus (x16), or a processor without AVX2 / AVX-512 |
| computed by another machine that holds it in RAM | a few kilobytes each way over RDMA or TCP | the expert is not in RAM here, or many misses that two machines can share |
| read from this machine's disk | the weights from the disk | only when nothing else holds them |

Fetching the *weights* from another machine is not a way of its own: 1.3 ms an expert over 25 Gbit RDMA against 0.6 ms for the whole visit when the
other machine computes (below).

## The rule

`crates/lb-expert-host/src/route.rs`, free of any model:

* `best(ways, misses, absent, copies)` tries every split of the misses over *far*, *here* and *copied*. The other machine works at the same time as
  this one, so a layer waits for the slower of the two sides. Here and copied add up: both keep this processor busy.
* An expert that is not in this machine's RAM adds a wait for the disk unless the other machine takes it.
* The other machine must save at least 3 %, otherwise it is not asked.
* `share` is the same rule for a batch of a prompt, where one expert is wanted by many tokens.
* A cost is the time of a visit **on average, slow visits included** (`typical`). A machine that answers in 0.13 ms nine times of ten and in
  8 ms the tenth time costs 0.9 ms, and that is what a token pays.
* While the model answers, each way's cost follows what is seen (`Live`, a running mean over about 64 visits). A machine that gets busy is asked
  less, and tried again later.
* A late or missing answer never changes the text: after the deadline this machine computes that share itself.

## Knobs (Qwen 4 family: `lb-qwen4`, server feature `qwen4-rdma` for `rdma://`)

| variable | meaning |
|---|---|
| `LB_Q4_LANE` | not set: the timing decides; `1`: misses always go by the rule; `0`: always copied to the card |
| `LB_Q4_FAR=rdma://host:port` or `tcp://host:port` | another machine with `lb-expert-host --backend near` and the same model file |
| `LB_Q4_FAR_MS` (50) | a layer waits this long for it at most |
| `LB_Q4_FAR_READ=0` | ask it only while writing, not while reading a prompt |

The other machine must hold the same file: the two compare a fingerprint, and a different file is refused.

`lb-expert-host/src/far.rs` (the connection with its deadline) was in `lb-nanochonk` before; `lb_nanochonk::far` still names it. Nano Chonk
uses the connection but not yet the rule.

## Experts in RAM: cut by blocks or by rows

`bank.rs` gives each thread a block of 256 hidden units. That fits Nano Chonk (thousands of hidden units, Q4). The K-quants of Qwen 4 35B have 512
hidden units, so 14 of 16 threads had nothing to do. `rowbank.rs` cuts such experts by rows instead (32 hidden units, or 128 output rows,
a task). `Store::new` picks the cut from the shape. Both give the same answers as the engine's own code, bit for bit (test
`rows_on_any_number_of_sockets_give_the_engine_s_own_answer`).

## Measured on 30 December 2026

Qwen 4 35B-A3B, UD-IQ2_M (experts of 1.07 and 1.25 MB, 2048 -> 512 -> 2048). t440: Xeon Gold 6226 and a Quadro P1000 (4 GB, so few experts
lie on it). c4: Xeon Gold 6148. c1: Xeon E5-2680 v2 (no AVX2). All machines had other work at the time (load 12 to 58).

**One layer's visit, microseconds, average of 400 visits, 16 threads on each side** (`lb-far-bench`; the two ways take turns visit by visit, each
with its own random experts; three runs):

| experts missed | 1 | 2 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|
| all in RAM here (t440) | 294 to 338 | 351 to 381 | 433 to 625 | 691 to 841 | 889 to 976 | 1283 to 1426 | 1573 to 1706 |
| half here, half on c4 at once, RDMA 25 Gbit | (no share) | 598 to 675 | 584 to 678 | 458 to 599 | 561 to 622 | 730 to 834 | 899 to 1008 |

Two machines save about a third from 6 missed experts on and about 40 % at 16. For 1, 2 and 4 they save nothing.

**The whole model on t440's P1000, with c1 as the other machine over 1 Gbit TCP** (all answers' top tokens equal to the reference):

| | alone | with c1 |
|---|---|---|
| writing, all experts in RAM here | 3.56 tokens/s | 3.57 (the rule asks c1 for 0.1 experts a token) |
| writing, only 3 GB of RAM here | 1.34 | 3.23 (waiting for the disk: 430 -> 1 ms a token) |
| reading a prompt, blocks of 64, only 3 GB of RAM here | 3.94 | 5.79 |
| reading a prompt, all in RAM here | 12.6 | 12.9 |

What this says:

* Another machine is worth most when this one lacks the RAM: 2.4 times as fast at writing, against the disk.
* With enough RAM here and few misses a layer it brings nothing, and the rule then leaves it alone.
* A card on a fast bus does not need it either: on c1's P100 a copy costs 0.11 to 0.18 ms an expert, less than any visit.

**Not measured:** the whole model with c4 over RDMA and the row cut (the test card was in use), Nano Chonk with the rule.
