# Sixteen rows at a time: weights on the processor

Sixteen rows of a weight matrix are computed side by side, one row a SIMD lane, the way a graphics card does it. The loop is plain Rust
(`std::arch`), in three files of `crates/lb-gguf/src`: `lanes.rs` (one loop for AVX-512, for AVX2 with FMA and for AVX alone), `wave16.rs` (AVX-512,
faster for seven types) and `wave.rs` (the interface, its checks and tests).

It reads the weights straight from the bytes of the GGUF file: Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS,
Q4_0, Q8_0, IQ4_NL, MXFP4, NVFP4. Activations stay `f32`, nothing is rounded; only the order of the sums differs from a plain loop, so the last
bits of a result do too.

On by default. The best level the processor has is taken: AVX-512 (F, BW, DQ, VL), AVX2 + FMA (Haswell, Zen), AVX + F16C (Ivy Bridge). `LB_WAVE=avx2`
or `avx` takes a lower one, `LB_WAVE=0` switches it off. Any other processor, type or shape (rows not a multiple of 16; columns not a multiple of
256, or of 32 for Q4_0, Q8_0, IQ4_NL and MXFP4, of 64 for NVFP4) keeps the row kernels (`kernels_k.rs`).

Q8_0 and MXFP4 have row kernels (`kern.rs`) that this loop does not beat on AVX2 and AVX-512. There the same calls use those.

It serves

- experts of a mixture-of-experts model that are not on the card (`lb_expert_host::spin`), also several tokens through one expert at once;
- the expert host's store by rows (`rowbank.rs`) and, for types other than Q8_0 and MXFP4, by hidden units (`bank.rs`). Two machines that must
  give the same bits both need the same `LB_WAVE` level;
- models on the processor alone (`lb_gguf::matvec_f32`, `lb_qwen35::matvec`, the experts of `lb_qwen4::Model`).

## Use it in another program

```toml
lb-gguf = { git = "https://github.com/festeraeb/lemonade-burn" }
```

```rust
use lb_gguf::{wave::{Acts, Wave}, GgmlType};

// bytes: the rows of one tensor as they are in the GGUF file; y: one result a row
if let Some(w) = Wave::here().filter(|w| w.takes(GgmlType::Q4K, rows, cols)) {
    w.rows(GgmlType::Q4K, false, bytes, cols, &Acts::new(&x, 1), &mut y);
}
```

Cut the rows into pieces of 16, 32, ... for your own threads. With several tokens (`Acts::new(&x, n)`, 8 at most) the weights are unpacked once for
all of them; the results come as 16 rows of the first token, 16 rows of the second, and so on, then the next 16 rows.

## How it works

1. Sixteen rows of 256 columns are turned into a tile that fits the first cache: one 32-bit lane holds the next 8 codes of one row.
2. Each column then costs three instructions. `wave16.rs`: a shift, a lookup, a fused multiply-add. The lookup is `vpermps`, which reads only the
   low four bits of its index, so the codes need no mask. `lanes.rs`: a mask, a conversion, a multiply-add. The code stays where it is in the lane, and the
   activation was divided by that place's power of two beforehand, once for all rows. That needs no shift, and AVX alone has none for 256
   bits. Both are exact.
3. The next sixteen rows are fetched while these are worked on. Sixteen rows in step are sixteen streams the processor does not foresee; without
   this step one thread gained only a quarter.

The grid types (IQ2, IQ3) are looked up one by one in `lanes.rs`, with volatile writes. Without them the compiler turns the lookups into gathers, and those are
slow on many processors since the 2023 microcode: on a Gold 6148 that made IQ2_XXS 1.8 times slower.

Tiles can also be made once and kept (`Wave::pack`, 1.03 to 2.24 times the bytes). That is faster with few threads. With twelve it gave nothing,
because memory was the limit. The engine does not use it.

The idea of one lane a row comes from Google's VROOOM (Vulkan on processors, https://github.com/google/vrooom). No code was taken from it, and it
was not timed against this.

## Measured (2027-01-02)

One thread, 512 rows of 2,048 columns, ns a row, row kernel / from the file's bytes / tiles (`wave_bench`, best of 15):

| | AVX-512, Gold 6148 | AVX2, E3-1265L v3 | AVX, E5-2450 v2 |
|---|---|---|---|
| Q2_K | 6,562 / 189 / 157 * | 5,764 / 314 / 258 * | 5,131 / 378 / 335 * |
| Q3_K | 6,582 / 199 / 148 * | 6,508 / 528 / 392 * | 5,727 / 417 / 311 * |
| Q4_K | 267 / 161 / 118 | 731 / 257 / 208 | 540 / 362 / 290 |
| Q5_K | 325 / 242 / 179 | 749 / 326 / 253 | 602 / 580 / 484 |
| Q6_K | 411 / 275 / 186 | 851 / 360 / 252 | 677 / 518 / 359 |
| IQ2_XXS | 13,103 / 437 / 172 * | 13,194 / 486 / 258 * | 12,229 / 596 / 379 * |
| IQ2_XS | 13,025 / 418 / 172 * | 12,706 / 494 / 259 * | 11,753 / 634 / 394 * |
| IQ2_S | 532 / 387 / 121 | 927 / 556 / 258 | 866 / 678 / 395 |
| IQ3_XXS | 563 / 250 / 117 | 961 / 587 / 251 | 900 / 694 / 370 |
| IQ3_S | 682 / 354 / 117 | 1,072 / 732 / 211 | 961 / 767 / 299 |
| IQ4_XS | 4,393 / 163 / 122 * | 4,421 / 304 / 257 * | 3,827 / 482 / 414 * |
| IQ4_NL | 5,844 / 230 / 169 * | 5,446 / 314 / 264 * | 5,185 / 456 / 381 * |
| Q4_0 | 292 / 211 / 146 | 461 / 270 / 215 | 2,386 / 407 / 317 * |
| Q8_0 | 188 / 194 / 205 | 260 / 265 / 246 | 2,526 / 625 / 474 * |
| MXFP4 | 144 / 150 / 164 | 304 / 307 / 244 | 3,207 / 453 / 381 * |
| NVFP4 | 546 / 235 / 173 | 559 / 333 / 268 | 2,117 / 544 / 423 * |

In the types marked with * the row kernel is a plain loop (unpack, then multiply) at that level: a low bar. NVFP4's row kernel was 5 to 7 times slower until the same day,
because of how it worked out its scales; the table has it repaired.

Real experts, one thread, ms an expert, before / from the file's bytes (where there are two pairs, two runs):

| | AVX-512 | AVX2 | AVX |
|---|---|---|---|
| Qwen 4 35B IQ2_M, layer 30 (IQ3_XXS, IQ3_S), on the E3-1265L v3 | | 1.58 / 1.06 | |
| Agent Venus 35B IQ3_XXS, layer 0 (IQ3_XXS, IQ4_XS), on the Gold 6226 | 5.59 / 0.36 | 5.59 / 0.75 | 5.60 / 0.92 |
| Inkling 2 Mini Q3_K_XL, layer 0 (IQ2_XS, NVFP4), on the Gold 6226 | 47.8 / 1.44, 59.7 / 2.10 | 47.8 / 1.90, 47.5 / 1.97 | 47.7 / 2.50, 59.8 / 3.48 |

Qwen 4 35B IQ2_M with no card, 20 threads on one socket of two Gold 6148: 2.2 tokens a second written without the loop (12 tokens, two runs). With it,
24 tokens, three runs each: AVX 3.9 to 4.7, AVX-512 4.3 to 4.7. The level makes no difference that these runs could show; with that many threads the
memory is the limit. An earlier version of this page ranked the levels from one run each; that was not justified. The same tokens each time.

An old single-socket server, E5-2450 v2 (Ivy Bridge, AVX alone, 8 cores, DDR3-1333), Agent Venus 35B IQ3_XXS (IQ3_XXS and IQ4_XS):

| | without | with |
|---|---|---|
| no card, 8 threads, tokens written a second (one run each, 3 and 24 tokens) | 1.2 | 4.2 |
| one expert of 1.52 MB on the processor, 12 and 8 threads | 0.57 ms | 0.16 ms |
| most of the work on a Radeon Pro WX 5100 (8 GB), three answers of 160 tokens | 13.8 to 14.8 | 15.2 to 15.8 |

The same tokens in every row. With a card the gain is small, because there the card is the limit.

### Earlier runs (Xeon Gold 6226, AVX-512, 3 memory modules a socket, other work on the machine)

One thread, 512 rows of 2,048 columns, ns a row, two runs (`wave_bench`):

| | row kernel | from the file's bytes | tiles | 4 tokens at once, each |
|---|---|---|---|---|
| IQ2_S | 385, 351 | 166, 169 | 84, 84 | 95, 97 |
| IQ3_XXS | 439, 483 | 161, 182 | 75, 83 | 81, 89 |
| IQ3_S | 501, 532 | 220, 257 | 77, 95 | 100, 117 |
| IQ4_XS | 4,035, 4,031 (had no fast kernel) | 116, 105 | 89, 78 | 81, 79 |
| Q4_K | 198, 170 | 133, 98 | 85, 76 | 83, 72 |
| Q5_K | 236, 236 | 175, 201 | 135, 150 | 100, 127 |
| Q6_K | 298, 271 | 232, 201 | 160, 139 | 137, 108 |

Whole experts of Qwen 4 35B UD-IQ2_M (layer 10, 1.25 MB each), ms, row kernels / file's bytes / tiles (`wave_expert`):

| threads | 1 expert | 3 experts | 8 experts |
|---|---|---|---|
| 1 | 0.997 / 0.462 / 0.272 | 3.064 / 1.427 / 0.850 | 10.399 / 5.090 / 7.960 |
| 12 | 0.233 / 0.082 / 0.067 | 0.352 / 0.179 / 0.163 | 0.851 / 0.392 / 0.400 |

Qwen 4 35B UD-IQ2_M with no card, 12 cores of one socket, 16 tokens read and 12 written (`qwen4-check gen`), on, off, on:

| | reading, tokens a second | writing, tokens a second |
|---|---|---|
| on, first run (file partly on the disk) | 1.9 | 3.5 |
| off | 1.2 | 1.3 |
| on | 6.6 | 6.8 |

"Off" is the plain reference path there, which was never made fast: a low bar.

The engine on a Tesla P100 16 GB, same file, 6,000 MB of experts on the card, 160 tokens, in turns (`qwen4-gpu-check`): 22.4 and 22.9 tokens a
second with, 18.7 and 18.7 without. This one was measured with the loop compiled from C, before it was written in Rust; `wave_bench` shows the two
at the same speed within the spread of the runs.

Where it gives little: Q5_K and Q6_K with one token (1.2 to 1.5 times), and IQ2_S and IQ3_S without AVX-512 (1.2 to 1.7 times),
and any type once memory is the limit.

## Check it on your machine

    cargo test --release -p lb-gguf --lib wave
    cargo run --release -p lb-gguf --example wave_bench
    cargo run --release -p lb-expert-host --example wave_expert -- MODEL.gguf 10 1,4,12

`wave_bench` compares every type with the plain definition before it times anything (at most 1.1e-7 of the sum of magnitudes here). `wave_expert` compares
all experts of a layer with the row kernels (2e-6 to 2e-5 of the output's size here).

## The same loop from a shared library

`LB_WAVE=/path/libwave.so` takes the loop from a library, for trying another compiler or language. It needs the functions `wv_tables`, `wv_rows`,
`wv_units` and `wv_pack`; their signatures are at the top of `wave.rs`. Two more are optional:

- `wv_level` answers 1 (AVX + F16C), 2 (AVX2 + FMA) or 3 (AVX-512). The library is refused on a processor that lacks it. Without this function 3 is assumed.
- `wv_more` takes the grids of IQ2_XS and IQ2_XXS. A library that has it must know all sixteen types, in widths that are multiples of 256. Without it,
  the library serves the seven types of `wave16.rs`.

Q8_0 and MXFP4 from the file's bytes stay with the row kernels at level 2 and 3, as they do for the Rust loop.

    WAVE_LIB=/path/libwave.so cargo test --release -p lb-gguf --lib wave
    LB_WAVE=/path/libwave.so cargo run --release -p lb-gguf --example wave_bench

`BASE=avx` or `BASE=avx2` before `wave_bench` compares the library with the row kernels of that level.
