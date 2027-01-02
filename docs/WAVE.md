# Sixteen rows at a time: weights on the processor

On a processor with AVX-512, sixteen rows of a weight matrix are computed side by side, one row a SIMD lane, the way a graphics card does it. The
loop is plain Rust (`std::arch`), in two files of `crates/lb-gguf/src`: `wave16.rs` (the loop) and `wave.rs` (the interface, its checks and tests).

It reads seven GGUF weight types straight from the bytes of the file: Q4_K, Q5_K, Q6_K, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS. Activations stay `f32`,
nothing is rounded; only the order of the sums differs from a plain loop, so the last bits of a result do too.

On by default where the processor has AVX-512 F, BW, DQ and VL. `LB_WAVE=0` switches it off. Any other processor, type or shape (rows not a
multiple of 16, columns not a multiple of 256) keeps the row kernels (`kernels_k.rs`).

It serves

- experts of a mixture-of-experts model that are not on the card (`lb_expert_host::spin`), also several tokens through one expert at once;
- the expert host's store by rows (`rowbank.rs`). Two machines that must give the same bits both need the same setting of `LB_WAVE`, and both AVX-512;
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
2. Each column then costs a shift, a lookup and a fused multiply-add. The lookup is `vpermps`, which reads only the low four bits of its index,
   so the codes need no mask. IQ3_XXS and IQ3_S have 8 magnitudes and a sign: they fit four bits exactly.
3. The next sixteen rows are fetched while these are worked on. Sixteen rows in step are sixteen streams the processor does not foresee; without
   this step one thread gained only a quarter.

Tiles can also be made once and kept (`Wave::pack`, 1.06 to 1.85 times the bytes). That is faster with few threads. With twelve it gave nothing,
because memory was the limit. The engine does not use it.

The idea of one lane a row comes from Google's VROOOM (Vulkan on processors, https://github.com/google/vrooom). No code was taken from it, and it
was not timed against this.

## Measured (2027-01-02, Xeon Gold 6226, 3 memory modules a socket, other work on the machine)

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

Where it gives little: Q5_K and Q6_K with one token (1.2 to 1.5 times), and any type once memory is the limit.

## Check it on your machine

    cargo test --release -p lb-gguf --lib wave
    cargo run --release -p lb-gguf --example wave_bench
    cargo run --release -p lb-expert-host --example wave_expert -- MODEL.gguf 10 1,4,12

`wave_bench` compares every type with the plain definition before it times anything (2e-8 of the sum of magnitudes here). `wave_expert` compares
all experts of a layer with the row kernels (2e-6 of the output's size here).

## The same loop from a shared library

`LB_WAVE=/path/libwave.so` takes the loop from a library with the same four functions (`wv_tables`, `wv_rows`, `wv_units`, `wv_pack`), for trying
another compiler or language.
