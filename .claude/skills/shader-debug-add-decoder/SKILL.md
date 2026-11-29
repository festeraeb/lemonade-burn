---
name: shader-debug-add-decoder
description: Step-by-step recipe for a smaller model to add a quant type's reference decoder to shader-debug's golden check (lemonade-burn tools/shader-debug/src/quant_golden.rs), with everything needed inline. Use when golden prints "SKIP <TYPE>: no reference decoder yet", or when asked to add NVFP4 (or another ggml type) to the golden check.
---

# Add a reference decoder to `shader-debug golden`

`golden` checks lemonade-burn's CPU decoder against a line-for-line port of ggml's `dequantize_row_*`.
A type without a port shows `SKIP <TYPE>: no reference decoder yet`. Your job: add the port. You do not
need to read any other file: every name, number and line you need is below.

## Rules (read first)

- Edit ONE file: `tools/shader-debug/src/quant_golden.rs`. Do not touch `upstream/` or other crates.
- Output plain code edits (SEARCH/REPLACE blocks or whole functions). Do not emit `<tool_call>` markup:
  the harness cannot run it and your edit is lost.
- Port ggml exactly. Never "improve" the formula: the point is an independent copy of ggml.
- Done = `cargo test -p lb-shader-debug` passes, including your new test, with no warning that points into
  `tools/shader-debug`. Ignore `warning: unused workspace dependency ...` from the root Cargo.toml: not yours.
- Module-level items (`const`, `fn`) go outside any `impl` or `fn` block, written exactly as given.
- Gate for a forge `test_cmd` (copy this; a plain `! grep '^warning'` fails on the workspace warnings):
  `cargo test -p lb-shader-debug > L 2>&1; grep -q '<test> ... ok' L && grep -q 'test result: ok' L && ! grep -q FAILED L && ! grep -A2 '^warning' L | grep -q 'tools/shader-debug'`

## The 6 edits (NVFP4 as the worked example)

ggml facts for NVFP4 (from ggml.h / ggml-common.h / ggml-impl.h / ggml-quants.c):
- type id `40`; block = 64 values in 36 bytes: `d[4]` (one UE4M3 scale byte per 16-value sub-block), then `qs[32]`.
- `kvalues_fp4 = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]` (int8).
- UE4M3 scale to f32:
```c
static inline float ggml_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exp = (x >> 3) & 0xF; int man = x & 0x7; float raw;
    if (exp == 0) raw = ldexpf((float) man, -9);
    else          raw = ldexpf(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}
```
- decode (per block, `qk = 64`, `qk_sub = 16`, 4 sub-blocks):
```c
for (int s = 0; s < 4; s++) {
    const float d = ggml_ue4m3_to_fp32(x[i].d[s]);
    float * yb = y + i*64 + s*16;
    for (int j = 0; j < 8; ++j) {
        const int8_t v0 = kvalues_fp4[x[i].qs[s*8 + j] & 0x0F];
        const int8_t v1 = kvalues_fp4[x[i].qs[s*8 + j] >>   4];
        yb[j + 0] = v0*d;
        yb[j + 8] = v1*d;
    }
}
```

Edits in `quant_golden.rs` (the `GgmlType` enum is near the top; each `match` below already has arms
like `GgmlType::Q8_0 => ...`; add one arm next to it):
1. enum `GgmlType`: add variant `Nvfp4`, and add `GgmlType::Nvfp4` to the `const ALL: [GgmlType; N]` list
   (bump `N` by one). `from_id` searches `ALL`, so it needs no change.
2. `fn id(self)`: `GgmlType::Nvfp4 => 40,`
3. `fn name(self)` (the match returning `"Q8_0"` etc.): `GgmlType::Nvfp4 => "NVFP4",`
4. `fn block_bytes(self)`: `GgmlType::Nvfp4 => 36,`; `fn block_elems(self)` (it ends in `_ => 256`): add
   `GgmlType::Nvfp4 => 64,` before the `_` arm; `fn sub_block(self)` (ends in `_ => 32`): add `GgmlType::Nvfp4 => 16,`.
5. Add the decoder next to `fn ref_q8_0` (same signature: one block in, one block of f32 out):
```rust
/// block_nvfp4: d[4] (UE4M3, one per 16 values), qs[32] (E2M1 nibbles). ggml-quants.c dequantize_row_nvfp4.
const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
fn ue4m3_to_f32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let (exp, man) = (((x >> 3) & 0xF) as i32, (x & 0x7) as f32);
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}
fn ref_nvfp4(b: &[u8], y: &mut [f32]) {
    for s in 0..4 {
        let d = ue4m3_to_f32(b[s]);
        for j in 0..8 {
            let q = b[4 + s * 8 + j];
            y[s * 16 + j] = KVALUES_FP4[(q & 0x0F) as usize] as f32 * d;
            y[s * 16 + j + 8] = KVALUES_FP4[(q >> 4) as usize] as f32 * d;
        }
    }
}
```
   and in `pub fn reference_decode`'s match: `GgmlType::Nvfp4 => ref_nvfp4(b, o),`
6. Test, inside the existing `#[cfg(test)] mod tests` (next to `q8_0_reference_uses_block_scale`):
```rust
#[test]
fn nvfp4_reference_one_block() {
    let mut b = vec![0u8; 36];
    b[0] = 0x38; // exp 7, man 0 -> 1.0 * 0.5 = 0.5
    b[1] = 0x40; // exp 8, man 0 -> 2.0 * 0.5 = 1.0
    b[4] = 0x72; // sub 0, j 0: low nibble 2 -> 2*0.5 = 1.0 at y[0]; high nibble 7 -> 12*0.5 = 6.0 at y[8]
    b[12] = 0x0D; // sub 1, j 0: low nibble 13 -> -6*1.0 = -6.0 at y[16]; high 0 -> 0.0 at y[24]
    let y = reference_decode(GgmlType::Nvfp4, &b);
    assert_eq!(y.len(), 64);
    assert_eq!((y[0], y[8], y[16], y[24]), (1.0, 6.0, -6.0, 0.0));
    assert!(y[32..].iter().all(|&v| v == 0.0)); // sub-blocks 2, 3 have scale 0
}
```

Other types: same 6 edits. Take the id from `ggml/include/ggml.h` (`GGML_TYPE_*`), the block struct from
`ggml/src/ggml-common.h`, and the loop from `dequantize_row_<type>` in `ggml/src/ggml-quants.c`
(T440: `/data/builds/llama-nautiburn-mainline/`). F32/BF16 are not quantised (one value per "block"):
block_elems 1, block_bytes 4 or 2; decode = the float (BF16: `f32::from_bits((u16 as u32) << 16)`).

## Run and read

```bash
cargo test -p lb-shader-debug                      # your test + the others, no warnings
cargo build --release -p lb-shader-debug
target/release/shader-debug golden --gguf <model.gguf> --blocks 2048
```
Inkling model: T440 `/mnt/raid0/models/inkling-2-mini/Mainline_Support/Inkling-2-Mini-UD-Q4_K_XL.gguf`.
Expected after NVFP4: a `PASS  NVFP4 ... lb-gguf ... bad=0` line (lb-gguf's NVFP4 is already bit-checked
against libggml, so a FAIL means the new reference port is wrong: re-check it against the C above).
A FAIL line names the first bad (block, sub-block, index); `bad_by_sub_block` patterns: every odd index =
nibble order, one whole sub-block = that sub-block's scale, everything = block size or scale format.

Report: the golden output lines and the test result, nothing invented. CPU only, `nice -n 10`; the fleet
runs in low-power standby: do not wake c1, c2 or c4.
