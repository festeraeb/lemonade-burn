# Pictures for the Qwen 4 family (`qwen4exp`)

A chat request may carry PNG and JPEG pictures when the server is started with the model's picture part (`--mmproj`, GGUF `clip` /
`qwen3vl_merger`). NemoChonk-Nano (`pixtral`): the same server option and knobs, see docs/NANOCHONK.md.

```sh
cargo build --release -p lb-server --features qwen4-cuda
lemonade-burn-server --model MODEL.gguf --mmproj mmproj.gguf --gpu --gpu-budget-mb N --ctx 16384 --port 8000
```

```json
{"messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}},
  {"type": "text", "text": "What does the sign say?"}]}]}
```

Only `data:` URLs are read; nothing is fetched. A broken picture, a picture that is too large, an address, or a server without `--mmproj` gives
a 400 that says so. `/v1/models` lists `"multimodal"` among the `capabilities`, it and `/health` have `"modalities": {"vision": true}`.

## Knobs

| Knob | Meaning |
|---|---|
| `LB_VISION_WGPU_DEVICE` | the same for a build with Vulkan: `bus:0000:da:00.0`, `discrete:N`, or `cpu` |
| `LB_VISION_CUDA_DEVICE` | card of the picture part, or `cpu`. Default: the model's card with `--gpu`, else the processors. A build without CUDA: the processors |
| `LB_VISION_KEEP=0` | the weights leave the card between pictures and come from the (mapped) file, a block at a time |
| `LB_VISION_MAX_PIXELS`, `LB_VISION_MIN_PIXELS` | area a picture is resized to; default: the file's, as llama.cpp (at most 2116 tokens; a token is 32 x 32 pixels) |
| `LB_VISION_SCORE_MB` | room for the attention scores of one step (256) |
| `LB_VISION_MAX_MB` | largest picture file (20) |
| `LB_VISION_GEMM=burn` | Burn's matrix products instead of our own kernel (`lb-vision/src/card.rs`) |
| `LB_VISION_TIMES=1` | one line with the seconds of every kind of step (the whole gets slower) |

The picture part goes onto the card before the language model. Where both share a card, the room its work takes is kept free of experts
(`LB_Q4_SPARE_MB` overrides that): 1.7 GB for the largest picture, less with a smaller `LB_VISION_MAX_PIXELS`. A 4 GB card holds the language
model's dense part and the picture part only with `LB_VISION_KEEP=0 LB_VISION_MAX_PIXELS=307200 LB_Q4_SPARE_MB=1100 LB_Q4_BATCH=16 --ctx 1024`.

Card memory of the process with the picture part alone, highest seen on a Quadro P1000 (weights 785 MB, f16 file):

| | up to 300 tokens (640 x 480) | 2072 tokens (1792 x 1184) |
|---|---|---|
| weights kept | 1.31 to 1.37 GB | 2.46 GB |
| `LB_VISION_KEEP=0` | 0.41 to 0.50 GB | 1.96 GB |

Time on that card, warm: 160 x 96 pixels 0.8 s, 480 x 320 4.9 s, 640 x 480 9.5 s, 1792 x 1184 182 s; streamed weights add about 1.6 s. The first
picture compiles kernels (about 5 s more). (These are times with Burn's matrix products. With our own, `lb-vision/src/card.rs`, NemoChonk's tower on
the same card: the products of 480 x 320 pixels 1.6 s instead of 5.9, and it fits the card with streamed weights, where Burn's ran out of memory.
The Qwen towers were not timed again.)

## How it works

* `crates/lb-vision`: decoding, resizing (Pillow's bicubic, as llama.cpp), and the tower in Burn, on the processors or a card. It knows nothing
  of the language model.
* `crates/lb-pics` (rotary places: `crates/lb-qwen4/src/pics.rs`): a picture's cells have token ids of their own (top bit set, 68 bits of a hash of the pixels and the cell's
  number). So prefix reuse, checkpoints and saved reads tell pictures apart by comparing tokens as they always did. A sequence without such ids
  takes the code it took before.
* Rotary places have three parts (time, row, column), the text after a picture goes on at start + max(width, height). The n-gram hash sees the
  picture token. The pooled keys of the sparse attention turn by the place of their first cell.
* On the card the kernels that rotate have a second form (`mrope`) that takes the places from a buffer; text launches the first.
* Not with pictures: request records, routing scrapes, value captures (refused). Copied drafts stop before a picture.
* Not tested with pictures: the model's own draft layer (`LB_Q4_MTP=1`; it is given the pictures' vectors and places, and the model checks every
  draft) and a model split over several cards.

## Checked against llama.cpp

`tools/qwen4-ref/mm-dump.cpp` writes what llama.cpp computes for a picture and a prompt around it. llama.cpp's processor path rounds activations to
the partner type of the weights (Q8_K, BF16, F16) and takes GELU from a half-precision table. That noise (mean 0.2 to 0.45 of a logit) hides
mistakes: a wrong picture grid looked no worse. So the reference is built with `mm-dump.patch`, which takes the rounding out:

```sh
cd LLAMA && patch -p1 < .../tools/qwen4-ref/mm-dump.patch && cp .../tools/qwen4-ref/mm-dump.cpp tools/mtmd/
cmake -B build-exact -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DCMAKE_C_FLAGS=-DMM_EXACT_GELU -DCMAKE_CXX_FLAGS=-DMM_EXACT_GELU && cmake --build build-exact --target mm-dump
python3 mm-pictures.py                                   # draws ./pics
PYTHONPATH=LLAMA/gguf-py python3 mmproj-f32.py mmproj.gguf mmproj-f32.gguf
mm-dump mmproj-f32.gguf pics/wide.png wide               # wide.rgb, .pix, .emb: the tower
mm-dump mmproj.gguf pics/small.png small MODEL.gguf "$(cat small.prompt)" 8     # .tok, .emb, .gen, .logits; <__media__> marks the picture
vision-check mmproj-f32.gguf pics/wide.png wide --same-pixels --half-pixels
qwen4-check --model MODEL.gguf picture --reference small --grid 5x3 [--layers] [--card-mb 600 [--batch 7]]
```

Measured 2026-12-29, Agent-Venus-35BA3B's picture part, Qwen4-35B-A3B UD-IQ2_M, "largest" = largest difference:

* Pixels: the resized pictures are bit-equal (five pictures, up to 3017 x 2011). JPEG decoders differ by up to 5 of 255 in 14 % of the values. The
  tower is sensitive to that: for a photo it moved the vectors by 8 % (rms).
* Tower, relative rms, against the reference with f32 weights: 1.8e-6 to 4.4e-5 on the processors; on the P1000 (f16 file) 1.1e-5 to 1.4e-4.
  Against llama.cpp as it ships: 1e-3 to 2e-3, its own rounding.
* Logits after a prompt, with llama.cpp's tower vectors:

| Prompt | tokens (picture) | steps | same top token | largest, processors | largest, P1000 |
|---|---|---|---|---|---|
| text | 55 | 16 | 16 | 4.0e-5 | 1.4e-5 |
| a word | 54 (5 x 3) | 8 | 8 | 4.9e-5 | 1.7e-5 |
| ... in batches of 7 / token by token | | 8 | 8 | | 1.5e-5 / 2.3e-5 |
| shapes | 187 (15 x 10) | 16 | 16 | 6.6e-5 | 3.0e-5 |
| photo and long text (sparse attention selects) | 2499 (20 x 15) | 8 | 8 | 2.0 (see below) | 1.2e-3 |
| control: word, grid 15 x 1 | | 8 | 7 | 3.7 | 3.7 |
| control: word, EOS in the n-gram hash | | 8 | 7 | 3.8 | |
| control: shapes, grid 10 x 15 | | 16 | 16 | 4.5 | |

* The 2.0 of the long prompt is a tie in the expert routing. Layer by layer all 2499 cells agree to 6e-6 up to the attention of layer 7. There
  the experts of one cell, 1599, differ: our 8th expert is 59, llama.cpp's is 24, and their router logits are 9.5e-7 apart
  (`LB_Q4_TRACE_ROUTE=2e-5` prints such ties). Everything that differs later comes after such a cell.
* The model is that sensitive, so the wording of an answer can depend on rounding. The tower on the P1000 and on the processors differ by 8e-6
  (rms) for the shapes picture; for one question the second word was "image" with one and "shapes" with the other (the reference has them
  0.25 apart). Each repeats exactly.
* Text without pictures, this branch against the commit before it, logits of every position: identical in every bit in five runs: 300
  positions on the processors; on the P1000 300 one at a time and 2400 in batches of 64, and both ways over 300 with the sparse attention selecting
  (`LB_Q4_QSA_TOPK=64`). On a card set `LB_Q4_LANE=0` for such a comparison: otherwise measured times decide where an expert is computed, and one
  build differs from itself.
