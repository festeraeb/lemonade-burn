# Third-party material

## llama.cpp i-quant tables

`crates/lb-gguf/src/iq_grids.rs` holds lookup tables copied, as data, from llama.cpp
(`ggml/src/ggml-common.h`, commit e14a779719652200cec7ad58dfa4820edc347182): `kmask_iq2xs`,
`ksigns_iq2xs`, `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`, `iq3s_grid`, `iq1s_grid`,
and the `IQ1S_DELTA` / `IQ1M_DELTA` constants. They define the GGUF i-quant formats (the formats
cannot be decoded without them). No llama.cpp code is included; lemonade-burn's decoders are its own.
The 16 IQ4 levels in `crates/lb-gguf/src/types.rs` (`IQ4_LEVELS`) are the same format constant.

Those tables are under the MIT license:

```
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Qwen4 chat template (test data)

`crates/lb-server/tests/data/qwen4-chat-template.jinja` is the `tokenizer.chat_template` metadata value of the
Qwen4-35B-A3B GGUF (UD-Q4_K_XL; the file states `general.license = apache-2.0`), copied unchanged. It is test data
only: the lb-server tests render it and compare the result with jinja2 renders of the same text
(`scripts/qwen4/chat_cases.py`, `crates/lb-server/tests/data/qwen4_chat_cases.json`). It is not built into the
server, which reads the template from the model file it loads.

## Changed copies of other crates (`vendor/`)

`vendor/` holds copies of published crates with our fixes, used in place of the originals:

| Crate | License |
|---|---|
| `cubecl-common`, `cubecl-ir`, `cubecl-llvm`, `cubecl-wgpu` | MIT or Apache-2.0 |
| `pliron-llvm`, `pliron-spirv` | Apache-2.0 |
| `wgpu-hal` | MIT or Apache-2.0 |

The license texts lie beside each crate.
