#!/usr/bin/env python3
"""Read a capture file written by lemonade-burn (crates/lb-capture).

    read_capture.py FILE            print the metadata and every tensor's name, type and shape
    from read_capture import load   load(path) -> (dict name -> numpy array, dict metadata)

A capture is a safetensors file: `token_ids`, `positions`, and one array `<tap>-<layer>` of
shape [positions, width] per tapped point (`l_out`, `ffn_inp`, `attn_out`, `ffn_out`,
`ffn_moe_logits`, `ffn_moe_topk`, `ffn_moe_weights`). With `positions` = mean each array has
one row. Taps listed in metadata `derived` were computed from other taps on the host.
The `safetensors` package reads the same files; this needs only numpy.
"""

import json
import struct
import sys

import numpy as np

_DTYPES = {"F32": "<f4", "U32": "<u4"}


def load(path):
    with open(path, "rb") as f:
        raw = f.read()
    (n,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8:8 + n])
    body = memoryview(raw)[8 + n:]
    meta = header.pop("__metadata__", {})
    out = {}
    for name, info in header.items():
        a, z = info["data_offsets"]
        out[name] = np.frombuffer(body[a:z], dtype=_DTYPES[info["dtype"]]).reshape(info["shape"])
    return out, meta


if __name__ == "__main__":
    arrays, meta = load(sys.argv[1])
    for k in sorted(meta):
        print(f"{k}: {meta[k]}")
    for name in sorted(arrays):
        a = arrays[name]
        print(f"{name}  {a.dtype}  {list(a.shape)}")
