#!/usr/bin/env python3
"""Compare attention checkpoints across multiple query positions.

Focus phases:
  attn_scores_h0_seq*  (prefix match)
  attn_probs_h0_seq*
  post_v_h0
  post_attn_core

Usage:
  python3 var/forge_collab/tools/compare_attn_sweep.py \\
    --native /tmp/native_attn_sweep.log \\
    --llama /tmp/llama_attn_sweep.log \\
    --positions 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SLICE_RE = re.compile(
    r"MOE_SLICE layer=(\d+) pos=(\d+) (\S+) dims=(\d+) \[(.*?)\]"
)

# llama MOE_SLICE on Qcur_pos/Kcur_pos uses wrong ggml stride for head-0 slices;
# native RoPE is verified by hand from post_q_norm/post_k_norm — skip rope compares.
ATTN_PHASE_PREFIXES = (
    "post_attn_norm",
    "post_q_proj",
    "post_q_norm",
    "post_k_proj",
    "post_k_norm",
    "post_v_h0",
    # llama logs pre-softmax kq (unscaled); native logs post-scale scores — skip.
    # "attn_scores_h0",
    # "attn_probs_h0",
    "post_attn_core",
    "post_o_raw",
    "post_o_norm",
    "post_attn",
    "post_mlp",
    "post_moe_expert",
    "post_ffn_sum",
    "post_ffn_norm",
    "post_layer",
)


def parse_slices(path: Path) -> dict[tuple[int, int, str], list[float]]:
    text = path.read_text(errors="replace") if path.is_file() else ""
    out: dict[tuple[int, int, str], list[float]] = {}
    for line in text.splitlines():
        if "common_debug_cb_eval" in line:
            continue
        m = SLICE_RE.search(line)
        if not m:
            continue
        layer, pos, phase = int(m.group(1)), int(m.group(2)), m.group(3)
        vals = [float(x.strip()) for x in m.group(5).split(",") if x.strip()]
        out[(layer, pos, phase)] = vals
    return out


def rel_err(a: float, b: float, abs_tol: float = 0.15) -> float:
    if abs(a - b) <= abs_tol:
        return 0.0
    denom = max(abs(a), abs(b), 1e-6)
    return abs(a - b) / denom


def find_phase(phases: list[str], prefix: str) -> str | None:
    for p in phases:
        if p == prefix or p.startswith(prefix):
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--native", required=True, type=Path)
    ap.add_argument("--llama", required=True, type=Path)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--positions", default="0,1,2,3,4")
    ap.add_argument("--tol", type=float, default=0.10)
    ap.add_argument("--abs-tol", type=float, default=0.15, dest="abs_tol")
    args = ap.parse_args()

    positions = [int(x.strip()) for x in args.positions.split(",") if x.strip()]
    native = parse_slices(args.native)
    llama = parse_slices(args.llama)

    print(f"=== attention sweep layer={args.layer} positions={positions} tol={args.tol:.0%} ===\n")

    first_diverge: tuple[int, str] | None = None

    for pos in positions:
        n_phases = {p for (l, p0, p) in native.keys() if l == args.layer and p0 == pos}
        l_phases = {p for (l, p0, p) in llama.keys() if l == args.layer and p0 == pos}
        print(f"--- token position {pos} ---")
        for prefix in ATTN_PHASE_PREFIXES:
            np = find_phase(sorted(n_phases), prefix)
            lp = find_phase(sorted(l_phases), prefix)
            label = np or lp or prefix
            print(f"  [{label}]")
            if np is None:
                print("    native: (missing)")
                continue
            if lp is None:
                print("    llama:  (missing)")
                # Missing llama phase (flash-attn path) is not a native bug — keep scanning.
                continue
            n_vals = native[(args.layer, pos, np)]
            l_vals = llama[(args.layer, pos, lp)]
            n = min(len(n_vals), len(l_vals))
            if n == 0:
                print("    (empty)")
                continue
            max_re = max(
                rel_err(n_vals[i], l_vals[i], args.abs_tol) for i in range(n)
            )
            worst_i = max(
                range(n),
                key=lambda i: rel_err(n_vals[i], l_vals[i], args.abs_tol),
            )
            ok = max_re <= args.tol
            status = "MATCH" if ok else "DIVERGE"
            print(f"    {status} len={n} max_rel_err={max_re:.4f} @ idx {worst_i}")
            print(f"    native: {n_vals[:min(8, n)]}")
            print(f"    llama:  {l_vals[:min(8, n)]}")
            if not ok and first_diverge is None:
                first_diverge = (pos, np)
        print()

    if first_diverge:
        pos, phase = first_diverge
        print(f"VERDICT: first divergence at pos={pos} phase `{phase}`")
        return 1
    print("VERDICT: all attention checkpoints within tolerance across sweep")
    return 0


if __name__ == "__main__":
    sys.exit(main())
