#!/usr/bin/env python3
"""Split NautiBurn routing scrapes by request into train/ and heldout/ and summarise train.

    split_scrapes.py <rawdir> <outdir> [--seed 20261128] [--heldout 0.2] [--manifest FILE] [--copy]

Reads  <rawdir>/run-*.json  (what run_scrapes.sh collects under <outdir>/raw), groups the files into requests,
splits the requests (not the files) into <outdir>/train/ and <outdir>/heldout/ (hard links, or copies with
--copy / when linking fails), writes <outdir>/split.json (which request went where) and <outdir>/summary.json
(statistics computed on train only; heldout is used only for the static-placement transfer check).
Python 3 standard library only. Streams one request at a time.

SCRAPE FILE SCHEMA (as written by common/nautiburn_moe_server_scrape.cpp, NautiBurn MoE scrape v7, schema 2;
checked against real files, e.g. /mnt/fast/scrape-v2/strata-gpu-test/scr-B/run-1794410146-1.json)
---------------------------------------------------------------------------------------------------
File name   run-<epoch seconds>-<n>.json, n = per-server sequence counter (1, 2, ...). The server writer
            gives prefill AND decode files this same name shape; the phase is the "phase" field inside.
            (Other tools write a "-decode" suffix; this script accepts both and trusts the "phase" field.)
            Files are written under a dot name and renamed, so run-*.json files are always complete.
Top level   {"schema_version": 2,                 # 1: no weights/scores/near_*
             "model_id": "inkling-2-mini-q4kxl",  # NAUTIBURN_MODEL_ID
             "request_id": "nb-server-<epoch>-<n>-p<pos0>",
                                                   # -p<pos0> = absolute position of token_ids[0] in its sequence
                                                   # (omitted when unknown). It is a per-FILE id: the server does
                                                   # not link the files of one HTTP request.
             "class_id": "...",                   # NAUTIBURN_CLASS_ID: one value per server process
             "source": "scrape",
             "phase": "prefill" | "decode",
             "n_tokens": int,                     # tokens in this file (max token_pos + 1)
             "dtype": "gguf", "score_kind": "logit", "gating": "...", "near_k": int,   # schema 2
             "token_ids": [int, ...],             # the file's tokens (decode: the generated tokens fed back)
             "activations": [row, ...]}
Row         {"layer": int,                        # llama.cpp cache SLOT (Inkling: 0-47, see below)
             "token_pos": int,                    # index within THIS file; absolute position = pos0 + token_pos
             "expert_ids": [k ints],              # the router's top-k (Inkling: 8 of 128), in rank order
             "weights": [k floats],               # schema 2: routing weights of those experts
             "scores": [k floats], "near_ids": [...], "near_scores": [...]}   # schema 2: logits, runners-up
Phases      A long prompt is written as several prefill files (one per ubatch chunk, token_pos restarts at 0
            in each; -p<pos0> orders them). All decode steps of a request are held and written as one decode
            file (up to 512 tokens), token_pos = decode step index. A model whose last layer only computes the
            output rows has rows for just the last prompt token at that slot: rows can be missing, so every
            statistic below tolerates missing (slot, position) rows.
Inkling-2-Mini slots   layer = slot 0-47: slots 0-23 = physical layers 0-23 on loop pass 1; slots 24-35 = pass 2
            of physical layers 6-17; slots 36-47 = pass 3 of physical layers 6-17.
            phys(slot) = slot if slot < 24 else 6 + (slot - 24) % 12; pass = 0 if slot < 24 else 1 + (slot - 24) // 12.

Request grouping. With a manifest (run_scrapes.sh writes <outdir>/manifest.json with the files each request
produced, plus its class) the manifest decides. Without one, files are ordered by sequence number and a new
request starts at a prefill file that follows a decode file or has pos0 == 0; decode files join the open request.

Statistics (train only; "decode" and "prefill" phases separately; reused from scripts/inkling2/galaxy_*.py,
now on per-token rows instead of an aggregate file):
  per_slot        experts covering 50/80/90/95 % of picks, effective experts exp(entropy of the pick shares)
  loop_reuse      physical layers 6-17: mean per-token overlap (of k) between pass pairs 1-2, 2-3, 1-3; mean distinct
                  experts over the 3 passes (of 3k picks); share of pass-2/3 routing weight on experts pass 1 used
  temporal_reuse  fraction of picks already used at the same slot in the previous W tokens of the same request,
                  W in 1, 4, 16, 32, 64; counted for tokens at absolute position >= W, history spans prefill
                  into decode of the same request
  static_placement  (physical layer, expert) ranked by expected uses per token (sum over the layer's slots of pick
                  frequency); share of all expert computations covered by the top N, on train (in-sample) and
                  heldout (transfer), plus the heldout oracle (ranking by heldout itself); 4.48 MB per expert
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import sys
from collections import defaultdict

N_SLOTS = 48
LOOP_PHYS = list(range(6, 18))
WINDOWS = (1, 4, 16, 32, 64)
PLACEMENT_N = (128, 256, 450, 512, 768, 1024)
EXPERT_MB = 4.48
COVER = (0.5, 0.8, 0.9, 0.95)
PHASES = ("decode", "prefill")
FILE_RE = re.compile(r"^run-(\d+)-(\d+)(-decode)?\.json$")
POS_RE = re.compile(r"-p(\d+)$")


def phys_of(slot):
    return slot if slot < 24 else 6 + (slot - 24) % 12


def pass_of(slot):
    return 0 if slot < 24 else 1 + (slot - 24) // 12


# ------------------------------------------------------------------------------------------ reading


def list_scrape_files(rawdir):
    out = []
    for name in sorted(os.listdir(rawdir)):
        m = FILE_RE.match(name)
        if m:
            out.append((int(m.group(2)), 1 if m.group(3) else 0, int(m.group(1)), name))
    out.sort()
    return [name for (_n, _d, _e, name) in out]


def read_header(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return d


def file_pos0(d):
    m = POS_RE.search(d.get("request_id", ""))
    return int(m.group(1)) if m else None


def group_files(rawdir, names):
    """Infer requests from file order. Returns [{"files": [...], "class": class_id}]."""
    reqs = []
    cur = None
    prev_phase = None
    for name in names:
        d = read_header(os.path.join(rawdir, name))
        phase = d.get("phase")
        pos0 = file_pos0(d)
        new = cur is None
        if phase == "prefill" and cur is not None and (prev_phase == "decode" or pos0 == 0):
            new = True
        if new:
            cur = {"files": [], "class": d.get("class_id", "")}
            reqs.append(cur)
        cur["files"].append(name)
        prev_phase = phase
    return reqs


def read_request(rawdir, files):
    """Rows of one request: by_slot[slot][abs_pos] = (phase, ids tuple, weights tuple or None)."""
    by_slot = defaultdict(dict)
    pre_end = 0
    for name in files:
        d = read_header(os.path.join(rawdir, name))
        phase = d.get("phase")
        if phase not in PHASES:
            continue
        pos0 = file_pos0(d)
        if pos0 is None:   # no -p<pos0> in the request id: follow on from the prompt chunks seen so far
            pos0 = pre_end
        for r in d.get("activations", []):
            ids = tuple(r["expert_ids"])
            w = r.get("weights")
            by_slot[r["layer"]][pos0 + r["token_pos"]] = (phase, ids, tuple(w) if w else None)
        if phase == "prefill":
            pre_end = pos0 + d.get("n_tokens", 0)
    return by_slot


# ------------------------------------------------------------------------------------------ statistics


class Counts:
    """Pick counts per slot and phase; all that static placement needs."""

    def __init__(self):
        self.pick = {ph: [defaultdict(int) for _ in range(N_SLOTS)] for ph in PHASES}
        self.rows = {ph: [0] * N_SLOTS for ph in PHASES}

    def add(self, by_slot):
        for slot, rows in by_slot.items():
            if not 0 <= slot < N_SLOTS:
                continue
            for (ph, ids, _w) in rows.values():
                self.rows[ph][slot] += 1
                c = self.pick[ph][slot]
                for e in ids:
                    c[e] += 1

    def uses(self, phase):
        """Expected uses per token of (physical layer, expert): sum over the layer's slots of pick frequency."""
        use = defaultdict(float)
        for slot in range(N_SLOTS):
            n = self.rows[phase][slot]
            if n == 0:
                continue
            p = phys_of(slot)
            for e, c in self.pick[phase][slot].items():
                use[(p, e)] += c / n
        return use


class TrainAcc(Counts):
    def __init__(self):
        super().__init__()
        self.requests = 0
        self.tokens = {ph: 0 for ph in PHASES}
        self.k = 0
        self.loop = {ph: {p: defaultdict(float) for p in LOOP_PHYS} for ph in PHASES}
        self.win_hit = {ph: [[0] * len(WINDOWS) for _ in range(N_SLOTS)] for ph in PHASES}
        self.win_tot = {ph: [[0] * len(WINDOWS) for _ in range(N_SLOTS)] for ph in PHASES}

    def add_request(self, by_slot):
        self.add(by_slot)
        self.requests += 1
        toks = {ph: set() for ph in PHASES}
        for slot, rows in by_slot.items():
            for pos, (ph, ids, _w) in rows.items():
                toks[ph].add(pos)
                self.k = max(self.k, len(ids))
        for ph in PHASES:
            self.tokens[ph] += len(toks[ph])
        self._temporal(by_slot)
        self._loop(by_slot)

    def _temporal(self, by_slot):
        for slot, rows in by_slot.items():
            if not 0 <= slot < N_SLOTS:
                continue
            last = {}
            for pos in sorted(rows):
                ph, ids, _w = rows[pos]
                hit = self.win_hit[ph][slot]
                tot = self.win_tot[ph][slot]
                for e in ids:
                    d = pos - last.get(e, -(10 ** 9))
                    for wi, W in enumerate(WINDOWS):
                        if pos >= W:
                            tot[wi] += 1
                            if d <= W:
                                hit[wi] += 1
                for e in ids:
                    last[e] = pos

    def _loop(self, by_slot):
        for p in LOOP_PHYS:
            s1, s2, s3 = p, 24 + (p - 6), 36 + (p - 6)
            r1, r2, r3 = by_slot.get(s1, {}), by_slot.get(s2, {}), by_slot.get(s3, {})
            for pos, (ph, ids1, _w1) in r1.items():
                a = set(ids1)
                b = set(r2[pos][1]) if pos in r2 else None
                c = set(r3[pos][1]) if pos in r3 else None
                acc = self.loop[ph][p]
                if b is not None:
                    acc["n12"] += 1
                    acc["o12"] += len(a & b)
                if c is not None:
                    acc["n13"] += 1
                    acc["o13"] += len(a & c)
                if b is not None and c is not None:
                    acc["n23"] += 1
                    acc["o23"] += len(b & c)
                    acc["n123"] += 1
                    acc["distinct"] += len(a | b | c)
                for rows in (r2, r3):
                    if pos in rows and rows[pos][2]:
                        for e, w in zip(rows[pos][1], rows[pos][2]):
                            acc["w_tot"] += w
                            if e in a:
                                acc["w_reuse"] += w


def cover_counts(counts, total):
    t = sorted(counts.values(), reverse=True)
    out = []
    for p in COVER:
        c = 0
        n = 0
        for x in t:
            c += x
            n += 1
            if c >= p * total - 1e-9:
                break
        out.append(n)
    return out


def eff_experts(counts, total):
    return math.exp(-sum((c / total) * math.log(c / total) for c in counts.values() if c > 0))


def ratio(a, b):
    return a / b if b else None


def placement(train_use, held_use, held_present):
    total_t = sum(train_use.values())
    ranked = sorted(train_use.items(), key=lambda kv: (-kv[1], kv[0]))
    total_h = sum(held_use.values()) if held_present else 0.0
    ranked_h = sorted(held_use.items(), key=lambda kv: (-kv[1], kv[0]))
    out = []
    for n in PLACEMENT_N:
        top = [k for k, _v in ranked[:n]]
        row = {"n_experts": n, "gb": round(n * EXPERT_MB / 1024, 3),
               "train_coverage": ratio(sum(train_use[k] for k in top), total_t)}
        if held_present and total_h > 0:
            row["heldout_coverage"] = sum(held_use.get(k, 0.0) for k in top) / total_h
            row["heldout_oracle_coverage"] = sum(v for _k, v in ranked_h[:n]) / total_h
        else:
            row["heldout_coverage"] = None
            row["heldout_oracle_coverage"] = None
        out.append(row)
    return out


def summarise(train, held, meta):
    summ = {"meta": meta}
    for ph in PHASES:
        s = {"tokens": train.tokens[ph], "rows": sum(train.rows[ph]), "k": train.k}
        per_slot = []
        for slot in range(N_SLOTS):
            n = train.rows[ph][slot]
            row = {"slot": slot, "phys": phys_of(slot), "pass": pass_of(slot) + 1, "rows": n}
            if n:
                total = sum(train.pick[ph][slot].values())
                c = cover_counts(train.pick[ph][slot], total)
                row.update({"n50": c[0], "n80": c[1], "n90": c[2], "n95": c[3],
                            "effective_experts": round(eff_experts(train.pick[ph][slot], total), 3)})
            per_slot.append(row)
        s["per_slot"] = per_slot
        loops = []
        for p in LOOP_PHYS:
            a = train.loop[ph][p]
            loops.append({
                "phys": p,
                "overlap_pass1_pass2": ratio(a["o12"], a["n12"]),
                "overlap_pass2_pass3": ratio(a["o23"], a["n23"]),
                "overlap_pass1_pass3": ratio(a["o13"], a["n13"]),
                "distinct_experts_over_3_passes": ratio(a["distinct"], a["n123"]),
                "pass23_weight_share_on_pass1_experts": ratio(a["w_reuse"], a["w_tot"]) if a["w_tot"] else None,
                "tokens": int(a["n123"])})
        s["loop_reuse"] = loops
        temporal = {}
        for wi, W in enumerate(WINDOWS):
            ht = sum(train.win_hit[ph][sl][wi] for sl in range(N_SLOTS))
            tt = sum(train.win_tot[ph][sl][wi] for sl in range(N_SLOTS))
            temporal["W%d" % W] = {
                "overall": ratio(ht, tt),
                "per_slot": [ratio(train.win_hit[ph][sl][wi], train.win_tot[ph][sl][wi]) for sl in range(N_SLOTS)]}
        s["temporal_reuse"] = temporal
        held_present = sum(held.rows[ph]) > 0
        s["static_placement"] = placement(train.uses(ph), held.uses(ph), held_present)
        summ[ph] = s
    return summ


# ------------------------------------------------------------------------------------------ splitting


def split_requests(reqs, seed, frac):
    """reqs: [{"key", "class", ...}]. Returns (train keys, heldout keys); stratified by class, fixed seed."""
    by_class = defaultdict(list)
    for r in reqs:
        by_class[r["class"]].append(r["key"])
    rng = random.Random(seed)
    held = set()
    for cls in sorted(by_class):
        keys = sorted(by_class[cls])
        rng.shuffle(keys)
        n = len(keys)
        k = int(frac * n + 0.5)
        if frac > 0 and n >= 2:
            k = max(1, min(k, n - 1))
        held.update(keys[:k])
    train = sorted(r["key"] for r in reqs if r["key"] not in held)
    return train, sorted(held)


def link_or_copy(src, dst, copy):
    if os.path.exists(dst):
        os.remove(dst)
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def load_requests(rawdir, manifest_path):
    """Returns list of {"key", "class", "files"}, plus the excluded list."""
    present = set(list_scrape_files(rawdir))
    excluded = []
    reqs = []
    if manifest_path and os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            man = json.load(f)
        used = set()
        for e in man.get("requests", []):
            files = [x for x in e.get("files", []) if x in present]
            missing = [x for x in e.get("files", []) if x not in present]
            if e.get("status", "ok") != "ok" or not files:
                excluded.append({"key": e.get("id"), "reason": "status=%s files=%d" % (e.get("status"), len(files))})
                continue
            if missing:
                print("warning: request %s lists missing files %s" % (e.get("id"), missing), file=sys.stderr)
            used.update(files)
            reqs.append({"key": e["id"], "class": e.get("class", ""), "files": files})
        stray = sorted(present - used)
        if stray:
            print("warning: %d scrape files belong to no manifest request (left out): %s" % (len(stray), stray[:5]),
                  file=sys.stderr)
        return reqs, excluded, True
    names = list_scrape_files(rawdir)
    for g in group_files(rawdir, names):
        m = FILE_RE.match(g["files"][0])
        reqs.append({"key": "req-%s-%05d" % (m.group(1), int(m.group(2))), "class": g["class"], "files": g["files"]})
    return reqs, excluded, False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("rawdir")
    ap.add_argument("outdir")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--heldout", type=float, default=0.2, help="fraction of requests (per class) held out")
    ap.add_argument("--manifest", default=None, help="manifest.json from run_scrapes.sh (default: <rawdir>/../manifest.json)")
    ap.add_argument("--copy", action="store_true", help="copy files instead of hard-linking")
    args = ap.parse_args(argv)

    rawdir = os.path.abspath(args.rawdir)
    manifest = args.manifest or os.path.join(os.path.dirname(rawdir), "manifest.json")
    reqs, excluded, have_manifest = load_requests(rawdir, manifest)
    if not reqs:
        print("no scrape requests found in %s" % rawdir, file=sys.stderr)
        return 2
    train_keys, held_keys = split_requests(reqs, args.seed, args.heldout)
    held_set = set(held_keys)
    by_key = {r["key"]: r for r in reqs}

    out = os.path.abspath(args.outdir)
    for sub in ("train", "heldout"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        for old in os.listdir(os.path.join(out, sub)):   # reproducible: a rerun replaces the split
            if FILE_RE.match(old):
                os.remove(os.path.join(out, sub, old))
    for key in train_keys + held_keys:
        sub = "heldout" if key in held_set else "train"
        for name in by_key[key]["files"]:
            link_or_copy(os.path.join(rawdir, name), os.path.join(out, sub, name), args.copy)

    train, held = TrainAcc(), Counts()
    no_decode = []

    def load(key):
        rows = read_request(rawdir, by_key[key]["files"])
        if not any(ph == "decode" for r in rows.values() for (ph, _i, _w) in r.values()):
            no_decode.append(key)
            print("warning: request %s has no decode file; its prefill rows are used, it adds nothing to decode "
                  "statistics (a late decode file may have been attributed to the next request)" % key, file=sys.stderr)
        return rows

    for key in train_keys:
        train.add_request(load(key))
    for key in held_keys:
        held.add(load(key))

    classes = defaultdict(lambda: {"train": 0, "heldout": 0})
    for r in reqs:
        classes[r["class"]]["heldout" if r["key"] in held_set else "train"] += 1
    meta = {"seed": args.seed, "heldout_fraction": args.heldout, "manifest": have_manifest,
            "requests": len(reqs), "train_requests": len(train_keys), "heldout_requests": len(held_keys),
            "per_class": dict(classes), "excluded": excluded, "requests_without_decode": no_decode, "expert_mb": EXPERT_MB,
            "windows": list(WINDOWS), "note": "statistics computed on train only; heldout used for placement transfer"}
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summarise(train, held, meta), f, indent=1)
    with open(os.path.join(out, "split.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "heldout_fraction": args.heldout, "train": train_keys, "heldout": held_keys,
                   "files": {k: by_key[k]["files"] for k in train_keys + held_keys}, "excluded": excluded}, f, indent=1)
    print("%d requests: %d train, %d heldout (seed %d)  ->  %s" % (len(reqs), len(train_keys), len(held_keys), args.seed, out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
