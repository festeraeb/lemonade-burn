#!/usr/bin/env python3
"""Self-test for split_scrapes.py on synthetic scrapes with a known routing pattern. Plain asserts:

    python3 scripts/inkling2/test_split_scrapes.py

Pattern (128 experts, k = 8), token t at absolute position t, request = 96 prompt tokens (two prefill files
of 48, token_pos restarting at 0) + 32 decode tokens (one decode file at pos0 = 96):
  b(slot, t) = (8 * (phys % 8) + 8 * (t % 8)) % 64                      # 8 aligned blocks of 8 experts in 0..63
  pass 1 (slots 0-23):  experts b..b+7, weights 1/8 each
  pass 2 (slots 24-35): b..b+4 plus 3 experts in 64..127,  weight 0.15 on the 5 shared, 0.25/3 on the 3 new
  pass 3 (slots 36-47): b..b+4 plus 3 other experts in 64..127, weight 0.10 on the 5 shared, 0.5/3 on the 3 new
So every slot spreads its picks uniformly over 64 experts, passes share exactly 5 of 8, a block recurs every 8 tokens.
Known answers: n50/80/90/95 = 32/52/58/61, effective experts 64; pass overlaps 5, distinct over 3 passes 14,
pass-2/3 weight share on pass-1 experts 0.625; temporal reuse W=1,4 -> 0 and W=16,32,64 -> 1; static placement
coverage(N) = (min(N,480)*0.375 + max(N-480,0)*0.125) / 384, identical on heldout.
"""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_scrapes as S  # noqa: E402

P, D, CHUNK = 96, 32, 48


def routing(slot, t):
    p = S.phys_of(slot)
    b = (8 * (p % 8) + 8 * (t % 8)) % 64
    base = list(range(b, b + 5))
    if slot < 24:
        return list(range(b, b + 8)), [0.125] * 8
    blk = 64 + 8 * (t % 8)
    if slot < 36:
        return base + [blk, blk + 1, blk + 2], [0.15] * 5 + [0.25 / 3] * 3
    return base + [blk + 3, blk + 4, blk + 5], [0.10] * 5 + [0.5 / 3] * 3


def rows_for(t0, n):
    rows = []
    for i in range(n):
        for slot in range(48):
            ids, w = routing(slot, t0 + i)
            rows.append({"layer": slot, "token_pos": i, "expert_ids": ids, "weights": w})
    return rows


def write_file(d, epoch, seq, phase, pos0, n, suffix="", with_pos=True):
    rid = "nb-server-%d-%d" % (epoch, seq) + ("-p%d" % pos0 if with_pos else "")
    doc = {"schema_version": 2, "model_id": "synthetic", "request_id": rid, "class_id": "test", "source": "scrape",
           "phase": phase, "n_tokens": n, "dtype": "gguf", "token_ids": list(range(n)), "activations": rows_for(pos0, n)}
    name = "run-%d-%d%s.json" % (epoch, seq, suffix)
    with open(os.path.join(d, name), "w") as f:
        json.dump(doc, f)
    return name


def make_world(root, n_requests=10):
    raw = os.path.join(root, "raw")
    os.makedirs(raw)
    seq = 0
    reqs = []
    for i in range(n_requests):
        files = []
        for pos0 in range(0, P, CHUNK):
            seq += 1
            files.append(write_file(raw, 1794000000 + i, seq, "prefill", pos0, CHUNK))
        seq += 1
        files.append(write_file(raw, 1794000000 + i, seq, "decode", P, D))
        reqs.append({"index": i, "id": "r-%02d" % i, "class": "chat" if i < n_requests // 2 else "code",
                     "status": "ok", "files": files})
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump({"requests": reqs}, f)
    return raw, reqs


def near(a, b, tol=1e-9):
    return a is not None and abs(a - b) <= tol


def check_summary(summ, n_train):
    for ph, ntok in (("decode", D), ("prefill", P)):
        s = summ[ph]
        assert s["tokens"] == n_train * ntok, (ph, s["tokens"])
        assert s["k"] == 8
        for row in s["per_slot"]:
            assert row["rows"] == n_train * ntok, row
            assert (row["n50"], row["n80"], row["n90"], row["n95"]) == (32, 52, 58, 61), row
            assert near(row["effective_experts"], 64.0, 1e-6), row
        assert len(s["loop_reuse"]) == 12
        for lr in s["loop_reuse"]:
            assert 6 <= lr["phys"] <= 17
            assert near(lr["overlap_pass1_pass2"], 5.0) and near(lr["overlap_pass2_pass3"], 5.0)
            assert near(lr["overlap_pass1_pass3"], 5.0)
            assert near(lr["distinct_experts_over_3_passes"], 14.0)
            assert near(lr["pass23_weight_share_on_pass1_experts"], 0.625, 1e-6), lr
            assert lr["tokens"] == n_train * ntok
        want = {"W1": 0.0, "W4": 0.0, "W16": 1.0, "W32": 1.0, "W64": 1.0}
        for key, v in want.items():
            t = s["temporal_reuse"][key]
            assert near(t["overall"], v), (ph, key, t["overall"])
            assert all(near(x, v) for x in t["per_slot"]), (ph, key)
        for row in s["static_placement"]:
            n = row["n_experts"]
            exp = (min(n, 480) * 0.375 + max(n - 480, 0) * 0.125) / 384
            assert near(row["train_coverage"], exp, 1e-9), (ph, n, row["train_coverage"], exp)
            assert near(row["heldout_coverage"], exp, 1e-9), (ph, n, row)
            assert near(row["heldout_oracle_coverage"], exp, 1e-9), (ph, n, row)
            assert near(row["gb"], round(n * 4.48 / 1024, 3), 1e-9)


def run_split(raw, out, seed=20261128, manifest=None, extra=()):
    argv = [raw, out, "--seed", str(seed)] + (["--manifest", manifest] if manifest else []) + list(extra)
    assert S.main(argv) == 0


def keys(out):
    with open(os.path.join(out, "split.json")) as f:
        d = json.load(f)
    return d


def test_known_numbers_and_split():
    with tempfile.TemporaryDirectory() as root:
        raw, reqs = make_world(root)
        man = os.path.join(root, "manifest.json")
        o1, o2 = os.path.join(root, "o1"), os.path.join(root, "o2")
        run_split(raw, o1, manifest=man)
        run_split(raw, o2, manifest=man)
        a, b = keys(o1), keys(o2)
        # stratified: 5 chat + 5 code, 20 percent -> 1 held out per class
        assert len(a["heldout"]) == 2 and len(a["train"]) == 8, a
        assert not set(a["train"]) & set(a["heldout"]) and set(a["train"]) | set(a["heldout"]) == {r["id"] for r in reqs}
        cls = {r["id"]: r["class"] for r in reqs}
        assert sorted(cls[k] for k in a["heldout"]) == ["chat", "code"]
        # reproducible for a fixed seed (split and summary), and files follow the request
        assert a["train"] == b["train"] and a["heldout"] == b["heldout"]
        with open(os.path.join(o1, "summary.json")) as f1, open(os.path.join(o2, "summary.json")) as f2:
            assert f1.read() == f2.read()
        by_id = {r["id"]: r for r in reqs}
        for sub, ks in (("train", a["train"]), ("heldout", a["heldout"])):
            want = sorted(n for k in ks for n in by_id[k]["files"])
            got = sorted(n for n in os.listdir(os.path.join(o1, sub)) if n.startswith("run-"))
            assert want == got, (sub, want, got)
            assert len(got) == 3 * len(ks)
        # a different seed gives a different heldout set for at least one of a few seeds
        seen = {tuple(a["heldout"])}
        for seed in range(1, 12):
            o = os.path.join(root, "s%d" % seed)
            run_split(raw, o, seed=seed, manifest=man)
            h = keys(o)
            assert not set(h["train"]) & set(h["heldout"])
            seen.add(tuple(h["heldout"]))
        assert len(seen) > 1
        with open(os.path.join(o1, "summary.json")) as f:
            summ = json.load(f)
        assert summ["meta"]["train_requests"] == 8 and summ["meta"]["heldout_requests"] == 2
        check_summary(summ, 8)


def test_grouping_without_manifest():
    with tempfile.TemporaryDirectory() as root:
        raw, reqs = make_world(root)
        out = os.path.join(root, "o")
        run_split(raw, out, manifest=os.path.join(root, "none.json"))   # no such manifest: infer from the files
        k = keys(out)
        assert len(k["train"]) + len(k["heldout"]) == 10 and len(k["heldout"]) == 2
        want = {tuple(r["files"]) for r in reqs}
        got = {tuple(v) for v in k["files"].values()}
        assert want == got
        with open(os.path.join(out, "summary.json")) as f:
            check_summary(json.load(f), 8)


def test_pair_files_without_position_in_id():
    # the "-decode" naming of other tools and request ids without -p<pos0>
    with tempfile.TemporaryDirectory() as raw:
        for n in (1, 2):
            write_file(raw, 1794100000, n, "prefill", 0, 40, with_pos=False)
            write_file(raw, 1794100000, n, "decode", 40, 8, suffix="-decode", with_pos=False)
        names = S.list_scrape_files(raw)
        assert names == ["run-1794100000-1.json", "run-1794100000-1-decode.json",
                         "run-1794100000-2.json", "run-1794100000-2-decode.json"], names
        g = S.group_files(raw, names)
        assert [x["files"] for x in g] == [names[:2], names[2:]]
        rows = S.read_request(raw, g[0]["files"])
        assert sorted(rows[0]) == list(range(48)), "decode positions follow the prompt"
        assert rows[0][39][0] == "prefill" and rows[0][40][0] == "decode"


def test_incomplete_manifest_entries_excluded():
    with tempfile.TemporaryDirectory() as root:
        raw, reqs = make_world(root, 6)
        reqs[0]["status"] = "error"
        with open(os.path.join(root, "manifest.json"), "w") as f:
            json.dump({"requests": reqs}, f)
        out = os.path.join(root, "o")
        run_split(raw, out)   # manifest found next to raw/
        k = keys(out)
        assert "r-00" not in k["train"] + k["heldout"] and len(k["train"] + k["heldout"]) == 5
        assert k["excluded"] and k["excluded"][0]["key"] == "r-00"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok  %s" % name)
    print("all split_scrapes tests passed")
