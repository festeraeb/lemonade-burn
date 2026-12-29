#!/usr/bin/env python3
"""long_check.py HOST_A HOST_B FILE [max_tokens] [nobos-b]: the same text to two servers' /v1/completions at temperature 0,
their continuations side by side, how far they agree, and each server's own timings.
For a prompt longer than the indexer's 2,048 cells: A = our engine, B = a llama.cpp server with the same file.
`nobos-b`: B gets the text without a leading "<s>" (llama.cpp puts the begin token in front by itself; ours reads it from the text).
Compare the two prompt token counts: they must be equal for the comparison to mean anything."""
import json, sys, time, urllib.request

def ask(host, text, n):
    body = {"prompt": text, "max_tokens": n, "temperature": 0, "stream": False}
    t = time.time()
    req = urllib.request.Request(f"http://{host}/v1/completions", json.dumps(body).encode(), {"content-type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    tm = r.get("timings", {})
    return r["choices"][0].get("text", ""), r.get("usage", {}), time.time() - t, tm.get("prompt_per_second", 0), tm.get("predicted_per_second", 0)

a, b, path = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 48
text = open(path).read()
out = []
nobos = len(sys.argv) > 5 and sys.argv[5] == "nobos-b"
for host in (a, b):
    txt, usage, wall, rd, wr = ask(host, text[3:] if nobos and host == b and text.startswith("<s>") else text, n)
    out.append(txt)
    print(f"{host}: prompt {usage.get('prompt_tokens')} tokens, wrote {usage.get('completion_tokens')}; wall {wall:.1f} s, read {rd:.1f} tok/s, write {wr:.1f} tok/s")
    print("   ", repr(txt))
same = 0
while same < min(len(out[0]), len(out[1])) and out[0][same] == out[1][same]:
    same += 1
print(f"agree on the first {same} of {len(out[0])} / {len(out[1])} characters" + ("" if same < max(len(out[0]), len(out[1])) else ": THE SAME TEXT"))
