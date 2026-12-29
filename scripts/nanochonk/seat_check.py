#!/usr/bin/env python3
"""seat_check.py BASE MODEL [LONG_TEXT_FILE]: the checks of a Nano Chonk seat through the door its callers use.
BASE is the chat endpoint's base, e.g. http://10.44.0.14:13305/api/v1 (a Lemonade server) or http://HOST:PORT/v1 (the engine).
1. a tool conversation of two turns (the weather is made up by this script), 2. a short streamed answer,
3. with a file: its text as one user message and a short answer, asked twice (the second time the read prompt must be kept).
Every line gives the server's own timings. (The first two are session 8340eb59's tool_check.py with a model name.)"""
import json, sys, time, urllib.request

base, model = sys.argv[1].rstrip("/"), sys.argv[2]
tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]

def post(b):
    b = dict(b, model=model)
    return urllib.request.urlopen(urllib.request.Request(f"{base}/chat/completions", json.dumps(b).encode(), {"content-type": "application/json"}), timeout=3600)

def ask(msgs, max_tokens=300, **more):
    t = time.time()
    r = json.load(post(dict({"messages": msgs, "max_tokens": max_tokens, "temperature": 0}, **more)))
    c, tm, u = r["choices"][0], r.get("timings", {}), r.get("usage", {})
    kept = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    print("  ", json.dumps(c["message"], ensure_ascii=False)[:300])
    print("   prompt %s tokens (%s kept), wrote %s; wall %.1f s; read %.1f tok/s, wrote %.1f tok/s" % (u.get("prompt_tokens"), kept, u.get("completion_tokens"), time.time() - t, tm.get("prompt_per_second", 0), tm.get("predicted_per_second", 0)), flush=True)
    return c["message"]

print("1. tool conversation")
msgs = [{"role": "user", "content": "Is it warmer than zero degrees in Bergen right now? Use the tool, then answer yes or no with the temperature."}]
m = ask(msgs, tools=tools)
if m.get("tool_calls"):
    msgs += [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"], "content": "{\"temp_c\": 4, \"sky\": \"rain\"}"}]
    ask(msgs, tools=tools)
print("2. streamed")
t, text, fin = time.time(), "", None
for line in post({"messages": [{"role": "user", "content": "What is 12 times 12? Answer with the number only."}], "max_tokens": 20, "temperature": 0, "stream": True}):
    line = line.decode().strip()
    if line.startswith("data: ") and line != "data: [DONE]":
        d = json.loads(line[6:])
        if d.get("choices"):
            text += d["choices"][0]["delta"].get("content") or ""
            fin = d["choices"][0].get("finish_reason") or fin
print("  ", repr(text), fin, "%.1f s" % (time.time() - t))
if len(sys.argv) > 3:
    print("3. a long text, twice")
    long = [{"role": "user", "content": open(sys.argv[3]).read() + "\n\nName the three most important points of this text in one sentence each."}]
    ask(long, 96)
    ask(long, 96)
