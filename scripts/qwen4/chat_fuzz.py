#!/usr/bin/env python3
# p4-ok: jinja2 is the reference implementation of the template language; random requests for the same independent check as chat_cases.py
"""Random chat requests with the prompt jinja2 writes for them (or the template's refusal), in the form of chat_cases.py:

  chat_fuzz.py <chat_template.jinja> <out.json> <seed> <n> [ctl]

for `LB_CHAT_CASES=<out.json> cargo test --release -p lb-server --features qwen4 extra_cases`. The requests mix system, user,
assistant and tool turns, tool calls with arguments as JSON strings or objects, results in any order, tools in several shapes,
and values made of awkward text (quotes, newlines, tag text, non-ASCII, white space of many kinds) and numbers (integers up to
2^64 - 1, floats of every size). `ctl` adds the separators U+001C to U+001F and U+0085. Run with `python3 -I`.
"""
import importlib.util
import json
import os
import random
import sys

import jinja2

sys.dont_write_bytecode = True  # no __pycache__ beside the scripts
spec = importlib.util.spec_from_file_location("chat_cases", os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat_cases.py"))
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
tmpl = cc.make_env().from_string(open(sys.argv[1], encoding="utf-8", newline="").read())
rnd = random.Random(int(sys.argv[3]))
WS = sys.argv[5] if len(sys.argv) > 5 else "plain"

FRAG = ["a", "Oslo", " ", "  ", "\n", "\n\n", "\t", "\r\n", "\"", "'", "\\", "\\n", "<", ">", "&", "</parameter>", "<tool_call>", "</think>", "{{ x }}", "{% if %}", "{#", "é", "ß", "温度", "\U0001F600", "\u00a0", "\u2028", "\u3000", "\u200b", "\x7f", "\x01", "\x0b", "\x0c", "0", "12", "-3.5", "true", "null", "[1]", "{\"a\": 1}", "x" * 40, "/srv/a b/c.txt", "=", "<function=f>", "</function>"]
if WS == "ctl":
    FRAG += ["\x1c", "\x1d", "\x1e", "\x1f", "\x85"]

def text(lo=0, hi=6):
    return "".join(rnd.choice(FRAG) for _ in range(rnd.randint(lo, hi)))

def number():
    k = rnd.randint(0, 9)
    if k == 0: return rnd.randint(-10, 10)
    if k == 1: return rnd.choice([2**31, -2**63, 2**63 - 1, 2**64 - 1, 10**15, 10**16, 123456789012345678])
    if k == 2: return rnd.choice([0.0, -0.0, 1.0, -1.0, 0.1, 0.5, 1e15, 1e16, 1e17, 1e-4, 1e-5, 1.5e-7, 1e22, 1e23, 5e-324, 1.7976931348623157e308, 9007199254740993.0, 0.1 + 0.2, 123456789.123456789, 1e100, 2.5e-10, 100.0, 1e21])
    if k == 3: return float(rnd.randint(-10**6, 10**6))
    if k == 4: return rnd.uniform(-1, 1) * 10 ** rnd.randint(-30, 30)
    if k == 5: return rnd.random()
    if k == 6: return rnd.getrandbits(53) / 2.0 ** rnd.randint(0, 80)
    if k == 7: return float(rnd.getrandbits(60))
    return round(rnd.uniform(-1000, 1000), rnd.randint(0, 6))

def value(depth=0):
    k = rnd.randint(0, 9 if depth < 3 else 5)
    if k <= 1: return text()
    if k == 2: return number()
    if k == 3: return rnd.choice([True, False, None])
    if k == 4: return number()
    if k == 5: return text(0, 2)
    if k <= 7: return [value(depth + 1) for _ in range(rnd.randint(0, 3))]
    return {key(): value(depth + 1) for _ in range(rnd.randint(0, 3))}

def key():
    return rnd.choice(["a", "b", "city", "path", "n", "é", "x y", "k\"q", "z", "type", "0", ""]) + rnd.choice(["", "", "1", "_x"])

def schema(depth=0):
    s = {}
    for k in rnd.sample(["type", "description", "enum", "minimum", "maximum", "default", "items", "properties", "required", "title"], rnd.randint(1, 5)):
        if k == "type": s[k] = rnd.choice(["string", "integer", "number", "boolean", "object", "array", ["string", "null"]])
        elif k in ("description", "title"): s[k] = text(0, 5)
        elif k == "enum": s[k] = [value(3) for _ in range(rnd.randint(1, 3))]
        elif k in ("minimum", "maximum"): s[k] = number()
        elif k == "default": s[k] = value(2)
        elif k == "items" and depth < 2: s[k] = schema(depth + 1)
        elif k == "properties" and depth < 2: s[k] = {key(): schema(depth + 1) for _ in range(rnd.randint(0, 3))}
        elif k == "required": s[k] = [key() for _ in range(rnd.randint(0, 2))]
    return s

def tool(i):
    f = {}
    for k in rnd.sample(["name", "description", "parameters", "strict"], rnd.randint(1, 4)) + ["name"]:
        if k == "name": f["name"] = rnd.choice(["get_weather", "find", "f", "do-it", "ns.tool"]) + str(i)
        elif k == "description": f[k] = text(0, 8)
        elif k == "parameters": f[k] = {"type": "object", "properties": {key(): schema() for _ in range(rnd.randint(0, 4))}}
        elif k == "strict": f[k] = rnd.choice([True, False])
    shape = rnd.randint(0, 9)
    if shape == 0: return f
    if shape == 1: return {"function": f}
    if shape == 2: return {"function": f, "type": "function"}
    return {"type": "function", "function": f}

def content():
    k = rnd.randint(0, 11)
    if k <= 6: return text(0, 8)
    if k == 7: return [rnd.choice([{"type": "text", "text": text(0, 4)}, text(0, 3), {"type": "text"}, {"type": "text", "text": None}, {"type": "image_url", "image_url": {"url": "x"}}]) for _ in range(rnd.randint(0, 3))]
    if k == 8: return None
    if k == 9: return ""
    if k == 10: return rnd.choice([{"a": value(2)}, number(), True])
    return " \n" + text(1, 4) + "\n "

def request(i):
    msgs = []
    if rnd.random() < 0.4: msgs.append({"role": rnd.choice(["system", "developer"]), "content": content()})
    names = ["get_weather0", "find1", "f2", "other"]
    cid = 0
    for _ in range(rnd.randint(1, 4)):
        msgs.append({"role": "user", "content": content()})
        if rnd.random() < 0.75:
            a = {"role": "assistant"}
            if rnd.random() < 0.8: a["content"] = content() if rnd.random() < 0.8 else ""
            if rnd.random() < 0.4: a[rnd.choice(["reasoning_content", "reasoning"])] = rnd.choice([text(0, 6), " " + text(0, 3) + "\n", None, [{"type": "text", "text": text(0, 3)}, text(0, 2)], ""])
            ids = []
            if rnd.random() < 0.7:
                calls = []
                for _ in range(rnd.randint(0, 3)):
                    cid += 1
                    the_id = rnd.choice([f"call_{cid}", f"c{cid}", cid, None, f"call_{cid}"])
                    args = {key(): value(1) for _ in range(rnd.randint(0, 4))}
                    form = rnd.randint(0, 5)
                    if form == 0: argv = args
                    elif form == 1: argv = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
                    elif form == 2: argv = json.dumps(args, ensure_ascii=True, indent=1)
                    elif form == 3 and not args: argv = rnd.choice(["", " ", "{}"])
                    else: argv = json.dumps(args, ensure_ascii=False)
                    c = {"type": "function", "function": {"name": rnd.choice(names), "arguments": argv}}
                    if rnd.random() < 0.9: c["id"] = the_id
                    if rnd.random() < 0.1: c = {"name": rnd.choice(names), "arguments": args, "id": the_id}
                    calls.append(c)
                    ids.append(the_id)
                a["tool_calls"] = calls if calls or rnd.random() < 0.5 else None
                if "content" not in a and rnd.random() < 0.5: a["content"] = None
            if rnd.random() < 0.5:
                a = dict(rnd.sample(list(a.items()), len(a)))  # key order must not matter
            msgs.append(a)
            results = []
            for the_id in ids:
                if rnd.random() < 0.9:
                    t = {"role": "tool", "content": rnd.choice([text(0, 6), json.dumps(value(1), ensure_ascii=False), [{"type": "text", "text": text(0, 3)}], ""])}
                    r = rnd.random()
                    if r < 0.8: t["tool_call_id"] = the_id if not isinstance(the_id, int) or rnd.random() < 0.5 else str(the_id)
                    elif r < 0.9: t["tool_call_id"] = "nope"
                    elif r < 0.95: t["tool_call_id"] = None
                    results.append(t)
            if rnd.random() < 0.2 and results: results.append(dict(rnd.choice(results)))
            rnd.shuffle(results)
            msgs.extend(results)
    if rnd.random() < 0.03: msgs.append({"role": rnd.choice(["narrator", "function", "User"]), "content": "x"})
    req = {"messages": msgs}
    if rnd.random() < 0.8: req["tools"] = [tool(j) for j in range(rnd.randint(0, 3))]
    req["enable_thinking"] = rnd.random() < 0.5
    if rnd.random() < 0.15: req["tool_choice"] = rnd.choice(["none", "auto"])
    return {"name": f"fuzz{sys.argv[3]}_{i}", "request": req}

out, refused = [], 0
for i in range(int(sys.argv[4])):
    c = request(i)
    try:
        c["expected"] = cc.prompt_of(tmpl, c["request"])
    except jinja2.exceptions.TemplateError as e:
        c["error"] = str(e); refused += 1
    out.append(c)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
print(len(out), "cases,", refused, "refused by the template")
