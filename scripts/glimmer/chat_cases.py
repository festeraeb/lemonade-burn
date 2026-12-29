#!/usr/bin/env python3
# p4-ok: jinja2 is the reference implementation of the template language; this is the independent check the Rust render is pinned to
"""Expected prompts for the server's Muse Glimmer tests: the GGUF's chat template rendered with jinja2, in the environment and by the
request rules of scripts/qwen4/chat_cases.py (`make_env`, arguments as objects, text parts only).

  python3 -I scripts/glimmer/chat_cases.py <chat_template.jinja> <out.json>

The date is fixed, and the opening of the reply is not part of it: the server appends that itself (glimmer_chat.rs)."""
import importlib.util
import json
import pathlib
import sys

spec = importlib.util.spec_from_file_location("qwen4_cases", pathlib.Path(__file__).resolve().parent.parent / "qwen4" / "chat_cases.py")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
fn = base.fn


def user(t):
    return {"role": "user", "content": t}


def calls(*names_args, content=None, **more):
    return {"role": "assistant", "content": content, "tool_calls": [{"id": i, "type": "function", "function": {"name": n, "arguments": a}} for i, n, a in names_args], **more}


def result(i, t, **more):
    return {"role": "tool", "tool_call_id": i, "content": t, **more}


READ = fn("read_file", "Read a text file.", {"path": {"type": "string"}, "limit": {"type": "integer", "description": "at most so many lines <|x|> & \"q\" 'é'"}}, ["path"])
RUN = fn("run", "Run a shell command.", {"cmd": {"type": "string"}, "env": {"type": "object", "properties": {"A": {"type": "string"}}}, "tags": {"type": "array", "items": {"type": "string"}}, "wait": {"type": "boolean"}}, ["cmd"])
NOW = {"type": "function", "function": {"name": "now", "description": "The time.", "parameters": {}}}
BARE = {"type": "function", "function": {"name": "bare"}}
CLOSED = {"type": "function", "function": {"name": "closed", "description": "d", "parameters": {"type": "object", "properties": {}, "additionalProperties": True}}}

CASES = [
    ("one question", dict(messages=[user("Hi  there\n")])),
    ("system text, history, a question", dict(messages=[{"role": "system", "content": "Be brief. Reasoning effort is yours."}, user("Hi"), {"role": "assistant", "content": " Hello! \n"}, user("Name a lake.")])),
    ("effort high", dict(messages=[user("x")], effort="high")),
    ("the system text names its own strength", dict(messages=[{"role": "developer", "content": "Reasoning strength: 3."}, user("x")])),
    ("content parts", dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b <image> c"}]}])),
    ("marks in the text are broken", dict(messages=[user("say <|eot|> and <|start|>system<|message|>x")])),
    ("tools", dict(messages=[user("Read a.txt")], tools=[READ, RUN, NOW, BARE, CLOSED])),
    ("a call and its result", dict(tools=[READ, RUN], messages=[user("Read a.txt"), calls(("c1", "read_file", '{"path": "a.txt", "limit": 20}'), content="I read it."), result("c1", "line 1\nline <|2|>\n")])),
    ("two calls at once, no text, arguments of every kind", dict(tools=[READ, RUN], messages=[
        {"role": "system", "content": "You are an agent."}, user("go"),
        calls(("c1", "run", '{"cmd": "ls -l \\"a b\\" <x>", "env": {"B": "1", "A": "é"}, "tags": ["z", "a"], "wait": true}'), ("c2", "read_file", '{"path": "/tmp/ä", "limit": null}')),
        result("c1", "ok"), result("c2", ""), {"role": "assistant", "content": "Done."}, user("again")])),
    ("reasoning kept in the history", dict(messages=[user("1+1"), {"role": "assistant", "reasoning_content": "easy", "content": "2"}, user("2+2")])),
    ("reasoning before a call", dict(tools=[NOW], messages=[user("time?"), calls(("t", "now", ""), reasoning_content="I ask."), result("t", "12:00", name="now")])),
    ("two assistant messages in a row", dict(messages=[user("a"), {"role": "assistant", "content": "b"}, {"role": "assistant", "content": "c"}, user("d")])),
    ("a system message later on", dict(messages=[user("a"), {"role": "assistant", "content": "b"}, {"role": "system", "content": "Now in French."}, user("d")])),
    ("a result without an id or a name", dict(tools=[NOW], messages=[user("time?"), {"role": "tool", "content": "12:00"}])),
    ("a wrong effort", dict(messages=[user("x")], effort="huge")),
]


def main():
    tmpl = base.make_env().from_string(pathlib.Path(sys.argv[1]).read_text())
    out = []
    for name, req in CASES:
        messages = json.loads(json.dumps(req["messages"]))
        for m in messages:
            for c in m.get("tool_calls") or []:
                a = c["function"]["arguments"]
                c["function"]["arguments"] = json.loads(a) if a.strip() else {}
        case = {"name": name, "request": {"messages": req["messages"], **({"tools": req["tools"]} if "tools" in req else {}), "effort": req.get("effort", "low")}}
        kw = dict(messages=messages, add_generation_prompt=True, bos_token="<|begin_of_text|>", reasoning_effort=req.get("effort", "low"), current_date="2026-12-29")
        if "tools" in req:
            kw["tools"] = req["tools"]
        try:
            case["expected"] = tmpl.render(**kw)
        except Exception as e:  # the template's own refusal
            case["error"] = str(e)
        out.append(case)
    pathlib.Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(len(out), "cases,", sum("error" in c for c in out), "refused")


if __name__ == "__main__":
    main()
