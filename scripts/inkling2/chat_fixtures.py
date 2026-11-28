#!/usr/bin/env python3
"""Render the Inkling-2-Mini HF chat_template.jinja the way transformers does (sandboxed jinja2, trim_blocks,
lstrip_blocks, HF's tojson, raise_exception, strftime_now, pass-through {% generation %} tag).

  chat_fixtures.py fixtures <chat_template.jinja> <fixtures_dir>
      writes chat_1.txt .. chat_5.txt and chat_cases.json (exact inputs per fixture) into <fixtures_dir>
  chat_fixtures.py render-prompts <chat_template.jinja> <prompts.txt> <outdir>
      renders each line of prompts.txt as ONE user message (default reasoning effort, add_generation_prompt=true)
      into <outdir>/1.txt .. N.txt (raw text, no trailing newline added; input of run_ref.sh)

Files are written as UTF-8 with no newline translation. Needs jinja2 (>= 3).
"""
import datetime
import json
import os
import sys

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


class GenerationExt(Extension):
    """{% generation %}...{% endgeneration %}: HF uses it to track assistant spans; rendering is a pass-through."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_pass", []), [], [], body).set_lineno(lineno)

    def _pass(self, caller):
        return caller()


def make_env():
    def raise_exception(msg):
        raise jinja2.exceptions.TemplateError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def strftime_now(fmt):
        return datetime.datetime.now().strftime(fmt)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[GenerationExt, "jinja2.ext.loopcontrols"])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = strftime_now
    return env


def render(tmpl, messages, tools=None, reasoning_effort=None, add_generation_prompt=False):
    kw = dict(messages=messages, add_generation_prompt=add_generation_prompt, bos_token="", eos_token="")
    if tools is not None:
        kw["tools"] = tools
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    return tmpl.render(**kw)


WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

CASES = [
    {   # 1: system + user (effort line is emitted after the system message, before the first non-system message)
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "What is the capital of France?"},
        ],
        "tools": None, "reasoning_effort": None, "add_generation_prompt": False,
    },
    {   # 2: user only, default reasoning effort
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
        "tools": None, "reasoning_effort": None, "add_generation_prompt": False,
    },
    {   # 3: assistant turn with thinking, string effort "low" (-> 0.2)
        "messages": [
            {"role": "user", "content": "Is 91 prime?"},
            {"role": "assistant", "reasoning_content": "91 = 7 * 13, so it is not prime.",
             "content": "No, 91 is not prime: 91 = 7 x 13."},
            {"role": "user", "content": "Thanks. What about 97?"},
        ],
        "tools": None, "reasoning_effort": "low", "add_generation_prompt": False,
    },
    {   # 4: tool declaration + assistant tool call (non-ASCII, nested, unsorted args) + tool result (name via tool_call_id) + final answer
        "messages": [
            {"role": "user", "content": "What's the weather in Z\u00fcrich?"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"id": "call_1", "type": "function",
                             "function": {"name": "get_weather",
                                          "arguments": {"unit": "celsius", "city": "Z\u00fcrich",
                                                        "days": 3, "opts": {"verbose": True, "tags": ["a", "b"]}}}}]},
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 18, \"sky\": \"clear\"}"},
            {"role": "assistant", "content": "It is 18 degrees and clear in Z\u00fcrich."},
        ],
        "tools": [WEATHER_TOOL], "reasoning_effort": None, "add_generation_prompt": False,
    },
    {   # 5: same conversation as 2 with add_generation_prompt=true (the template ignores the flag)
        "messages": [{"role": "user", "content": "Hello, how are you?"}],
        "tools": None, "reasoning_effort": None, "add_generation_prompt": True,
    },
]


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    mode, tpath = sys.argv[1], sys.argv[2]
    tmpl = make_env().from_string(open(tpath, encoding="utf-8").read())
    if mode == "fixtures":
        out = sys.argv[3]
        os.makedirs(out, exist_ok=True)
        cases = []
        for i, c in enumerate(CASES, 1):
            text = render(tmpl, c["messages"], c["tools"], c["reasoning_effort"], c["add_generation_prompt"])
            write(os.path.join(out, "chat_%d.txt" % i), text)
            cases.append(dict(id="chat_%d" % i, file="chat_%d.txt" % i, **c))
        with open(os.path.join(out, "chat_cases.json"), "w", encoding="utf-8", newline="\n") as f:
            json.dump(cases, f, indent=2, ensure_ascii=False)
            f.write("\n")
    elif mode == "render-prompts":
        prompts, out = sys.argv[3], sys.argv[4]
        os.makedirs(out, exist_ok=True)
        with open(prompts, encoding="utf-8", newline="") as f:
            lines = [l.rstrip("\r\n") for l in f if l.strip()]
        for i, p in enumerate(lines, 1):
            write(os.path.join(out, "%d.txt" % i),
                  render(tmpl, [{"role": "user", "content": p}], add_generation_prompt=True))
        print("rendered %d prompts into %s" % (len(lines), out))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
