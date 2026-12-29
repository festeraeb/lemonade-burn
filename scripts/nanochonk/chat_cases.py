#!/usr/bin/env python3
# p4-ok: jinja2 is the reference implementation of the template language; this is the independent check the Rust render is pinned to
"""Expected prompts for the server's chat tests with the NemoChonk-Nano (Mistral v15) template, rendered with jinja2.

  chat_cases.py <chat_template.jinja> <out.json>

The requests are those of `scripts/qwen4/chat_cases.py` (same shapes: tools, calls, results, argument types) plus a few of this family. What the
server does around the template, written here a second time on purpose:
  * arguments sent as a string stay a string (the template writes a string as it is)
  * content parts that are not text are left out; the role "developer" is read as "system"
  * `tool_choice: "none"`: the tools are not written; "required": the prompt goes on with `[TOOL_CALLS]`; a named function: `[TOOL_CALLS]NAME[ARGS]`
  * thinking off: the prompt goes on with `[THINK][/THINK]`
  * `reasoning_effort` low, high or max is handed to the template
Run with `python3 -I`. Needs jinja2 (>= 3).
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "qwen4"))
import chat_cases as base  # noqa: E402

import jinja2  # noqa: E402

BOS, EOS = "<s>", "</s>"


def prompt_of(tmpl, req):
    messages = json.loads(json.dumps(req["messages"]))
    for m in messages:
        if m["role"] == "developer":
            m["role"] = "system"
        if isinstance(m.get("content"), list):
            m["content"] = [p for p in m["content"] if isinstance(p, str) or p.get("type") == "text"]
    choice = req.get("tool_choice", "auto")
    tools = req.get("tools") or None
    if choice == "none":
        tools = None
    kw = dict(messages=messages, add_generation_prompt=True, bos_token=BOS, eos_token=EOS)
    if tools is not None:
        kw["tools"] = tools
    if req.get("reasoning_effort") in ("low", "high", "max"):
        kw["reasoning_effort"] = req["reasoning_effort"]
    text = tmpl.render(**kw)
    if not req["enable_thinking"]:
        text += "[THINK][/THINK]"
    if tools is not None and choice == "required":
        text += "[TOOL_CALLS]"
    elif tools is not None and isinstance(choice, dict):
        text += "[TOOL_CALLS]" + choice["function"]["name"] + "[ARGS]"
    return text


# the template knows system, user, assistant and tool; a bare function has no `function` member; a string inside a content list has no type
CASES = [c for c in base.CASES if c["name"] not in ("bare_function_tool", "media_parts_left_out")]


def case(name, messages, tools=None, think=False, **extra):
    req = {"messages": messages, **({"tools": tools} if tools is not None else {}), "enable_thinking": think, **extra}
    CASES.append({"name": name, "request": req})


for effort in ("low", "high", "max"):
    case("effort_" + effort, [base.user("Name a lake.")], think=True, reasoning_effort=effort)
case("spaces_at_the_end_of_an_answer", [base.user("Hi"), {"role": "assistant", "content": "Hello!  \n  "}, base.user("Bye ")])
case("two_user_messages", [base.user("One."), base.user("Two."), {"role": "assistant", "content": "Both read."}, base.user("Three.")])
case(
    "answer_then_call_then_answer",
    [
        base.user("Weather in Oslo?"),
        {"role": "assistant", "content": "I will look.", "tool_calls": [base.call("a1", "get_weather", '{"city":"Oslo","day":"2026-12-24"}')]},
        {"role": "tool", "tool_call_id": "a1", "content": '{"temp_c": -6}'},
        {"role": "assistant", "content": "It is -6 degrees."},
        base.user("And in Lima?"),
    ],
    [base.WEATHER],
)
case(
    "media_parts",
    [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "What is in the picture?"}]}],
)


def main():
    tmpl = base.make_env().from_string(open(sys.argv[1], encoding="utf-8", newline="").read())
    names = set()
    for c in CASES:
        assert c["name"] not in names, c["name"]
        names.add(c["name"])
        try:
            c["expected"] = prompt_of(tmpl, c["request"])
        except jinja2.exceptions.TemplateError as e:
            c["error"] = str(e)
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        json.dump(CASES, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(CASES)} cases written to {sys.argv[2]} ({sum('error' in c for c in CASES)} refused by the template)")


if __name__ == "__main__":
    main()
