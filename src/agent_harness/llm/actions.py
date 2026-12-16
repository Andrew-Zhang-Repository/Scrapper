"""Action protocol.

Local models measured on this machine do not emit ``tool_calls`` even when the
native ``tools=`` parameter is supplied -- they put JSON in ``content`` instead.
So the harness treats the JSON action protocol as a first-class output format,
not as a fallback: the model is asked for exactly one JSON object per turn, and
``parse_action`` decides what it meant.

Protocol (key presence decides, never a nested ``action`` field):

    {"tool": "navigate", "arguments": {"url": "https://example.com"}}
    {"answer": "The title is Example Domain."}

Everything else is ``Action(kind="invalid")`` and the caller may repair once.
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from agent_harness.llm.types import Action, ChatMessage, ToolSpec

ACTION_PROMPT = """\
You are an agent that works by emitting exactly one JSON object per turn.

To call a tool:
{"tool": "<tool_name>", "arguments": {<arguments>}}

To finish and answer the user:
{"answer": "<your final answer>"}

Rules:
- Output ONE JSON object and nothing else. No prose, no markdown, no code fences.
- The key decides the action: "tool" means act, "answer" means finish.
- Never invent tool names; use only the tools listed below.
- Every argument must match the tool's JSON schema.
"""

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_ANSWER_WORDS = {"final", "answer", "done", "finish", "respond"}
_ARG_KEYS = ("arguments", "args", "parameters", "input")


def protocol_message(tools: Iterable[ToolSpec]) -> str:
    """Render the protocol plus the tool catalogue as a system message."""
    lines = [ACTION_PROMPT, "Tools:"]
    for spec in tools:
        schema = json.dumps(spec.json_schema(), ensure_ascii=True, sort_keys=True)
        lines.append(f"- {spec.name}: {spec.description}\n  schema: {schema}")
    return "\n".join(lines)


def extract_json(text: str) -> dict[str, Any] | None:
    """Find the first JSON object in model output.

    Tolerates the three shapes actually observed: bare JSON, a fenced block, and
    JSON embedded in prose ("Sure! {...}"). Returns None when nothing parses.
    """
    if not text:
        return None

    for candidate in (text, text.strip()):
        parsed = _loads_object(candidate)
        if parsed is not None:
            return parsed

    for block in _FENCE.findall(text):
        parsed = _loads_object(block)
        if parsed is not None:
            return parsed

    # Balanced-brace scan: walk the text tracking string state so braces inside
    # strings do not end the object early.
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    parsed = _loads_object(text[start : i + 1])
                    if parsed is not None:
                        return parsed
                    break
        start = text.find("{", start + 1)

    return None


def _loads_object(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _args_from(payload: dict[str, Any]) -> dict[str, Any]:
    for key in _ARG_KEYS:
        candidate = payload.get(key)
        if isinstance(candidate, dict):
            return candidate
    return {}


def parse_action(text: str, tools: Iterable[str] | None = None) -> Action:
    """Turn one model turn into an Action.

    ``tools`` is the set of known tool names. Unknown names are reported as
    invalid rather than executed, which keeps a hallucinated tool from burning a
    turn in the loop.
    """
    known = set(tools or ())
    payload = extract_json(text)

    if payload is None:
        return Action(
            kind="invalid",
            error=f"no JSON object found in model output ({len(text or '')} chars)",
        )

    # "tool" is present -> act. Checked first so a model that emits both keys
    # still gets to run its tool, which is the safer failure mode.
    if "tool" in payload:
        name = payload["tool"]
        if not isinstance(name, str) or not name:
            return Action(kind="invalid", error=f"'tool' must be a string, got {name!r}")
        args = _args_from(payload)
        if known and name not in known:
            return Action(
                kind="invalid",
                error=f"unknown tool {name!r}; known: {', '.join(sorted(known)) or '(none)'}",
            )
        return Action(kind="tool", tool=name, args=args)

    if "answer" in payload:
        answer = payload["answer"]
        if isinstance(answer, (dict, list)):
            answer = json.dumps(answer, ensure_ascii=False)
        return Action(kind="final", answer="" if answer is None else str(answer))

    # Measured drift: qwen2.5-coder emits {"action": "navigate", ...} instead of
    # {"tool": "navigate", ...}. Recover it instead of failing the turn.
    drift = payload.get("action")
    if isinstance(drift, str):
        name = drift.strip()
        if name in known:
            args = _args_from(payload)
            if not args:
                # Drift often inlines arguments: {"action": "navigate", "url": ...}
                args = {k: v for k, v in payload.items() if k != "action"}
            return Action(kind="tool", tool=name, args=args)
        if name.lower() in _ANSWER_WORDS:
            for key in ("answer", "content", "text", "response", "message"):
                if isinstance(payload.get(key), str):
                    return Action(kind="final", answer=payload[key])
            return Action(kind="invalid", error="action 'answer' carried no answer text")

    return Action(
        kind="invalid",
        error=f"unrecognised action keys {sorted(payload)}; expected 'tool' or 'answer'",
    )


def repair_message(error: str, tools: Iterable[ToolSpec]) -> ChatMessage:
    """The single corrective turn allowed after an invalid action."""
    names = ", ".join(spec.name for spec in tools) or "(none)"
    return ChatMessage(
        role="user",
        content=(
            f"[protocol_error] {error}\n"
            f"Reply with exactly one JSON object. Use a tool from: {names}. "
            'Shape: {"tool": "<name>", "arguments": {...}} or {"answer": "<text>"}. '
            "No prose, no code fences."
        ),
    )
