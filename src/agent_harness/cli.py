"""CLI entry point.

M1 surface only: ``dump-config``, ``ping``, ``chat``. ``doctor`` and ``models``
arrive with the registry in M1.5.

The tools below are the M1 protocol fixtures: they exist so ``chat`` can prove
that the model, the action parser and the router agree on one shape. They do not
execute anything -- real tool execution lands in M5.
"""

from __future__ import annotations

import argparse
import json
import sys

from pydantic import BaseModel, Field, SecretStr

from agent_harness.config import Settings, settings
from agent_harness.llm import router
from agent_harness.llm.actions import parse_action, repair_message
from agent_harness.llm.types import Action, ChatMessage, ChatResult, FatalError, ToolSpec

SYSTEM_PROMPT = (
    "You are a web-scraping agent. You inspect pages by calling tools, then answer "
    "from what you actually saw. Never guess page content."
)


class NavigateArgs(BaseModel):
    url: str = Field(description="Absolute URL to open, including the scheme.")


class ReadPageArgs(BaseModel):
    selector: str = Field(default="body", description="CSS selector to read text from.")


DEMO_TOOLS = [
    ToolSpec(
        name="navigate",
        description="Open a URL in the browser and wait for the page to load.",
        args_model=NavigateArgs,
    ),
    ToolSpec(
        name="read_page",
        description="Return the visible text of elements matching a CSS selector.",
        args_model=ReadPageArgs,
    ),
]
TOOL_NAMES = [spec.name for spec in DEMO_TOOLS]


def _out(line: str = "") -> None:
    print(line, flush=True)


def _describe(result: ChatResult, spec: str) -> None:
    _out(f"model    {spec}")
    _out(f"latency  {result.latency_ms} ms")
    _out(
        "usage    "
        f"prompt={result.usage.prompt_tokens} completion={result.usage.completion_tokens}"
    )
    raw = " ".join((result.text or "").split())
    if raw:
        _out(f"raw      {raw[:300]}")


# --------------------------------------------------------------------- commands


def cmd_dump_config(_: argparse.Namespace) -> int:
    _out(f"db       {settings.safe_dsn}")
    for name, value in Settings.model_fields.items():
        if name.startswith("db_") or name == "providers":
            continue
        current = getattr(settings, name)
        if isinstance(current, SecretStr):
            current = "***"
        _out(f"{name:<24} {current}")

    _out("providers")
    for name, provider in settings.providers.items():
        data = provider.model_dump()
        data["base_url"] = provider.base_url
        _out(f"  {name:<12} {json.dumps(data, sort_keys=True)}")
    return 0


def cmd_ping(_: argparse.Namespace) -> int:
    failures = 0
    for role in ("primary", "summary"):
        try:
            spec = router.role_spec(role)
        except FatalError as exc:
            _out(f"{role:<8} skipped: {exc}")
            failures += 1
            continue
        _out(f"--- {role} ---")
        try:
            result = router.chat(
                spec,
                [
                    ChatMessage(role="system", content="You are a terse test harness."),
                    ChatMessage(role="user", content="Reply with the single word: OK"),
                ],
                max_tokens=24,
            )
        except Exception as exc:  # noqa: BLE001 - reported, not raised, so both roles run
            _out(f"{role:<8} FAILED {type(exc).__name__}: {exc}")
            failures += 1
            continue
        _describe(result, spec)
        if result.usage.total_tokens == 0:
            _out("warning  provider reported zero tokens")
            failures += 1
    return 1 if failures else 0


def _run_chat(spec: str, text: str) -> Action:
    messages = [
        ChatMessage(role="system", content=SYSTEM_PROMPT),
        ChatMessage(role="user", content=text),
    ]
    outcome = router.chat(spec, messages, tools=DEMO_TOOLS, json_mode=True)
    _describe(outcome, spec)
    action = parse_action(outcome.text, TOOL_NAMES)

    if action.kind == "invalid":
        # Exactly one repair attempt, as specified. A second failure is reported
        # rather than retried so a broken model cannot spin the loop.
        _out(f"repair   {action.error}")
        messages = [
            *messages,
            ChatMessage(role="assistant", content=outcome.text),
            repair_message(action.error or "invalid action", DEMO_TOOLS),
        ]
        outcome = router.chat(spec, messages, tools=DEMO_TOOLS, json_mode=True)
        _describe(outcome, spec)
        action = parse_action(outcome.text, TOOL_NAMES)

    _out(f"kind={action.kind}")
    if action.kind == "tool":
        _out(f"tool={action.tool} args={action.args}")
    elif action.kind == "final":
        _out(f"answer={action.answer}")
    else:
        _out(f"error={action.error}")
    return action


def cmd_chat(args: argparse.Namespace) -> int:
    try:
        spec = args.model or router.role_spec(args.role)
        action = _run_chat(spec, " ".join(args.text).strip())
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        _out(f"FAILED {type(exc).__name__}: {exc}")
        return 1
    return 0 if action.kind != "invalid" else 1


# ----------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness",
        description="Agentic harness with working, procedural, semantic and episodic memory.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dump = sub.add_parser("dump-config", help="Print effective settings (secrets masked).")
    dump.set_defaults(func=cmd_dump_config)

    ping = sub.add_parser("ping", help="Call every configured role once.")
    ping.set_defaults(func=cmd_ping)

    chat = sub.add_parser("chat", help="One agent turn through the action protocol.")
    chat.add_argument("text", nargs="+", help="The user message.")
    chat.add_argument("--role", default="primary", help="Role to use (default: primary).")
    chat.add_argument("--model", default=None, help="Override with provider:model.")
    chat.set_defaults(func=cmd_chat)

    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass

    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args) or 0)
    finally:
        router.close_all()


if __name__ == "__main__":
    raise SystemExit(main())
