"""Model router.

M1 scope: resolve ``provider:model`` strings, build a client per provider, and
expose the configured roles. Fallback chains, capability catalog and profiles
arrive in M1.5 -- this file is written so they slot in without changing callers.
"""

from __future__ import annotations

from typing import Iterable

from agent_harness.config import settings
from agent_harness.llm.ollama import OllamaClient
from agent_harness.llm.types import (
    ChatClient,
    ChatMessage,
    ChatRequest,
    ChatResult,
    FatalError,
    ToolSpec,
    UnknownProvider,
)

# Role name -> Settings attribute holding the ``provider:model`` string.
ROLE_FIELDS = {
    "primary": "llm_primary",
    "summary": "llm_summary",
    "fallback": "llm_fallback",
}

_clients: dict[str, ChatClient] = {}


def parse_model_spec(spec: str) -> tuple[str, str]:
    """Split ``provider:model`` on the *first* colon only.

    Model names legitimately contain colons (``qwen2.5-coder:7b``), so
    ``spec.split(":")`` would shred them.
    """
    raw = (spec or "").strip()
    if not raw:
        raise FatalError("empty model spec; expected 'provider:model'")
    provider, sep, model = raw.partition(":")
    if not sep or not provider or not model:
        raise FatalError(f"model spec {raw!r} must look like 'provider:model'")
    return provider.strip(), model.strip()


def role_spec(role: str) -> str:
    field = ROLE_FIELDS.get(role)
    if field is None:
        raise FatalError(f"unknown role {role!r}; known: {', '.join(sorted(ROLE_FIELDS))}")
    spec = getattr(settings, field, None)
    if not spec:
        raise FatalError(f"role {role!r} is not configured (set {field.upper()})")
    return str(spec)


def client_for(provider_name: str) -> ChatClient:
    """Built-in adapter lookup, cached per process.

    ``kind`` is inferred from the provider name for now. M1.5 replaces this with
    an explicit registry plus entry-point discovery; the signature stays.
    """
    cached = _clients.get(provider_name)
    if cached is not None:
        return cached

    provider = settings.providers.get(provider_name)
    if provider is None:
        configured = ", ".join(sorted(settings.providers)) or "(none)"
        raise UnknownProvider(
            f"provider {provider_name!r} is not configured; configured: {configured}"
        )

    kind = getattr(provider, "kind", None) or provider_name
    if kind == "ollama":
        client: ChatClient = OllamaClient(
            base_url=provider.base_url,
            num_ctx=settings.native_ctx,
            keep_alive=settings.keep_alive,
        )
    else:
        raise FatalError(
            f"provider {provider_name!r} has kind {kind!r}, which M1 does not implement "
            "(openai_compat lands in M1.5)"
        )

    _clients[provider_name] = client
    return client


def route(spec: str) -> tuple[str, str, ChatClient]:
    provider_name, model = parse_model_spec(spec)
    return provider_name, model, client_for(provider_name)


def chat(
    spec: str,
    messages: Iterable[ChatMessage],
    tools: list[ToolSpec] | None = None,
    json_mode: bool = False,
    temperature: float = 0.0,
    max_tokens: int | None = None,
) -> ChatResult:
    """Single-attempt call through the provider named by ``spec``."""
    _, model, client = route(spec)
    request = ChatRequest(
        model=model,
        messages=list(messages),
        tools=tools,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode,
    )
    return client.chat(request)


def close_all() -> None:
    for client in _clients.values():
        try:
            client.close()
        except Exception:  # noqa: BLE001 - closing must never mask a real error
            pass
    _clients.clear()
