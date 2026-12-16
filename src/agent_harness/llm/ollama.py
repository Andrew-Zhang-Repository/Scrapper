"""Ollama native client (``POST /api/chat``).

Why native and not ``/v1``: only the native endpoint exposes ``num_ctx``,
``keep_alive``, ``format`` and the eval counters, and it is measurably faster on
this machine (2.3s vs 8.2s for the same prompt).

Native tool calling is not used. Measured on this box: passing ``tools=`` yields
plain JSON in ``message.content`` with no ``tool_calls`` key, so the adapter asks
for the JSON action protocol instead (see ``actions.py``).
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from agent_harness.llm.actions import protocol_message
from agent_harness.llm.types import (
    Attempt,
    Capabilities,
    ChatRequest,
    ChatResult,
    ChatMessage,
    ContextOverflow,
    FatalError,
    RetryableError,
    ToolCall,
    Usage,
)

DEFAULT_TIMEOUT_S = 300.0


def _root(base_url: str) -> str:
    """Accept ``http://host:11434``, ``.../v1`` or a trailing slash."""
    url = base_url.rstrip("/")
    for suffix in ("/v1", "/api"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


class OllamaClient:
    kind = "ollama"

    def __init__(
        self,
        base_url: str,
        num_ctx: int = 8192,
        keep_alive: str = "10m",
        temperature: float = 0.0,
        timeout: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self.base_url = _root(base_url)
        self.num_ctx = num_ctx
        self.keep_alive = keep_alive
        self.temperature = temperature
        self.capabilities = Capabilities(
            native_tools=False,
            json_mode=True,
            context_window=num_ctx,
            streaming=False,
        )
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout)

    # ------------------------------------------------------------------ chat

    def chat(self, req: ChatRequest) -> ChatResult:
        messages = self._messages(req)
        options: dict[str, Any] = {
            "temperature": req.temperature if req.temperature is not None else self.temperature,
            "num_ctx": self.num_ctx,
        }
        if req.max_tokens:
            options["num_predict"] = req.max_tokens

        payload: dict[str, Any] = {
            "model": req.model,
            "messages": messages,
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": options,
        }
        # The action protocol is JSON, so ask the runtime to constrain the
        # grammar. Note this guarantees valid JSON, not the right shape --
        # parse_action stays tolerant either way.
        if req.json_mode or req.tools:
            payload["format"] = "json"

        try:
            started = time.perf_counter()
            response = self._http.post("/api/chat", json=payload)
            self._raise_for_status(response, req.model)
            data = response.json()
        except httpx.TimeoutException as exc:
            raise RetryableError(f"timeout after {timeout_text(self._http)}: {exc}") from exc
        except httpx.TransportError as exc:
            raise RetryableError(f"connection failed to {self.base_url}: {exc}") from exc
        latency_ms = int((time.perf_counter() - started) * 1000)

        message = data.get("message") or {}
        text = message.get("content") or ""
        calls = [
            ToolCall(name=c.get("function", {}).get("name", ""), arguments=c.get("function", {}).get("arguments") or {})
            for c in (message.get("tool_calls") or [])
        ]
        usage = Usage(
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
        )

        return ChatResult(
            text=text,
            tool_calls=[c for c in calls if c.name],
            usage=usage,
            finish_reason=str(data.get("done_reason") or "stop"),
            latency_ms=latency_ms,
            attempts=[Attempt(model=req.model, outcome="ok", latency_ms=latency_ms)],
        )

    def _messages(self, req: ChatRequest) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for message in req.messages:
            out.append(self._wire(message))

        if req.tools:
            prompt = protocol_message(req.tools)
            if out and out[0]["role"] == "system":
                out[0]["content"] = f"{out[0]['content']}\n\n{prompt}"
            else:
                out.insert(0, {"role": "system", "content": prompt})
        return out

    @staticmethod
    def _wire(message: ChatMessage) -> dict[str, Any]:
        """Ollama has no tool role in this path; fold results back into user text."""
        content = message.content or ""
        role = message.role
        if role == "tool":
            label = f" {message.name}" if message.name else ""
            return {"role": "user", "content": f"[tool_result{label}] {content}"}
        wire: dict[str, Any] = {"role": role, "content": content}
        if message.name and role != "user":
            wire["name"] = message.name
        return wire

    @staticmethod
    def _raise_for_status(response: httpx.Response, model: str) -> None:
        status = response.status_code
        if status < 400:
            return
        body = response.text[:400]
        lowered = body.lower()
        if status == 404 or "not found" in lowered:
            raise FatalError(f"ollama: model {model!r} not available ({status}): {body}")
        if "context" in lowered and ("exceed" in lowered or "too long" in lowered):
            raise ContextOverflow(f"ollama: context overflow for {model!r}: {body}")
        if status == 429 or status >= 500:
            raise RetryableError(f"ollama: {status} {body}")
        raise FatalError(f"ollama: {status} {body}")

    # ---------------------------------------------------------------- health

    def list_models(self) -> list[str]:
        try:
            response = self._http.get("/api/tags")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RetryableError(f"ollama: cannot list models at {self.base_url}: {exc}") from exc
        return [m.get("name", "") for m in response.json().get("models", []) if m.get("name")]

    def probe(self, model: str) -> dict[str, Any]:
        """``/api/show`` -- capabilities, context length, parameter count."""
        try:
            response = self._http.post("/api/show", json={"model": model})
            if response.status_code == 404:
                raise FatalError(f"ollama: model {model!r} not pulled")
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise RetryableError(f"ollama: cannot show {model!r}: {exc}") from exc
        return response.json()

    def close(self) -> None:
        self._http.close()


def timeout_text(client: httpx.Client) -> str:
    value = client.timeout
    return f"{value.read}s" if value else "unknown"
