from __future__ import annotations

from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None


class ToolSpec(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    args_model: type[BaseModel]

    def json_schema(self) -> dict[str, Any]:
        return self.args_model.model_json_schema()


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Attempt(BaseModel):
    model: str
    outcome: Literal["ok", "retryable_error", "fatal_error", "skipped"]
    reason: str = ""
    latency_ms: int = 0


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    tools: list[ToolSpec] | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    json_mode: bool = False


class ChatResult(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    finish_reason: str = "stop"
    latency_ms: int = 0
    attempts: list[Attempt] = Field(default_factory=list)


class Capabilities(BaseModel):
    native_tools: bool = False
    json_mode: bool = False
    context_window: int = 4096
    usage_reporting: bool = True
    streaming: bool = False


class ModelInfo(BaseModel):
    provider: str
    model: str
    context_window: int = 4096
    native_tools: bool = False
    json_mode: bool = False
    vision: bool = False
    embed_dim: int | None = None
    cost_in: float | None = None
    cost_out: float | None = None
    source: Literal["config", "catalog", "probe", "default"] = "default"


class Action(BaseModel):
    kind: Literal["tool", "final", "invalid"]
    tool: str | None = None
    args: dict[str, Any] = Field(default_factory=dict)
    answer: str | None = None
    error: str | None = None


class ChatClient(Protocol):
    kind: str
    capabilities: Capabilities

    def chat(self, req: ChatRequest) -> ChatResult: ...

    def close(self) -> None: ...


class LLMError(Exception):
    """Base class for every error the harness raises on purpose."""


class RetryableError(LLMError):
    """Transient: timeout, connection reset, 429, 5xx."""


class FatalError(LLMError):
    """Permanent: bad credentials, unknown model, malformed provider response."""


class ContextOverflow(FatalError):
    """The request exceeded the model's context window."""


class UnknownProvider(FatalError):
    """The model string named a provider that is not configured."""
