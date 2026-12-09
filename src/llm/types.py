from pathlib import Path
from typing import Any

from pydantic import BaseModel, BaseModel, Protocol, ChatMessage, ToolSpec, ToolCall, Usage
from pydantic_settings import BaseSettings, SettingsConfigDict



class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    tools: list[ToolSpec] | None = None
    temperature: float = 0.0
    max_tokens: int | None = None
    json_mode: bool = False

class ChatResult(BaseModel):
    text: str
    tool_calls: list[ToolCall] = []     # empty if the provider has no native tools
    usage: Usage                      # prompt_tokens, completion_tokens
    finish_reason: str
    latency_ms: int


class Capabilities(BaseModel):
    native_tools: bool = False
    json_mode: bool = False
    context_window: int = 4096
    usage_reporting: bool = True
    streaming: bool = False


class ChatClient(Protocol):
    kind: str
    capabilities: Capabilities
    def chat(self, req: ChatRequest) -> ChatResult: ...


"""
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None
"""

class ToolSpec(BaseModel):
    name: str
    description: str
    args_model: type[BaseModel]       