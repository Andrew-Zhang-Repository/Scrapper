from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Provider(BaseModel):
    base_url: str
    api_key_env: str | None = None     
    supports_tools: bool = False
    default_params: dict[str, Any] = {}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", Path.home() / ".agent_harness.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


    db_host: str = "localhost"
    db_port: int = Field(5432, ge=1, le=65535)
    db_user: str = "admin"
    db_name: str = "agent_harness"
    db_password: SecretStr = SecretStr("")

    llm_primary: str = "ollama:qwen2.5-coder:7b"
    llm_summary: str = "ollama:gemma3:4b"
    llm_fallback: str | None = None
    embed_model: str = "nomic-embed-text"
    embed_dim: int = Field(768, ge=1)
    native_ctx: int = Field(8192, ge=512)
    keep_alive: str = "10m"

    providers: dict[str, Provider] = {
        "ollama": Provider(
            base_url="http://localhost:11434",
            supports_tools=False,
        ),
    }
    # Convenience override for the default provider, since most .env files carry
    # a single local endpoint. Must be the native root, not /v1.
    ollama_base_url: str | None = None

    # --- guardrails ---
    max_iterations: int = Field(12, ge=1, le=100)
    max_tool_calls: int = Field(20, ge=1, le=200)
    tool_timeout_s: int = Field(30, ge=1, le=600)
    run_timeout_s: int = Field(120, ge=1, le=3600)
    max_identical_calls: int = Field(2, ge=1, le=10)
    context_budget_ratio: float = Field(0.8, gt=0, le=1.0)

    # --- memory ---
    consolidation_threshold: int = Field(10, ge=1)
    traces_dir: str = "traces"

    @model_validator(mode="after")
    def _require_secret(self) -> "Settings":
        if not self.db_password.get_secret_value():
            raise ValueError("DB_PASSWORD is empty — set it in .env or ~/.scrapper.env")
        if self.ollama_base_url:
            provider = self.providers.get("ollama")
            if provider is not None:
                provider.base_url = self.ollama_base_url
        return self

    @property
    def db_connect_kwargs(self) -> dict[str, object]:
        return {
            "host": self.db_host,
            "port": self.db_port,
            "user": self.db_user,
            "password": self.db_password.get_secret_value(),
            "dbname": self.db_name,
            "connect_timeout": 5,
        }

    @property
    def safe_dsn(self) -> str:
        return f"postgresql://{self.db_user}:***@{self.db_host}:{self.db_port}/{self.db_name}"

settings = Settings()