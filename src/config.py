from urllib.parse import quote
import os
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


    db_host: str = os.getenv("DB_HOST")
    db_port: int = os.getenv("DB_PORT")
    db_user: str = os.getenv("DB_USER")
    db_name: str = os.getenv("DB_NAME")
    db_password: str = os.getenv("DB_PASSWORD")

    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL")
    llm_primary: str = os.getenv("LLM_PRIMARY")
    llm_summary: str = os.getenv("LLM_SUMMARY")
    embed_model: str = os.getenv("EMBED_MODEL")
    native_ctx: int = os.getenv("NATIVE_CTX")

    embed_dim: int = int(os.getenv("EMBED_DIM", "768"))
    keep_alive: str = os.getenv("KEEP_ALIVE", "10m")

    max_iterations: int = int(os.getenv("MAX_ITERATIONS", "12"))
    max_tool_calls: int = int(os.getenv("MAX_TOOL_CALLS", "20"))
    tool_timeout_s: int = int(os.getenv("TOOL_TIMEOUT_S", "30"))
    run_timeout_s: int = int(os.getenv("RUN_TIMEOUT_S", "120"))
    max_identical_calls: int = int(os.getenv("MAX_IDENTICAL_CALLS", "2"))
    context_budget_ratio: float = float(os.getenv("CONTEXT_BUDGET_RATIO", "0.8"))

    # memory
    consolidation_threshold: int = int(os.getenv("CONSOLIDATION_THRESHOLD", "10"))

    traces_dir: str = os.getenv("TRACES_DIR", "traces")

    @property
    def postgres_dsn(self) -> str:
        user = quote(self.db_user, safe="")
        password = quote(self.db_password, safe="")
        return (
            f"postgresql://{user}:{password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )


settings = Settings()