"""Application configuration parsed from environment variables."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


@dataclass(frozen=True)
class KeySlot:
    """Single API key + LiteLLM model configuration slot in the failover pool."""

    key_id: str
    api_key: str
    model: str


def parse_csv(raw: str) -> list[str]:
    """Split a comma-separated environment string into trimmed non-empty items."""
    return [item.strip() for item in raw.split(",") if item.strip()]


def parse_sqlite_path(database_url: str) -> str:
    """Extract a filesystem path (or ':memory:') from a SQLite DATABASE_URL."""
    url = database_url.strip()
    if url in {"sqlite:///:memory:", ":memory:"}:
        return ":memory:"
    if url.startswith("sqlite:///"):
        path_part = url[len("sqlite:///") :]
        if not path_part:
            raise ValueError("Invalid DATABASE_URL: missing SQLite file path")
        return path_part
    if url.startswith("sqlite://"):
        path_part = url[len("sqlite://") :]
        if not path_part:
            raise ValueError("Invalid DATABASE_URL: missing SQLite file path")
        return path_part
    raise ValueError(f"Unsupported DATABASE_URL scheme (SQLite only): {database_url!r}")


class Settings(BaseSettings):
    """Typed application settings sourced from environment variables."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_api_keys: str = Field(default="", alias="LLM_API_KEYS")
    llm_model: str = Field(default="gemini/gemini-2.0-flash", alias="LLM_MODEL")
    llm_models: str = Field(default="", alias="LLM_MODELS")
    database_url: str = Field(default="sqlite:///./data/app.db", alias="DATABASE_URL")
    allowed_origins: str = Field(
        default="http://localhost:3000,http://127.0.0.1:3000",
        alias="ALLOWED_ORIGINS",
    )
    enable_failure_simulation: bool = Field(default=False, alias="ENABLE_FAILURE_SIMULATION")
    default_system_prompt: str = Field(
        default="You are a helpful, concise AI assistant.",
        alias="DEFAULT_SYSTEM_PROMPT",
    )
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")

    @property
    def cors_origins(self) -> list[str]:
        origins = [origin.rstrip("/") for origin in parse_csv(self.allowed_origins)]
        return origins or ["http://localhost:3000"]

    @property
    def sqlite_path(self) -> str:
        return parse_sqlite_path(self.database_url)

    @property
    def key_slots(self) -> list[KeySlot]:
        keys = parse_csv(self.llm_api_keys)
        models = parse_csv(self.llm_models) if self.llm_models.strip() else []
        fallback_model = self.llm_model.strip() or "gemini/gemini-2.0-flash"

        slots: list[KeySlot] = []
        for index, api_key in enumerate(keys, start=1):
            if models:
                model_name = models[index - 1] if index - 1 < len(models) else models[-1]
            else:
                model_name = fallback_model
            slots.append(KeySlot(key_id=f"key_{index}", api_key=api_key, model=model_name))
        return slots


def ensure_sqlite_parent_dir(sqlite_path: str) -> None:
    """Create the parent directory for a file-backed SQLite database if needed."""
    if sqlite_path == ":memory:":
        return
    parent = Path(sqlite_path).parent
    if str(parent) not in {"", "."}:
        parent.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
