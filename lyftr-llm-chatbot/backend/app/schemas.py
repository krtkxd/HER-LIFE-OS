"""Pydantic request and response schemas enforcing the exact API contract."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class HealthResponse(BaseModel):
    """Response contract for GET /health."""

    status: Literal["ok"]
    keys_configured: int
    cache_enabled: bool


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    model_config = ConfigDict(extra="ignore")

    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(...)
    system_prompt: str | None = Field(default=None)

    @field_validator("session_id")
    @classmethod
    def validate_session_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("session_id must not be empty")
        if len(value) > 128:
            raise ValueError("session_id must be at most 128 characters")
        return value

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("message must not be empty")
        if len(trimmed) > 4000:
            raise ValueError("message must be at most 4000 characters after trimming whitespace")
        return trimmed

    @field_validator("system_prompt")
    @classmethod
    def normalize_system_prompt(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip()
        return trimmed if trimmed else None


class ChatMetadata(BaseModel):
    """Per-request metadata attached to assistant responses."""

    resolution_source: Literal["LIVE_INFERENCE", "LLM_CACHE"]
    model: str
    latency_ms: int = Field(..., ge=0)
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    key_id: str | None
    fallback_attempts: int = Field(..., ge=0)


class ChatResponse(BaseModel):
    """Response contract for POST /chat."""

    session_id: str
    reply: str = Field(..., min_length=1)
    metadata: ChatMetadata


class StoredMessage(BaseModel):
    """Message entry returned by GET /sessions/{session_id}/messages."""

    role: Literal["user", "assistant"]
    content: str
    metadata: dict[str, Any] | None = None


class SessionMessagesResponse(BaseModel):
    """Response contract for GET /sessions/{session_id}/messages."""

    session_id: str
    messages: list[StoredMessage]


class ErrorResponse(BaseModel):
    """Uniform JSON error body."""

    detail: Any
