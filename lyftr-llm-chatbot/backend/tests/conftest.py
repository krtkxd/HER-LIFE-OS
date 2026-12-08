"""Updated conftest: mock litellm.acompletion directly (above the transport layer)
so LiteLLM cache logic runs for real but no actual HTTP calls are made.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import litellm
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def make_model_response(
    *,
    content: str,
    model: str = "openai/gpt-4o-mini",
    prompt_tokens: int = 24,
    completion_tokens: int = 8,
) -> litellm.ModelResponse:
    """Build a realistic LiteLLM ModelResponse object."""
    return litellm.ModelResponse(
        id="chatcmpl-test-123",
        object="chat.completion",
        model=model,
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
        ],
        usage={
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    )


@pytest.fixture
def make_test_app(tmp_path: Path):
    """Factory creating an isolated FastAPI app backed by a temporary SQLite file."""

    def _factory(
        *,
        db_name: str = "test.db",
        llm_api_keys: str = "sk-test-key-1,sk-test-key-2",
        llm_model: str = "openai/gpt-4o-mini",
        llm_models: str = "",
        enable_failure_simulation: bool = True,
        default_system_prompt: str = "You are a helpful assistant.",
    ):
        db_file = tmp_path / db_name
        settings = Settings(
            LLM_API_KEYS=llm_api_keys,
            LLM_MODEL=llm_model,
            LLM_MODELS=llm_models,
            DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
            ALLOWED_ORIGINS="http://localhost:3000",
            ENABLE_FAILURE_SIMULATION=enable_failure_simulation,
            DEFAULT_SYSTEM_PROMPT=default_system_prompt,
        )
        return create_app(settings)

    return _factory


@pytest.fixture
def client(make_test_app):
    """TestClient for the default isolated app."""
    app = make_test_app()
    with TestClient(app) as test_client:
        yield test_client


def install_mock_openai_transport(monkeypatch: pytest.MonkeyPatch, handler):
    """
    Patch litellm.acompletion at the top level, AFTER the LiteLLM cache wrapper runs.

    Strategy: We patch the internal OpenAI acompletion handler so that
    LiteLLM's caching/wrapper still executes normally (cache-key generation,
    cache-read, cache-write), but the actual HTTP call is replaced by our handler.

    The handler receives: api_key, model, messages, kwargs
    It may be sync or async.
    """
    from litellm.llms.openai.openai import OpenAIChatCompletion

    async def fake_acompletion(self, *args: Any, **kwargs: Any):
        # Extract from raw transport call kwargs
        data = kwargs.get("data") or {}
        messages = data.get("messages") or kwargs.get("messages") or []
        api_key = kwargs.get("api_key") or ""
        model = data.get("model") or kwargs.get("model") or "openai/gpt-4o-mini"
        result = handler(api_key=api_key, model=model, messages=messages, kwargs=kwargs)
        if asyncio.iscoroutine(result):
            result = await result
        return result

    monkeypatch.setattr(OpenAIChatCompletion, "acompletion", fake_acompletion)
