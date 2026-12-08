"""Tests for LiteLLM built-in caching behavior, latency, token tracking, and cache keys."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from tests.conftest import install_mock_openai_transport, make_model_response


def test_cache_hit_across_sessions_and_miss_on_different_inputs(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_calls = 0

    async def handler(*, messages, **_kwargs):
        nonlocal provider_calls
        provider_calls += 1
        await asyncio.sleep(0.03)  # Simulate realistic upstream latency
        user_msg = messages[-1]["content"]
        return make_model_response(
            content=f"Answer for: {user_msg}",
            prompt_tokens=42,
            completion_tokens=9,
        )

    install_mock_openai_transport(monkeypatch, handler)

    # 1. First request -> LIVE_INFERENCE
    r1 = client.post(
        "/chat",
        json={"session_id": "s-cache-1", "message": "What is the capital of France?"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["reply"] == "Answer for: What is the capital of France?"
    assert d1["metadata"]["resolution_source"] == "LIVE_INFERENCE"
    assert d1["metadata"]["key_id"] == "key_1"
    assert d1["metadata"]["fallback_attempts"] == 0
    assert d1["metadata"]["input_tokens"] == 42
    assert d1["metadata"]["output_tokens"] == 9
    assert provider_calls == 1

    # 2. Same first message in a NEW session -> LLM_CACHE
    r2 = client.post(
        "/chat",
        json={"session_id": "s-cache-2", "message": "What is the capital of France?"},
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["reply"] == d1["reply"]
    assert d2["metadata"]["resolution_source"] == "LLM_CACHE"
    assert d2["metadata"]["key_id"] is None
    assert d2["metadata"]["fallback_attempts"] == 0
    assert d2["metadata"]["input_tokens"] == 42
    assert d2["metadata"]["output_tokens"] == 9
    assert d2["metadata"]["latency_ms"] < d1["metadata"]["latency_ms"]
    assert provider_calls == 1  # No upstream provider call on cache hit

    # 3. Different message -> LIVE_INFERENCE (must never hit cache)
    r3 = client.post(
        "/chat",
        json={"session_id": "s-cache-3", "message": "What is the capital of Spain?"},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["metadata"]["resolution_source"] == "LIVE_INFERENCE"
    assert d3["metadata"]["key_id"] == "key_1"
    assert provider_calls == 2

    # 4. Same message with a different system_prompt -> LIVE_INFERENCE
    r4 = client.post(
        "/chat",
        json={
            "session_id": "s-cache-4",
            "message": "What is the capital of France?",
            "system_prompt": "Reply in one word only.",
        },
    )
    assert r4.status_code == 200
    assert r4.json()["metadata"]["resolution_source"] == "LIVE_INFERENCE"
    assert provider_calls == 3


def test_cache_works_past_four_messages_in_multi_turn_conversations(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LiteLLM's default max_messages=4 limit is disabled so >4 message contexts still cache."""
    provider_calls = 0

    def handler(*, messages, **_kwargs):
        nonlocal provider_calls
        provider_calls += 1
        return make_model_response(
            content=f"Turn reply {len(messages)}",
            prompt_tokens=len(messages) * 10,
            completion_tokens=4,
        )

    install_mock_openai_transport(monkeypatch, handler)

    for session_id in ("s-long-a", "s-long-b"):
        for turn in ("Turn one", "Turn two", "Turn three"):
            resp = client.post("/chat", json={"session_id": session_id, "message": turn})
            assert resp.status_code == 200

    # Session B's 3rd turn sends 6 messages (system + 2 prior turns + new prompt) and must hit cache!
    hist_b = client.get("/sessions/s-long-b/messages").json()["messages"]
    assert hist_b[-1]["metadata"]["resolution_source"] == "LLM_CACHE"
    assert provider_calls == 3
