"""Tests for automatic key failover on 429/quota/5xx and X-Simulate-Failure hook."""

from __future__ import annotations

import httpx
import litellm
import pytest
from fastapi.testclient import TestClient

from tests.conftest import install_mock_openai_transport, make_model_response


def test_real_provider_failover_on_429_and_5xx(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_keys: list[str] = []

    def handler(*, api_key: str, **_kwargs):
        seen_keys.append(api_key)
        if api_key == "sk-test-key-1":
            raise litellm.RateLimitError(
                message="429 You exceeded your current quota",
                llm_provider="openai",
                model="openai/gpt-4o-mini",
                response=httpx.Response(429, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")),
            )
        return make_model_response(content="Answered by fallback key")

    install_mock_openai_transport(monkeypatch, handler)

    resp = client.post("/chat", json={"session_id": "s-failover-1", "message": "Hello failover"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Answered by fallback key"
    assert body["metadata"]["resolution_source"] == "LIVE_INFERENCE"
    assert body["metadata"]["key_id"] == "key_2"
    assert body["metadata"]["fallback_attempts"] == 1
    assert seen_keys == ["sk-test-key-1", "sk-test-key-2"]
    assert "sk-test-key" not in resp.text


def test_all_keys_failing_returns_503_and_does_not_add_to_history(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(*, api_key: str, **_kwargs):
        raise litellm.InternalServerError(
            message=f"500 upstream error for {api_key}",
            llm_provider="openai",
            model="openai/gpt-4o-mini",
            response=httpx.Response(500, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")),
        )

    install_mock_openai_transport(monkeypatch, handler)

    resp = client.post("/chat", json={"session_id": "s-all-fail", "message": "Will fail"})
    assert resp.status_code == 503
    assert resp.json() == {"detail": "all providers unavailable"}
    assert "sk-test-key" not in resp.text

    hist = client.get("/sessions/s-all-fail/messages")
    assert hist.status_code == 404
    assert hist.json() == {"detail": "session not found"}


@pytest.mark.parametrize("header_value", ["key_1=429", "key_1=500", "key_1=502", "key_1=503"])
def test_simulate_failure_header_failover_to_key_2(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    header_value: str,
) -> None:
    called_keys: list[str] = []

    def handler(*, api_key: str, **_kwargs):
        called_keys.append(api_key)
        return make_model_response(content="Real reply from key_2")

    install_mock_openai_transport(monkeypatch, handler)

    resp = client.post(
        "/chat",
        json={"session_id": "s-sim-1", "message": f"Test {header_value}"},
        headers={"X-Simulate-Failure": header_value},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Real reply from key_2"
    assert body["metadata"]["resolution_source"] == "LIVE_INFERENCE"
    assert body["metadata"]["key_id"] == "key_2"
    assert body["metadata"]["fallback_attempts"] == 1
    assert called_keys == ["sk-test-key-2"]


def test_simulate_failure_wildcard_and_multi_key_return_503(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def handler(**_kwargs):
        nonlocal called
        called = True
        return make_model_response(content="Should never run")

    install_mock_openai_transport(monkeypatch, handler)

    for header in ("*=429", "key_1=429,key_2=500"):
        resp = client.post(
            "/chat",
            json={"session_id": "s-sim-all", "message": "Should 503"},
            headers={"X-Simulate-Failure": header},
        )
        assert resp.status_code == 503
        assert resp.json() == {"detail": "all providers unavailable"}

    assert not called
    assert client.get("/sessions/s-sim-all/messages").status_code == 404


def test_simulate_failure_bypasses_existing_cache_hit(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called_keys: list[str] = []

    def handler(*, api_key: str, **_kwargs):
        called_keys.append(api_key)
        return make_model_response(content="Same prompt reply")

    install_mock_openai_transport(monkeypatch, handler)

    # Prime the cache on key_1
    r1 = client.post("/chat", json={"session_id": "s-prime", "message": "Cache prime test"})
    assert r1.status_code == 200
    assert r1.json()["metadata"]["key_id"] == "key_1"

    # Simulated failure on the exact same prompt must still exercise failover
    r2 = client.post(
        "/chat",
        json={"session_id": "s-prime-2", "message": "Cache prime test"},
        headers={"X-Simulate-Failure": "key_1=429"},
    )
    assert r2.status_code == 200
    assert r2.json()["metadata"]["key_id"] == "key_2"
    assert r2.json()["metadata"]["fallback_attempts"] == 1
    assert called_keys == ["sk-test-key-1", "sk-test-key-2"]


def test_simulate_failure_ignored_when_switch_disabled(
    make_test_app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called_keys: list[str] = []

    def handler(*, api_key: str, **_kwargs):
        called_keys.append(api_key)
        return make_model_response(content="Handled by key_1")

    install_mock_openai_transport(monkeypatch, handler)

    app = make_test_app(enable_failure_simulation=False)
    with TestClient(app) as c:
        resp = c.post(
            "/chat",
            json={"session_id": "s-disabled", "message": "Ignore header"},
            headers={"X-Simulate-Failure": "*=429"},
        )
        assert resp.status_code == 200
        assert resp.json()["metadata"]["key_id"] == "key_1"
        assert resp.json()["metadata"]["fallback_attempts"] == 0
        assert called_keys == ["sk-test-key-1"]
