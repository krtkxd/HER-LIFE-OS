"""Tests for /health, /chat validation, SQLite persistence, and /sessions/{id}/messages."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.conftest import install_mock_openai_transport, make_model_response


def test_only_three_application_endpoints_exposed(client: TestClient) -> None:
    app_paths = {
        route.path
        for route in client.app.routes
        if not route.path.startswith(("/openapi.json", "/docs", "/redoc"))
    }
    assert app_paths == {"/health", "/chat", "/sessions/{session_id}/messages"}


def test_health_endpoint_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {
        "status": "ok",
        "keys_configured": 2,
        "cache_enabled": True,
    }


def test_chat_validation_errors_return_422_and_do_not_persist(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_mock_openai_transport(
        monkeypatch,
        lambda **_kwargs: make_model_response(content="Should not be called"),
    )

    bad_payloads = [
        {},
        {"session_id": "", "message": "hello"},
        {"session_id": "   ", "message": "hello"},
        {"session_id": "s" * 129, "message": "hello"},
        {"session_id": "s-bad-1", "message": ""},
        {"session_id": "s-bad-1", "message": "   \n\t  "},
        {"session_id": "s-bad-1", "message": "x" * 4001},
        {"session_id": "s-bad-1"},
    ]

    for payload in bad_payloads:
        resp = client.post("/chat", json=payload)
        assert resp.status_code == 422
        body = resp.json()
        assert "detail" in body

    # Malformed JSON must also return 422 JSON with detail
    malformed = client.post(
        "/chat",
        content="{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert malformed.status_code == 422
    assert "detail" in malformed.json()

    # None of the failed requests should have created a session
    hist = client.get("/sessions/s-bad-1/messages")
    assert hist.status_code == 404
    assert hist.json() == {"detail": "session not found"}


def test_trimmed_4000_char_message_accepted(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_mock_openai_transport(
        monkeypatch,
        lambda **_kwargs: make_model_response(content="Accepted long message"),
    )
    resp = client.post(
        "/chat",
        json={"session_id": "s-4000", "message": f"   {'a' * 4000}   "},
    )
    assert resp.status_code == 200
    assert resp.json()["reply"] == "Accepted long message"


def test_multi_turn_history_session_isolation_and_persistence(
    make_test_app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_calls: list[list[dict[str, str]]] = []

    def handler(*, messages, **_kwargs):
        seen_calls.append(messages)
        last_user = messages[-1]["content"]
        return make_model_response(
            content=f"Reply to: {last_user}",
            prompt_tokens=10 * len(messages),
            completion_tokens=5,
        )

    install_mock_openai_transport(monkeypatch, handler)

    app1 = make_test_app(db_name="persist.db")
    with TestClient(app1) as c1:
        r1 = c1.post(
            "/chat",
            json={
                "session_id": "s-alpha",
                "message": "My name is Ada.",
                "system_prompt": "Be concise.",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["session_id"] == "s-alpha"
        assert d1["metadata"]["resolution_source"] == "LIVE_INFERENCE"
        assert d1["metadata"]["key_id"] == "key_1"
        assert d1["metadata"]["fallback_attempts"] == 0
        assert d1["metadata"]["input_tokens"] == 20
        assert d1["metadata"]["output_tokens"] == 5

        r2 = c1.post(
            "/chat",
            json={
                "session_id": "s-alpha",
                "message": "What is my name?",
            },
        )
        assert r2.status_code == 200
        assert len(seen_calls[-1]) == 4  # system + user1 + assistant1 + user2
        assert seen_calls[-1][0] == {"role": "system", "content": "Be concise."}
        assert seen_calls[-1][1] == {"role": "user", "content": "My name is Ada."}
        assert seen_calls[-1][2] == {"role": "assistant", "content": "Reply to: My name is Ada."}
        assert seen_calls[-1][3] == {"role": "user", "content": "What is my name?"}

        # Separate session must stay completely isolated
        r_other = c1.post(
            "/chat",
            json={
                "session_id": "s-beta",
                "message": "Hello from beta",
            },
        )
        assert r_other.status_code == 200
        assert len(seen_calls[-1]) == 2  # default system + user

    # Recreate the app pointing to the same SQLite DB file to verify container restart persistence
    app2 = make_test_app(db_name="persist.db")
    with TestClient(app2) as c2:
        hist = c2.get("/sessions/s-alpha/messages")
        assert hist.status_code == 200
        body = hist.json()
        assert body["session_id"] == "s-alpha"
        msgs = body["messages"]
        assert len(msgs) == 4
        # Oldest first, without system prompt
        assert msgs[0] == {"role": "user", "content": "My name is Ada."}
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["content"] == "Reply to: My name is Ada."
        assert msgs[1]["metadata"]["resolution_source"] == "LIVE_INFERENCE"
        assert msgs[1]["metadata"]["input_tokens"] == 20
        assert msgs[1]["metadata"]["output_tokens"] == 5
        assert msgs[2] == {"role": "user", "content": "What is my name?"}
        assert msgs[3]["role"] == "assistant"
        assert msgs[3]["content"] == "Reply to: What is my name?"

        # Unknown session still returns 404
        unknown = c2.get("/sessions/does-not-exist/messages")
        assert unknown.status_code == 404
        assert unknown.json() == {"detail": "session not found"}
