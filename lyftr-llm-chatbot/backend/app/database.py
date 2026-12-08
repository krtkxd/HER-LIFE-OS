"""SQLite persistence layer for sessions and multi-turn chat history."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

from app.config import ensure_sqlite_parent_dir
from app.schemas import StoredMessage


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteStore:
    """Thread-safe SQLite store for conversation history and session prompts."""

    def __init__(self, sqlite_path: str) -> None:
        self.sqlite_path = sqlite_path
        self._lock = threading.Lock()
        self._memory_conn: sqlite3.Connection | None = None
        if self.sqlite_path == ":memory:":
            self._memory_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._memory_conn.row_factory = sqlite3.Row

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._memory_conn is not None:
            with self._lock:
                yield self._memory_conn
            return

        ensure_sqlite_parent_dir(self.sqlite_path)
        conn = sqlite3.connect(self.sqlite_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 5000;")
            conn.execute("PRAGMA journal_mode = WAL;")
            yield conn
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create required tables and indexes on application startup."""
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id    TEXT PRIMARY KEY,
                    system_prompt TEXT,
                    created_at    TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role       TEXT NOT NULL,
                    content    TEXT NOT NULL,
                    metadata   TEXT,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_messages_session_id
                ON messages (session_id, id);
                """
            )
            conn.commit()

    def ping(self) -> bool:
        """Verify SQLite connectivity."""
        with self._connection() as conn:
            row = conn.execute("SELECT 1 AS ok;").fetchone()
            return bool(row and row["ok"] == 1)

    def get_session_context(self, session_id: str) -> tuple[str | None, list[dict[str, str]]]:
        """Return stored system prompt override (if any) and prior messages oldest first."""
        with self._connection() as conn:
            session_row = conn.execute(
                "SELECT system_prompt FROM sessions WHERE session_id = ?;",
                (session_id,),
            ).fetchone()
            stored_prompt: str | None = session_row["system_prompt"] if session_row else None

            rows = conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC;
                """,
                (session_id,),
            ).fetchall()
            history = [{"role": str(r["role"]), "content": str(r["content"])} for r in rows]
            return stored_prompt, history

    def record_turn(
        self,
        *,
        session_id: str,
        user_content: str,
        assistant_content: str,
        metadata: dict[str, Any],
        system_prompt: str | None = None,
    ) -> None:
        """Atomically persist both the user message and assistant reply after LLM success."""
        now = _utc_now_iso()
        metadata_json = json.dumps(metadata, ensure_ascii=False)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, system_prompt, created_at)
                VALUES (?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    system_prompt = COALESCE(excluded.system_prompt, sessions.system_prompt);
                """,
                (session_id, system_prompt, now),
            )
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata, created_at)
                VALUES (?, 'user', ?, NULL, ?);
                """,
                (session_id, user_content, now),
            )
            conn.execute(
                """
                INSERT INTO messages (session_id, role, content, metadata, created_at)
                VALUES (?, 'assistant', ?, ?, ?);
                """,
                (session_id, assistant_content, metadata_json, _utc_now_iso()),
            )
            conn.commit()

    def get_session_messages(self, session_id: str) -> list[StoredMessage] | None:
        """Return oldest-first stored messages for a session, or None if session is unknown."""
        with self._connection() as conn:
            session_exists = conn.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?;",
                (session_id,),
            ).fetchone()
            rows = conn.execute(
                """
                SELECT role, content, metadata
                FROM messages
                WHERE session_id = ?
                ORDER BY id ASC;
                """,
                (session_id,),
            ).fetchall()

            if not session_exists and not rows:
                return None

            messages: list[StoredMessage] = []
            for row in rows:
                parsed_metadata: dict[str, Any] | None = None
                if row["metadata"] is not None:
                    parsed_metadata = json.loads(row["metadata"])
                messages.append(
                    StoredMessage(
                        role=row["role"],
                        content=row["content"],
                        metadata=parsed_metadata,
                    )
                )
            return messages

    def close(self) -> None:
        """Close persistent in-memory connection if present."""
        if self._memory_conn is not None:
            with self._lock:
                self._memory_conn.close()
                self._memory_conn = None
