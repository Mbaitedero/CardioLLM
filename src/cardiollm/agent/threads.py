"""The list of conversations (id, title, dates), stored in SQLite next to the LangGraph checkpoints.

LangGraph's checkpointer saves the full state of each conversation (messages, findings),
but it cannot cheaply list conversations or give them a title. This small table does that,
so the interface can show a ChatGPT-style sidebar of past conversations.
"""

from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def make_title(message: str, limit: int = 60) -> str:
    text = " ".join(message.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


class ThreadStore:
    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn
        self.lock = threading.Lock()
        with self.lock:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS cardiollm_threads ("
                " thread_id TEXT PRIMARY KEY, title TEXT NOT NULL,"
                " created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            self.conn.commit()

    def touch(self, thread_id: str, first_message: str) -> None:
        """Create the conversation on its first message, otherwise update its date."""
        ts = now_iso()
        with self.lock:
            self.conn.execute(
                "INSERT INTO cardiollm_threads (thread_id, title, created_at, updated_at) VALUES (?, ?, ?, ?)"
                " ON CONFLICT(thread_id) DO UPDATE SET updated_at = excluded.updated_at",
                (thread_id, make_title(first_message), ts, ts),
            )
            self.conn.commit()

    def list(self) -> list[dict]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT thread_id, title, created_at, updated_at FROM cardiollm_threads ORDER BY updated_at DESC"
            ).fetchall()
        return [{"thread_id": r[0], "title": r[1], "created_at": r[2], "updated_at": r[3]} for r in rows]

    def get(self, thread_id: str) -> dict | None:
        with self.lock:
            r = self.conn.execute(
                "SELECT thread_id, title, created_at, updated_at FROM cardiollm_threads WHERE thread_id = ?", (thread_id,)
            ).fetchone()
        return None if r is None else {"thread_id": r[0], "title": r[1], "created_at": r[2], "updated_at": r[3]}

    def delete(self, thread_id: str) -> bool:
        with self.lock:
            cur = self.conn.execute("DELETE FROM cardiollm_threads WHERE thread_id = ?", (thread_id,))
            self.conn.commit()
        return cur.rowcount > 0
