"""Tiny SQLite layer for conversation metadata (LangGraph keeps the messages)."""
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class ThreadRepo:
    def __init__(self, path: Path):
        self.path = str(path)
        with self._conn() as c:
            c.execute(
                """CREATE TABLE IF NOT EXISTS threads (
                       id TEXT PRIMARY KEY,
                       client_id TEXT NOT NULL,
                       title TEXT NOT NULL,
                       created_at REAL NOT NULL,
                       updated_at REAL NOT NULL)"""
            )
            c.execute("CREATE INDEX IF NOT EXISTS idx_threads_client ON threads(client_id, updated_at)")

    @contextmanager
    def _conn(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def create(self, thread_id: str, client_id: str, title: str = "New chat") -> dict:
        now = time.time()
        with self._conn() as c:
            c.execute("INSERT INTO threads VALUES (?,?,?,?,?)", (thread_id, client_id, title, now, now))
        return self.get(thread_id, client_id)

    def get(self, thread_id: str, client_id: str):
        with self._conn() as c:
            row = c.execute(
                "SELECT * FROM threads WHERE id=? AND client_id=?", (thread_id, client_id)
            ).fetchone()
        return dict(row) if row else None

    def list(self, client_id: str) -> list:
        with self._conn() as c:
            rows = c.execute(
                "SELECT * FROM threads WHERE client_id=? ORDER BY updated_at DESC", (client_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def update(self, thread_id: str, title: str | None = None):
        with self._conn() as c:
            if title is not None:
                c.execute("UPDATE threads SET title=?, updated_at=? WHERE id=?", (title, time.time(), thread_id))
            else:
                c.execute("UPDATE threads SET updated_at=? WHERE id=?", (time.time(), thread_id))

    def delete(self, thread_id: str):
        with self._conn() as c:
            c.execute("DELETE FROM threads WHERE id=?", (thread_id,))
