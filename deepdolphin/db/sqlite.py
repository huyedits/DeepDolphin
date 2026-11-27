"""SQLite backend (stdlib sqlite3, thread-safe via a lock)."""
from __future__ import annotations

import sqlite3
import threading

from .base import Database


class SQLiteBackend(Database):
    placeholder = "?"

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> None:
        # isolation_level=None => autocommit; explicit BEGIN/COMMIT in transaction()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def _ensure(self) -> sqlite3.Connection:
        if self._conn is None:
            self.connect()
        return self._conn

    def execute(self, sql: str, params: tuple = ()):
        with self._lock:
            return self._ensure().execute(self._render(sql), params)

    def executemany(self, sql: str, seq) -> None:
        with self._lock:
            self._ensure().executemany(self._render(sql), seq)

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._ensure().execute(self._render(sql), params)
            return [dict(r) for r in cur.fetchall()]