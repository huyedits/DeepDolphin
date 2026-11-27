"""PostgreSQL backend — same interface, `?` rendered to `%s`.

Requires the `postgres` extra (`psycopg2-binary`). This exists so the storage
backend can be swapped as concurrency grows; it is not needed for the SQLite
default.
"""
from __future__ import annotations

import threading

from .base import Database


class PostgresBackend(Database):
    placeholder = "%s"

    def __init__(self, dsn: str):
        self.dsn = dsn
        self._lock = threading.RLock()
        self._conn = None

    def connect(self) -> None:
        try:
            import psycopg2
            import psycopg2.extras
        except ImportError as e:  # pragma: no cover - documented optional extra
            raise RuntimeError("install the 'postgres' extra (psycopg2-binary)") from e
        self._conn = psycopg2.connect(self.dsn)
        self._conn.autocommit = True

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def _ensure(self):
        if self._conn is None:
            self.connect()
        return self._conn

    def execute(self, sql: str, params: tuple = ()):
        import psycopg2.extras
        with self._lock:
            conn = self._ensure()
            cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute(self._render(sql), params)
            return cur

    def executemany(self, sql: str, seq) -> None:
        with self._lock:
            cur = self._ensure().cursor()
            cur.executemany(self._render(sql), seq)

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        import psycopg2.extras
        with self._lock:
            cur = self._ensure().cursor(cursor_factory=psycopg2.extras.RealDictCursor)
            cur.execute(self._render(sql), params)
            return [dict(r) for r in cur.fetchall()]