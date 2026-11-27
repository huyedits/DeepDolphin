"""Backend factory. `sqlite:///path` or `postgres://...`."""
from __future__ import annotations

from .base import Database


def open_db(url: str) -> Database:
    if url.startswith("sqlite:///"):
        from .sqlite import SQLiteBackend
        db = SQLiteBackend(url[len("sqlite:///"):])
    elif url.startswith(("postgres://", "postgresql://")):
        from .postgres import PostgresBackend
        db = PostgresBackend(url)
    else:
        # bare path -> sqlite
        from .sqlite import SQLiteBackend
        db = SQLiteBackend(url)
    db.connect()
    db.init_schema()
    return db


__all__ = ["open_db", "Database"]