"""Database persistence + portability abstraction."""
from __future__ import annotations

from deepdolphin.db import open_db
from deepdolphin.db.base import utcnow


def test_schema_and_persistence(tmp_path):
    path = tmp_path / "dd.db"
    db = open_db(f"sqlite:///{path}")
    db.execute("INSERT INTO instances(id,name,engine,status,created_at,updated_at) "
               "VALUES(?,?,?,?,?,?)", ("i1", "inst", "mock", "idle", utcnow(), utcnow()))
    db.execute("INSERT INTO tasks(id,name,input_json,status,created_at,updated_at) "
               "VALUES(?,?,?,?,?,?)", ("t1", "task", "{}", "running", utcnow(), utcnow()))
    db.close()

    db2 = open_db(f"sqlite:///{path}")
    row = db2.query_one("SELECT * FROM instances WHERE id=?", ("i1",))
    assert row and row["engine"] == "mock"
    assert db2.query_one("SELECT * FROM tasks WHERE id=?", ("t1",))["status"] == "running"
    db2.close()


def test_transaction_rollback(tmp_path):
    db = open_db(f"sqlite:///{tmp_path / 'x.db'}")
    try:
        with db.transaction():
            db.execute("INSERT INTO instances(id,name,engine,status,created_at,updated_at) "
                       "VALUES(?,?,?,?,?,?)", ("i2", "n", "mock", "idle", utcnow(), utcnow()))
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert db.query_one("SELECT * FROM instances WHERE id=?", ("i2",)) is None
    db.close()


def test_placeholder_rendering():
    from deepdolphin.db.postgres import PostgresBackend
    pg = PostgresBackend("postgres://x")
    assert pg._render("SELECT ? FROM t WHERE a=?") == "SELECT %s FROM t WHERE a=%s"