"""Storage abstraction + portable schema.

DeepDolphin owns its data. Backends implement this interface; SQLite is the
default, PostgreSQL is supported by swapping the backend (the SQL uses `?`
placeholders which the Postgres backend renders as `%s`).
"""
from __future__ import annotations

import abc
from contextlib import contextmanager
from datetime import datetime, timezone


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


# Portable DDL. TEXT ids are uuid4 hex strings; timestamps are ISO-8601 UTC.
SCHEMA: list[str] = [
    """CREATE TABLE IF NOT EXISTS instances (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        engine TEXT NOT NULL,
        engine_version TEXT,
        status TEXT NOT NULL DEFAULT 'idle',
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        meta_json TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS tasks (
        id TEXT PRIMARY KEY,
        parent_id TEXT,
        root_id TEXT,
        name TEXT NOT NULL,
        engine TEXT,
        input_json TEXT NOT NULL,
        config_json TEXT,
        status TEXT NOT NULL,
        depth INTEGER NOT NULL DEFAULT 0,
        deadline REAL,
        error TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        meta_json TEXT,
        FOREIGN KEY(parent_id) REFERENCES tasks(id)
    )""",
    """CREATE TABLE IF NOT EXISTS subtasks (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        name TEXT NOT NULL,
        input_json TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        instance_id TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        meta_json TEXT,
        FOREIGN KEY(task_id) REFERENCES tasks(id)
    )""",
    """CREATE TABLE IF NOT EXISTS executions (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        subtask_id TEXT,
        instance_id TEXT,
        engine TEXT NOT NULL,
        engine_version TEXT,
        checkpoint_id TEXT,
        config_hash TEXT,
        input_hash TEXT,
        status TEXT NOT NULL,
        started_at TEXT,
        finished_at TEXT,
        error TEXT,
        output_json TEXT,
        meta_json TEXT,
        FOREIGN KEY(task_id) REFERENCES tasks(id)
    )""",
    """CREATE TABLE IF NOT EXISTS messages (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        sender TEXT NOT NULL,
        recipient TEXT,
        kind TEXT NOT NULL,
        payload_json TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(task_id) REFERENCES tasks(id)
    )""",
    """CREATE TABLE IF NOT EXISTS results (
        id TEXT PRIMARY KEY,
        task_id TEXT NOT NULL,
        subtask_id TEXT,
        execution_id TEXT,
        output_json TEXT,
        score REAL,
        meta_json TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(task_id) REFERENCES tasks(id)
    )""",
    """CREATE TABLE IF NOT EXISTS engine_versions (
        engine TEXT NOT NULL,
        version TEXT NOT NULL,
        checkpoint_id TEXT,
        config_hash TEXT,
        created_at TEXT NOT NULL,
        PRIMARY KEY (engine, version, checkpoint_id)
    )""",
    """CREATE TABLE IF NOT EXISTS resource_usage (
        id TEXT PRIMARY KEY,
        execution_id TEXT,
        instance_id TEXT,
        wall_ms REAL,
        cpu_ms REAL,
        tokens_in INTEGER DEFAULT 0,
        tokens_out INTEGER DEFAULT 0,
        peak_mem_mb REAL,
        steps INTEGER DEFAULT 0,
        meta_json TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(execution_id) REFERENCES executions(id)
    )""",
    """CREATE TABLE IF NOT EXISTS experiment_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment TEXT,
        level TEXT NOT NULL,
        message TEXT NOT NULL,
        payload_json TEXT,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS conversations (
        id TEXT PRIMARY KEY,
        title TEXT,
        mode TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS chat_messages (
        id TEXT PRIMARY KEY,
        conversation_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT,
        meta_json TEXT,
        created_at TEXT NOT NULL,
        FOREIGN KEY(conversation_id) REFERENCES conversations(id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_chat_messages_conv ON chat_messages(conversation_id)",
    """CREATE TABLE IF NOT EXISTS experiences (
        id TEXT PRIMARY KEY,
        conversation_id TEXT,
        task TEXT,
        task_json TEXT,
        category TEXT,
        mode TEXT,
        engine TEXT,
        model_version TEXT,
        dart_used INTEGER,
        dart_output_json TEXT,
        response TEXT,
        verified INTEGER,
        verification_method TEXT,
        user_feedback TEXT,
        feedback_label TEXT,
        compute_json TEXT,
        latency_ms REAL,
        failure_class TEXT,
        excluded INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_exp_created ON experiences(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_exp_conv ON experiences(conversation_id)",
    """CREATE TABLE IF NOT EXISTS memory_items (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        content TEXT NOT NULL,
        source TEXT,
        confidence REAL,
        approved INTEGER,
        provenance_json TEXT,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_mem_kind ON memory_items(kind)",
    """CREATE TABLE IF NOT EXISTS candidates (
        id TEXT PRIMARY KEY,
        component TEXT NOT NULL,
        base_checkpoint TEXT,
        candidate_path TEXT,
        dataset_version INTEGER,
        config_json TEXT,
        metrics_json TEXT,
        status TEXT,
        created_at TEXT NOT NULL
    )""",
    """CREATE TABLE IF NOT EXISTS experiments (
        id TEXT PRIMARY KEY,
        candidate_id TEXT,
        dataset_version INTEGER,
        config_json TEXT,
        hardware_json TEXT,
        train_seconds REAL,
        eval_json TEXT,
        promotion TEXT,
        created_at TEXT NOT NULL
    )""",
    "CREATE INDEX IF NOT EXISTS idx_tasks_root ON tasks(root_id)",
    "CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status)",
    "CREATE INDEX IF NOT EXISTS idx_subtasks_task ON subtasks(task_id)",
    "CREATE INDEX IF NOT EXISTS idx_exec_task ON executions(task_id)",
    "CREATE INDEX IF NOT EXISTS idx_results_task ON results(task_id)",
]


class Database(abc.ABC):
    """Minimal portable interface. SQL uses `?` placeholders."""

    placeholder = "?"

    @abc.abstractmethod
    def connect(self) -> None: ...

    @abc.abstractmethod
    def close(self) -> None: ...

    @abc.abstractmethod
    def execute(self, sql: str, params: tuple = ()): ...

    @abc.abstractmethod
    def executemany(self, sql: str, seq) -> None: ...

    @abc.abstractmethod
    def query(self, sql: str, params: tuple = ()) -> list[dict]: ...

    def query_one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def init_schema(self) -> None:
        for ddl in SCHEMA:
            self.execute(ddl)

    @contextmanager
    def transaction(self):
        self.execute("BEGIN")
        try:
            yield self
            self.execute("COMMIT")
        except Exception:
            self.execute("ROLLBACK")
            raise

    def _render(self, sql: str) -> str:
        return sql if self.placeholder == "?" else sql.replace("?", self.placeholder)