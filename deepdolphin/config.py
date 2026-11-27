"""Runtime settings. Everything is overridable by environment variables so the
framework carries no assumptions about where repositories or checkpoints live.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Settings:
    # Database (SQLite by default; swap to postgres:// later).
    db_url: str = field(default_factory=lambda: os.getenv(
        "DEEPDOLPHIN_DB", str(Path.cwd() / ".deepdolphin" / "deepdolphin.db")))

    # Where DART lives, if used. NO Symbio path is hardcoded; the operator tells
    # DeepDolphin where the DART runtime is (a directory containing model.py/sim.py).
    dart_home: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_HOME", ""))
    dart_base_checkpoint: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_BASE", ""))
    dart_sim_checkpoint: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_SIM", ""))
    dart_decoder_checkpoint: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_DEC", ""))
    dart_slots: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_DART_SLOTS", "14")))
    dart_max_train_len: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_DART_MAX_TRAIN_LEN", "10")))

    # Orchestration limits.
    max_concurrency: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_MAX_CONCURRENCY", "4")))
    max_depth: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_MAX_DEPTH", "2")))
    max_instances: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_MAX_INSTANCES", "64")))
    task_timeout_s: float = field(default_factory=lambda: float(os.getenv("DEEPDOLPHIN_TASK_TIMEOUT", "300")))
    budget_steps: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_BUDGET_STEPS", "1000000")))
    budget_tokens: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_BUDGET_TOKENS", "4000000")))
    budget_wall_s: float = field(default_factory=lambda: float(os.getenv("DEEPDOLPHIN_BUDGET_WALL", "7200")))

    def ensure_dirs(self) -> None:
        if self.db_url.startswith("sqlite:///"):
            Path(self.db_url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
        elif not self.db_url.startswith(("postgres://", "postgresql://")):
            Path(self.db_url).parent.mkdir(parents=True, exist_ok=True)