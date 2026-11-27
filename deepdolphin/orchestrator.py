"""Multi-instance orchestration.

Responsibilities: concurrency limits, shared compute budget, task decomposition
and assignment, result aggregation, cancellation/timeout, per-execution
isolation (a fresh engine per execution), and an explicit recursion/instance
guard so instances cannot spawn unboundedly.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Callable

from .db.base import Database, utcnow
from .engines.base import (EngineResult, ExecutionContext, ReasoningEngine,
                           ResourceUsage, TaskSpec)
from .engines import EngineRegistry, default_registry


def _hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


class ComputeBudget:
    """Thread-safe shared budget. Exhaustion is a hard stop."""

    def __init__(self, steps: int, tokens: int, wall_s: float):
        self.limit = {"steps": steps, "tokens": tokens, "wall_s": wall_s}
        self.used = {"steps": 0, "tokens": 0, "wall_s": 0.0}
        self._lock = threading.Lock()

    def consume(self, steps: int = 0, tokens: int = 0, wall_s: float = 0.0) -> None:
        with self._lock:
            self.used["steps"] += steps
            self.used["tokens"] += tokens
            self.used["wall_s"] += wall_s

    def exhausted(self) -> bool:
        with self._lock:
            return (self.used["steps"] >= self.limit["steps"]
                    or self.used["tokens"] >= self.limit["tokens"]
                    or self.used["wall_s"] >= self.limit["wall_s"])

    def snapshot(self) -> dict:
        with self._lock:
            return {"limit": dict(self.limit), "used": dict(self.used)}


@dataclass
class OrchestratorConfig:
    max_concurrency: int = 4
    max_depth: int = 2
    max_instances: int = 64
    task_timeout_s: float = 300.0
    budget_steps: int = 1_000_000
    budget_tokens: int = 4_000_000
    budget_wall_s: float = 7200.0
    isolation: str = "per-execution"     # fresh engine per execution


class RecursionGuardError(RuntimeError):
    pass


class BudgetExhaustedError(RuntimeError):
    pass


class Orchestrator:
    def __init__(self, db: Database, registry: EngineRegistry | None = None,
                 config: OrchestratorConfig | None = None,
                 budget: ComputeBudget | None = None):
        self.db = db
        self.registry = registry or default_registry()
        self.config = config or OrchestratorConfig()
        self.budget = budget or ComputeBudget(self.config.budget_steps,
                                              self.config.budget_tokens,
                                              self.config.budget_wall_s)
        self._cancels: dict[str, threading.Event] = {}
        self._guards = threading.Lock()
        self._active_instances = 0

    # -- registration --------------------------------------------------------
    def register_engine(self, name: str, factory: Callable[[], ReasoningEngine]) -> None:
        self.registry.register(name, factory)

    # -- public API ----------------------------------------------------------
    def run(self, name: str, input: Any, engine: str = "mock",
            config: dict | None = None, depth: int = 0,
            parent_id: str | None = None) -> dict:
        if depth > self.config.max_depth:
            raise RecursionGuardError(
                f"max_depth {self.config.max_depth} exceeded (depth={depth})")
        if self.budget.exhausted():
            raise BudgetExhaustedError("compute budget exhausted before start")

        config = config or {}
        task_id = uuid.uuid4().hex
        root_id = parent_id or task_id
        now = utcnow()
        deadline = time.monotonic() + self.config.task_timeout_s
        cancel = threading.Event()
        with self._guards:
            self._cancels[task_id] = cancel
        self.db.execute(
            "INSERT INTO tasks(id,parent_id,root_id,name,engine,input_json,config_json,status,"
            "depth,deadline,created_at,updated_at,meta_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (task_id, parent_id, root_id, name, engine, json.dumps(input, default=str),
             json.dumps(config, default=str), "running", depth, deadline, now, now,
             json.dumps({"slots": self.config.max_concurrency})))

        parts = input.get("parts") if isinstance(input, dict) and isinstance(input.get("parts"), list) else None
        subtask_inputs = parts if parts else [input]
        subtasks = []
        for i, sin in enumerate(subtask_inputs):
            sid = uuid.uuid4().hex
            subtasks.append((sid, sin))
            self.db.execute(
                "INSERT INTO subtasks(id,task_id,name,input_json,status,created_at,updated_at) "
                "VALUES(?,?,?,?,?,?,?)",
                (sid, task_id, f"{name}#{i}", json.dumps(sin, default=str), "pending", now, now))

        results = []
        with ThreadPoolExecutor(max_workers=max(1, self.config.max_concurrency)) as pool:
            futures = {pool.submit(self._execute_subtask, task_id, sid, name, sin, engine,
                                   config, depth, deadline, cancel): sid
                       for sid, sin in subtasks}
            for fut, sid in futures.items():
                remaining = max(0.1, deadline - time.monotonic())
                try:
                    results.append(fut.result(timeout=remaining))
                except FutureTimeout:
                    cancel.set()
                    results.append({"subtask_id": sid, "ok": False, "error": "timeout",
                                    "output": None, "resource": ResourceUsage()})
                except Exception as e:  # keep other subtasks running
                    results.append({"subtask_id": sid, "ok": False,
                                    "error": f"{type(e).__name__}: {e}",
                                    "output": None, "resource": ResourceUsage()})

        ok = all(r["ok"] for r in results)
        status = "done" if ok else ("cancelled" if cancel.is_set() else "failed")
        if len(results) == 1:
            aggregate = results[0]["output"]
        else:
            aggregate = {"subtasks": [r["output"] for r in results],
                         "n": len(results), "all_ok": ok}
        self.db.execute("UPDATE tasks SET status=?, updated_at=?, error=? WHERE id=?",
                        (status, utcnow(), None if ok else "; ".join(
                            r["error"] for r in results if r["error"]), task_id))
        self.db.execute(
            "INSERT INTO results(id,task_id,output_json,score,meta_json,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (uuid.uuid4().hex, task_id, json.dumps(aggregate, default=str),
             1.0 if ok else 0.0, json.dumps({"engine": engine}), utcnow()))
        self._log("orchestrator", "info", f"task {name} {status}",
                  {"task_id": task_id, "n": len(results)})
        with self._guards:
            self._cancels.pop(task_id, None)
        return {"task_id": task_id, "status": status, "ok": ok,
                "output": aggregate, "results": results,
                "budget": self.budget.snapshot()}

    def cancel(self, task_id: str) -> bool:
        ev = self._cancels.get(task_id)
        if ev:
            ev.set()
            return True
        return False

    def status(self, task_id: str) -> dict | None:
        t = self.db.query_one("SELECT * FROM tasks WHERE id=?", (task_id,))
        if not t:
            return None
        t["subtasks"] = self.db.query("SELECT * FROM subtasks WHERE task_id=?", (task_id,))
        t["executions"] = self.db.query("SELECT * FROM executions WHERE task_id=?", (task_id,))
        return t

    def list_tasks(self, limit: int = 50) -> list[dict]:
        return self.db.query("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,))

    # -- internals -----------------------------------------------------------
    def _execute_subtask(self, task_id, subtask_id, name, sin, engine_name,
                         config, depth, deadline, cancel) -> dict:
        # max_instances bounds *concurrent* instances, not lifetime executions
        with self._guards:
            self._active_instances += 1
            over = self._active_instances > self.config.max_instances
            if over:
                self._active_instances -= 1
        if over:
            raise RecursionGuardError(f"max_instances {self.config.max_instances} exceeded")
        try:
            return self._execute_subtask_inner(task_id, subtask_id, name, sin, engine_name,
                                              config, depth, deadline, cancel)
        finally:
            with self._guards:
                self._active_instances -= 1

    def _execute_subtask_inner(self, task_id, subtask_id, name, sin, engine_name,
                               config, depth, deadline, cancel) -> dict:
        ctx = ExecutionContext(instance_id=uuid.uuid4().hex, task_id=task_id, depth=depth,
                               deadline=deadline, cancel=cancel, budget=self.budget, config=config)
        engine = self.registry.create(engine_name)          # fresh instance (isolation)
        desc = engine.describe()
        spec = TaskSpec(id=subtask_id, name=name, input=sin, config=config,
                        engine=engine_name, checkpoint_id=desc.checkpoint_id)
        exec_id = uuid.uuid4().hex
        started = utcnow()
        self.db.execute(
            "INSERT INTO instances(id,name,engine,engine_version,status,created_at,updated_at) "
            "VALUES(?,?,?,?,?,?,?)",
            (ctx.instance_id, f"{engine_name}-{ctx.instance_id[:8]}", engine_name,
             desc.version, "busy", started, started))
        self.db.execute(
            "INSERT INTO executions(id,task_id,subtask_id,instance_id,engine,engine_version,"
            "checkpoint_id,config_hash,input_hash,status,started_at,meta_json) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (exec_id, task_id, subtask_id, ctx.instance_id, engine_name, desc.version,
             desc.checkpoint_id, _hash(config), _hash(sin), "running", started,
             json.dumps({"depth": depth})))
        self.db.execute("UPDATE subtasks SET status=?, instance_id=?, updated_at=? WHERE id=?",
                        ("running", ctx.instance_id, started, subtask_id))

        t0 = time.monotonic()
        if self.budget.exhausted():
            res = EngineResult(ok=False, error="compute budget exhausted")
        else:
            try:
                res = engine.execute(spec, ctx)
            except Exception as e:
                res = EngineResult(ok=False, error=f"{type(e).__name__}: {e}")
        wall_ms = (time.monotonic() - t0) * 1000
        res.resource.wall_ms = res.resource.wall_ms or wall_ms
        self.budget.consume(steps=res.resource.steps,
                            tokens=res.resource.tokens_in + res.resource.tokens_out,
                            wall_s=res.resource.wall_ms / 1000.0)

        finished = utcnow()
        self.db.execute(
            "UPDATE executions SET status=?,finished_at=?,error=?,output_json=? WHERE id=?",
            ("ok" if res.ok else "failed", finished, res.error,
             json.dumps(res.output, default=str), exec_id))
        self.db.execute(
            "INSERT INTO resource_usage(id,execution_id,instance_id,wall_ms,cpu_ms,tokens_in,"
            "tokens_out,peak_mem_mb,steps,meta_json,created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, exec_id, ctx.instance_id, res.resource.wall_ms, res.resource.cpu_ms,
             res.resource.tokens_in, res.resource.tokens_out, res.resource.peak_mem_mb,
             res.resource.steps, json.dumps(res.metadata, default=str), finished))
        self.db.execute(
            "INSERT INTO results(id,task_id,subtask_id,execution_id,output_json,score,meta_json,created_at) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, task_id, subtask_id, exec_id,
             json.dumps(res.output, default=str), 1.0 if res.ok else 0.0, None, finished))
        self.db.execute("UPDATE subtasks SET status=?, updated_at=? WHERE id=?",
                        ("done" if res.ok else "failed", finished, subtask_id))
        self.db.execute("UPDATE instances SET status=?, updated_at=? WHERE id=?",
                        ("idle", finished, ctx.instance_id))
        return {"subtask_id": subtask_id, "ok": res.ok, "output": res.output,
                "error": res.error, "resource": res.resource, "execution_id": exec_id}

    def _log(self, experiment: str, level: str, message: str, payload: dict | None = None):
        self.db.execute(
            "INSERT INTO experiment_logs(experiment,level,message,payload_json,created_at) "
            "VALUES(?,?,?,?,?)",
            (experiment, level, message, json.dumps(payload or {}, default=str), utcnow()))