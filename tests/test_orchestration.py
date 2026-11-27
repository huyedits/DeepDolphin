"""Concurrent execution, budgets, timeout, cancellation, recursion guard."""
from __future__ import annotations

import threading
import time

import pytest

from deepdolphin.db import open_db
from deepdolphin.engines.base import (EngineDescriptor, EngineResult,
                                      ReasoningEngine)
from deepdolphin.orchestrator import (ComputeBudget, Orchestrator,
                                      OrchestratorConfig, RecursionGuardError)

from deepdolphin.engines import default_registry


def make_orch(tmp_path, **cfg):
    db = open_db(f"sqlite:///{tmp_path / 'dd.db'}")
    conf = OrchestratorConfig(**cfg)
    budget = ComputeBudget(conf.budget_steps, conf.budget_tokens, conf.budget_wall_s)
    return Orchestrator(db, default_registry(), conf, budget)


class ProbeEngine(ReasoningEngine):
    def __init__(self, state):
        self.state = state
        self.descriptor = EngineDescriptor(name="probe", version="1.0")

    def execute(self, task, ctx):
        with self.state["lock"]:
            self.state["active"] += 1
            self.state["max"] = max(self.state["max"], self.state["active"])
        time.sleep(0.03)
        with self.state["lock"]:
            self.state["active"] -= 1
        return EngineResult(ok=True, output=task.input)


def test_concurrency_limit(tmp_path):
    orch = make_orch(tmp_path, max_concurrency=2)
    state = {"active": 0, "max": 0, "lock": threading.Lock()}
    orch.register_engine("probe", lambda: ProbeEngine(state))
    out = orch.run("batch", {"parts": [{"i": i} for i in range(8)]}, engine="probe")
    assert out["ok"]
    assert state["max"] <= 2, f"concurrency exceeded: {state['max']}"


def test_decomposition_and_aggregation(tmp_path):
    orch = make_orch(tmp_path, max_concurrency=4)
    parts = [{"op": "chain", "start": 1, "ops": [["+", i]]} for i in range(4)]
    out = orch.run("decomp", {"parts": parts}, engine="mock")
    assert out["ok"] and out["output"]["n"] == 4
    finals = [s["final"] for s in out["output"]["subtasks"]]
    assert finals == [1, 2, 3, 4]


def test_budget_exhaustion(tmp_path):
    # 1 step per subtask, budget 2 steps, serial execution
    orch = make_orch(tmp_path, max_concurrency=1, budget_steps=2, budget_tokens=10**9)
    parts = [{"op": "chain", "start": 0, "ops": [["+", 1]]} for _ in range(5)]
    out = orch.run("budget", {"parts": parts}, engine="mock")
    assert not out["ok"]
    ok = sum(1 for r in out["results"] if r["ok"])
    assert ok == 2, f"expected 2 under budget, got {ok}"


def test_timeout(tmp_path):
    orch = make_orch(tmp_path, task_timeout_s=0.2, max_concurrency=1)
    t0 = time.monotonic()
    out = orch.run("slow", {"op": "sleep", "seconds": 2.0}, engine="mock")
    assert time.monotonic() - t0 < 1.5
    assert out["status"] in ("failed", "cancelled") and not out["ok"]


def test_cancellation(tmp_path):
    orch = make_orch(tmp_path, max_concurrency=1, task_timeout_s=10)
    res = {}

    def go():
        res["r"] = orch.run("cancelme", {"op": "sleep", "seconds": 5.0}, engine="mock")

    th = threading.Thread(target=go)
    th.start()
    task_id = None
    for _ in range(200):
        rows = orch.db.query("SELECT id FROM tasks WHERE status='running'")
        if rows:
            task_id = rows[0]["id"]
            break
        time.sleep(0.01)
    assert task_id, "task never appeared as running"
    assert orch.cancel(task_id)
    th.join(timeout=5)
    assert res["r"]["status"] in ("cancelled", "failed")


def test_recursion_guard(tmp_path):
    orch = make_orch(tmp_path, max_depth=2)
    with pytest.raises(RecursionGuardError):
        orch.run("deep", {"op": "echo", "value": 1}, depth=3)


def test_persistence_of_run(tmp_path):
    orch = make_orch(tmp_path, max_concurrency=2)
    out = orch.run("persist", {"op": "chain", "start": 3, "ops": [["*", 2]]}, engine="mock")
    tid = out["task_id"]
    assert orch.db.query_one("SELECT * FROM tasks WHERE id=?", (tid,))["status"] == "done"
    assert orch.db.query("SELECT * FROM subtasks WHERE task_id=?", (tid,))
    execs = orch.db.query("SELECT * FROM executions WHERE task_id=?", (tid,))
    assert execs and execs[0]["engine_version"] == "1.0.0"
    assert execs[0]["input_hash"] and execs[0]["config_hash"]
    assert orch.db.query("SELECT * FROM resource_usage WHERE execution_id=?", (execs[0]["id"],))
    assert orch.db.query("SELECT * FROM results WHERE task_id=?", (tid,))

def test_many_subtasks_not_capped(tmp_path):
    # max_instances bounds concurrency, not lifetime executions: 100 subtasks
    # must all run with max_instances=64.
    orch = make_orch(tmp_path, max_concurrency=4, max_instances=64)
    parts = [{"op": "echo", "value": i} for i in range(100)]
    out = orch.run("many", {"parts": parts}, engine="mock")
    assert out["ok"] and out["output"]["n"] == 100
