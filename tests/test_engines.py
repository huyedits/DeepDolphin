"""Engine interface + mock engine behaviour."""
from __future__ import annotations

import threading

from deepdolphin.engines.base import ExecutionContext, TaskSpec
from deepdolphin.engines.mock import MockEngine


def ctx():
    return ExecutionContext(instance_id="i", task_id="t", cancel=threading.Event())


def test_mock_chain():
    e = MockEngine()
    r = e.execute(TaskSpec(id="1", name="c", input={"op": "chain", "start": 7,
                                                    "ops": [["+", 3], ["*", 2]]}), ctx())
    assert r.ok and r.output["final"] == 20
    assert r.output["steps"] == [7, 10, 20]
    assert r.resource.steps == 2


def test_mock_echo_and_fail():
    e = MockEngine()
    assert e.execute(TaskSpec(id="1", name="e", input={"op": "echo", "value": 42}), ctx()).output == 42
    r = e.execute(TaskSpec(id="2", name="f", input={"op": "fail", "message": "x"}), ctx())
    assert not r.ok and "x" in r.error


def test_descriptor():
    d = MockEngine().describe()
    assert d.name == "mock" and d.version and d.checkpoint_id