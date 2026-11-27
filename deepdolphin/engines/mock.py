"""Deterministic mock engine — used by tests and as a reference adapter.

Supported inputs:
  {"op": "echo",  "value": <anything>}
  {"op": "chain", "start": int, "ops": [["+"|"-"|"*", int], ...]}
  {"op": "decompose", "parts": [<input>, ...]}   # hint for the orchestrator
  {"op": "sleep", "seconds": float}
  {"op": "fail",  "message": str}
"""
from __future__ import annotations

import time

from .base import (EngineDescriptor, EngineResult, ExecutionContext,
                   ReasoningEngine, ResourceUsage, TaskSpec)

OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}


class MockEngine(ReasoningEngine):
    def __init__(self, latency_s: float = 0.0):
        self.latency_s = latency_s
        self.descriptor = EngineDescriptor(
            name="mock", version="1.0.0", checkpoint_id="mock-v1",
            capabilities=["echo", "chain", "sleep", "fail"],
            meta={"deterministic": True})

    def execute(self, task: TaskSpec, ctx: ExecutionContext) -> EngineResult:
        t0 = time.monotonic()
        usage = ResourceUsage()
        try:
            inp = task.input if isinstance(task.input, dict) else {"op": "echo", "value": task.input}
            op = inp.get("op", "echo")
            if self.latency_s:
                self._sleep(self.latency_s, ctx)
            if op == "echo":
                out = inp.get("value")
            elif op == "chain":
                acc = int(inp["start"])
                steps = [acc]
                for sym, val in inp["ops"]:
                    ctx.check_alive()
                    acc = OPS[sym](acc, int(val))
                    steps.append(acc)
                    usage.steps += 1
                out = {"steps": steps, "final": acc}
            elif op == "sleep":
                self._sleep(float(inp.get("seconds", 1.0)), ctx)
                out = {"slept": inp.get("seconds", 1.0)}
            elif op == "fail":
                raise RuntimeError(inp.get("message", "requested failure"))
            else:
                raise ValueError(f"unknown mock op {op!r}")
            usage.wall_ms = (time.monotonic() - t0) * 1000
            return EngineResult(ok=True, output=out, resource=usage,
                                metadata={"op": op, "engine": "mock"})
        except Exception as e:
            usage.wall_ms = (time.monotonic() - t0) * 1000
            return EngineResult(ok=False, error=f"{type(e).__name__}: {e}", resource=usage,
                                metadata={"op": (task.input or {}).get("op") if isinstance(task.input, dict) else None})

    @staticmethod
    def _sleep(seconds: float, ctx: ExecutionContext) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ctx.check_alive()
            time.sleep(min(0.02, max(0.0, end - time.monotonic())))