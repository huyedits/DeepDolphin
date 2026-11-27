"""Stable reasoning-engine interface. Engines are plugins; DART is one of them.

An engine receives a TaskSpec and an ExecutionContext and returns an
EngineResult. The orchestrator owns persistence, concurrency and budgets; the
engine owns computation only, so engines stay small, testable and swappable.
"""
from __future__ import annotations

import abc
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EngineDescriptor:
    name: str
    version: str
    checkpoint_id: str | None = None
    capabilities: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskSpec:
    id: str
    name: str
    input: Any
    config: dict[str, Any] = field(default_factory=dict)
    engine: str = "mock"
    checkpoint_id: str | None = None


@dataclass
class ResourceUsage:
    wall_ms: float = 0.0
    cpu_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    steps: int = 0
    peak_mem_mb: float = 0.0


@dataclass
class ExecutionContext:
    instance_id: str
    task_id: str
    depth: int = 0
    deadline: float | None = None          # time.monotonic() deadline
    cancel: threading.Event = field(default_factory=threading.Event)
    budget: Any = None                     # ComputeBudget | None
    config: dict[str, Any] = field(default_factory=dict)

    def cancelled(self) -> bool:
        return self.cancel.is_set()

    def expired(self) -> bool:
        return self.deadline is not None and time.monotonic() >= self.deadline

    def check_alive(self) -> None:
        if self.cancelled():
            raise CancelledError("cancelled by orchestrator")
        if self.expired():
            raise TimeoutError("execution deadline exceeded")


class EngineError(RuntimeError):
    pass


class CancelledError(EngineError):
    pass


@dataclass
class EngineResult:
    ok: bool
    output: Any = None
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    resource: ResourceUsage = field(default_factory=ResourceUsage)


class ReasoningEngine(abc.ABC):
    """Implement these five methods. `execute` is the only required one."""

    descriptor: EngineDescriptor

    def describe(self) -> EngineDescriptor:
        return self.descriptor

    @abc.abstractmethod
    def execute(self, task: TaskSpec, ctx: ExecutionContext) -> EngineResult:
        ...

    def cancel(self, task_id: str) -> bool:
        """Best-effort cooperative cancel hook (ctx.cancel is authoritative)."""
        return False

    def health(self) -> dict[str, Any]:
        return {"ok": True, "engine": self.descriptor.name, "version": self.descriptor.version}