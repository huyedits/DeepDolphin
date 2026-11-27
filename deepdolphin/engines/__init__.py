"""Engine registry. Engines are named plugins; the core never hardcodes one."""
from __future__ import annotations

from typing import Callable

from .base import EngineDescriptor, ReasoningEngine
from .mock import MockEngine


class EngineRegistry:
    """Maps a name -> factory. A factory returns a *fresh* ReasoningEngine, which
    is how per-execution isolation is achieved. Expensive engines may return a
    shared, internally-locked instance instead."""

    def __init__(self):
        self._factories: dict[str, Callable[[], ReasoningEngine]] = {}

    def register(self, name: str, factory: Callable[[], ReasoningEngine]) -> None:
        self._factories[name] = factory

    def has(self, name: str) -> bool:
        return name in self._factories

    def names(self) -> list[str]:
        return sorted(self._factories)

    def create(self, name: str) -> ReasoningEngine:
        if name not in self._factories:
            raise KeyError(f"engine {name!r} not registered (have: {self.names()})")
        return self._factories[name]()

    def descriptor(self, name: str) -> EngineDescriptor:
        return self.create(name).describe()


def default_registry() -> EngineRegistry:
    reg = EngineRegistry()
    reg.register("mock", lambda: MockEngine())
    return reg