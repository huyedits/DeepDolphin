"""DeepDolphin — independent multi-instance orchestration for reasoning engines."""

__version__ = "0.1.0"

from .config import Settings
from .db.base import Database
from .engines.base import (EngineDescriptor, EngineResult, ExecutionContext,
                           ReasoningEngine, TaskSpec)
from .orchestrator import ComputeBudget, Orchestrator, OrchestratorConfig

__all__ = [
    "__version__", "Settings", "Database", "TaskSpec", "ExecutionContext",
    "EngineResult", "EngineDescriptor", "ReasoningEngine", "Orchestrator",
    "OrchestratorConfig", "ComputeBudget",
]