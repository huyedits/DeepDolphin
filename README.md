# DeepDolphin

**Independent multi-instance orchestration for reasoning engines.**

DeepDolphin coordinates multiple reasoning-engine *instances* — concurrent
execution, shared compute budgets, task decomposition, result aggregation,
cancellation/timeouts, and full execution provenance — behind one stable
engine interface. **DART** is its first supported engine, but it is a plugin, not
a dependency.

DeepDolphin is a **separate repository**. It does not import Symbio packages or
assume Symbio's directory layout, and it owns its own database.

## Install

```bash
cd DeepDolphin
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

Core is **stdlib-only**. Optional extras: `dart` (torch) and `postgres`
(psycopg2-binary).

## Quickstart

```bash
deepdolphin init
deepdolphin engines
deepdolphin run --engine mock \
  --input '{"op":"chain","start":7,"ops":[["+",3],["*",2],["-",4]]}'
deepdolphin tasks
```

Output records the task id, status, aggregated output, and budget snapshot;
`deepdolphin status <id>` shows subtasks, executions and resource usage.

## Architecture

```
CLI / library
   │
   ▼
Orchestrator ── EngineRegistry ── ReasoningEngine plugins (mock, dart, ...)
   │                                   │
   │  concurrency, budgets,            │  task → result
   │  decomposition, aggregation,      │
   │  cancel/timeout, recursion guard  │
   ▼                                   ▼
Database (SQLite now, Postgres later)
  tasks · subtasks · executions · instances · messages · results
  engine_versions · resource_usage · experiment_logs
```

### Reasoning-engine interface

Every engine implements `deepdolphin.engines.base.ReasoningEngine`:

| method | purpose |
|---|---|
| `describe()` | name, version, checkpoint id, capabilities |
| `execute(task, ctx)` | run one task; return `EngineResult(ok, output, error, metadata, resource)` |
| `health()` | optional liveness probe |
| `cancel(task_id)` | optional cooperative cancel hook |

`ctx` carries the instance id, deadline, cancellation event, and shared budget.
The engine owns computation only — the orchestrator owns persistence and policy.

### Orchestration guarantees

- **Concurrency**: bounded by `max_concurrency`; each execution gets a **fresh
  engine instance** (isolation) or a locked shared instance.
- **Budgets**: a shared, thread-safe `ComputeBudget` (steps/tokens/wall time);
  exhaustion is a hard stop.
- **Decomposition**: inputs carrying `parts: [...]` fan out into subtasks;
  results aggregate into `{subtasks, n, all_ok}`.
- **Cancel / timeout**: a per-task `Event` + deadline; engines call
  `ctx.check_alive()` cooperatively, and the orchestrator enforces a hard
  timeout on each future.
- **Recursion guard**: `max_depth` and `max_instances` make uncontrolled instance
  spawning an explicit error, not a resource leak.

### Reproducibility

Every execution row stores: engine, engine version, checkpoint hash, config hash,
input hash, instance id, status, timestamps, and error. `resource_usage` stores
wall/cpu ms, tokens in/out, peak memory, and steps. Given these, an execution can
be reconstructed.

## DART integration (optional)

Point DeepDolphin at a DART runtime — no Symbio path is assumed:

```bash
export DEEPDOLPHIN_DART_HOME=/path/to/dart          # contains model.py sim.py data.py
export DEEPDOLPHIN_DART_BASE=/path/to/hybrid_long2.pt
export DEEPDOLPHIN_DART_SIM=/path/to/sim_long.pt
export DEEPDOLPHIN_DART_DEC=/path/to/dec_long.pt
deepdolphin run --engine dart --input '{"start":7,"ops":[["+",3],["*",2]]}'
```

The adapter imports the runtime by path (never a hardcoded repository), builds
the plan-required DART pipeline, and returns `{results, simulation, consistency}`.

## Tests

```bash
pytest -q
```

Covers repository independence (core imports without Symbio/DART), database
persistence, concurrent execution with a concurrency cap, budgets, cancellation,
timeouts and the recursion guard.

## Storage backends

`DEEPDOLPHIN_DB` accepts `sqlite:///path.db` (default) or
`postgres://user:pass@host/db` (install the `postgres` extra). The `Database`
abstraction keeps SQL portable (`?` placeholders are rendered to `%s` for
PostgreSQL).

## License

Apache-2.0. See `LICENSE`.