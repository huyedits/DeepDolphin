# DeepDolphin Architecture

## Goal
An independent framework that coordinates multiple reasoning-engine instances
through one stable interface, with DART as an initial (optional) engine. It must
not depend on any other repository's internal layout.

## Layers

1. **`db`** — `Database` abstraction. `SQLiteBackend` (stdlib) is the default;
   `PostgresBackend` reuses the same portable SQL (`?` → `%s`). Schema lives in
   `db/base.py` and owns: instances, tasks, subtasks, executions, messages,
   results, engine_versions, resource_usage, experiment_logs.
2. **`engines`** — `ReasoningEngine` protocol (`describe`, `execute`, `health`,
   `cancel`). A registry maps names to factories, so engines are plugins. `mock`
   ships for tests; `dart` is loaded from a configurable runtime path.
3. **`orchestrator`** — policy: bounded concurrency, shared `ComputeBudget`,
   decomposition (`parts` → subtasks), aggregation, cancel/timeout, per-execution
   isolation, and `max_depth`/`max_instances` recursion guards.
4. **`cli`** — thin front-end over the orchestrator.

## Data flow
```
run(name, input, engine)
  → insert task
  → decompose into subtasks
  → ThreadPoolExecutor(max_concurrency):
        create fresh engine instance
        insert instance + execution(running)
        engine.execute(TaskSpec, ExecutionContext)
        record execution(result/error), resource_usage, result
  → aggregate → update task → return record
```

## Reproducibility record
Per execution: `engine`, `engine_version`, `checkpoint_id` (sha256 prefix),
`config_hash`, `input_hash`, `instance_id`, `started_at`/`finished_at`, `status`,
`error`, `output_json`; per resources: wall/cpu ms, tokens in/out, peak mem, steps.

## Safety invariants
- `depth > max_depth` → `RecursionGuardError` before any work.
- `instances_created > max_instances` → `RecursionGuardError`.
- budget exhausted → `BudgetExhaustedError` (or per-subtask failure).
- per-task deadline → hard timeout; `cancel(task_id)` sets the cooperative event.

## Extension points
- New engine: implement `ReasoningEngine`, register a factory.
- New backend: implement `Database`, add a URL scheme.
- New decomposer: provide inputs with `parts`, or subclass the orchestrator.