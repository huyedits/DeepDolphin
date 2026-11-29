# DeepDolphin

## Install DeepDolphin

**Linux / macOS**

```bash
curl -fsSL https://raw.githubusercontent.com/huyedits/DeepDolphin/main/setup.sh | bash
```

**Windows (PowerShell)**

```powershell
iwr -UseB https://raw.githubusercontent.com/huyedits/DeepDolphin/main/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Installs the dependency-free core, fetches the weights, and finishes with a real
certified repair:

```
status: solved   consistent: true   certified_minimal: true
```

Add the PyTorch backend with `... | bash -s -- --full` (Linux/macOS) or
`install.ps1 -Full` (Windows). MLX is optional and macOS-arm64 only.

- Full guide: [INSTALL.md](INSTALL.md)
- Platform matrix: [docs/PLATFORMS.md](docs/PLATFORMS.md)
- Weights: [Hugging Face](https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART)

Then:

```bash
deepdolphin-ddp repair --file examples/theory.json
deepdolphin-ddp try --model audit --version v0001 --tasks 4
deepdolphin-ddp serve --port 8077 --connector mock
```


**Independent multi-instance orchestration for reasoning engines.**

Weights: **[DeepDolphin-DART v1.0](https://huggingface.co/HuyEdits/DeepDolphin-DART)** on Hugging Face
(`safetensors` + `pt`) — a **validated research prototype**, not a finished
general-purpose reasoning model.

## Application — chat with it

DeepDolphin is also a local conversational app: **Qwen3.6-35B-A3B** for language,
**DART v1.0.0** for validated chain arithmetic, and DeepDolphin for orchestration.

```bash
pip install -e ".[app]"
deepdolphin download-models      # Qwen (~70 GB) + DART (~0.4 GB)
deepdolphin doctor               # hardware / model / DART readiness
deepdolphin serve                # http://127.0.0.1:7860
```

- **Baseline (Qwen)** and **Augmented (+DART)** modes.
- Streaming chat, persistent history, settings, and a **DART inspector** showing
  whether DART actually ran and its structured output.
- The app reports its own identity/versions from metadata, not from the model's
  guesses.
- Docs: [quick start](docs/QUICKSTART.md) · [troubleshooting](docs/TROUBLESHOOTING.md).

**Honest scope.** DART handles only chain arithmetic (start 0–20, operands 0–9,
2–10 steps). Requests outside that envelope are answered by Qwen alone and are
never attributed to DART. Terminal-Bench integration is scaffolded and refuses
to run without Docker; DART is not expected to improve shell-task benchmarks.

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

Reference weights: **[DeepDolphin-DART v1.0](https://huggingface.co/HuyEdits/DeepDolphin-DART)**
(`safetensors` recommended, `pt` for compatibility). **DART v1.0 is a validated
research prototype** scoped to synthetic chain arithmetic — not a general-purpose
reasoning model, and not for production.

## Benchmarks (DART engine)

Reference weights: [DeepDolphin-DART v1.0](https://huggingface.co/HuyEdits/DeepDolphin-DART),
a validated research prototype (not a general-purpose reasoning model).
Reproduce with `python bench.py` in the model repo (5 seeds, n=256, exact-match).

| band | decoder-only | planner-only | simulator-only | full DART |
|---|---|---|---|---|
| ID 2–10 | 0.000 | 0.003 | 0.849 ± 0.024 | **0.801 ± 0.020** |
| OOD 11–14 | 0.000 | 0.000 | 0.019 ± 0.007 | 0.013 ± 0.004 |

In-distribution, the world model is the primary reasoner (0.849) and the decoder
is a faithful plan-copier (oracle plan-copy 1.000). Length extrapolation to
11–14 fails (per-sample exact trajectory 0.039) — an open problem, not a solved
one. Full per-length and plan-variant results are in the model card.

**Speed** (MI300X, `bench_speed.py`): **138.8 ms/chain at batch 1 → 1.2 ms/chain
at batch 128 (850.7 chains/s)**. Decode dominates (90 of ~172 ms at batch 32);
peak VRAM **0.33 GiB** — the model is tiny and latency-bound, not compute-bound.

## Framework benchmark

Orchestration scaling from the terminal (`python tools/bench_orchestrator.py`):
200 subtasks, mock engine with 5 ms latency, **including all DB writes**.

| concurrency | wall (s) | subtasks/s | efficiency |
|---|---|---|---|
| 1 | 1.045 | 191.3 | 96% |
| 2 | 0.527 | 379.2 | 95% |
| 4 | 0.272 | 734.0 | 92% |
| 8 | 0.139 | 1442.2 | 90% |

Near-linear scaling; full output in `tools/BENCH_ORCHESTRATOR.md`.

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

## Synthetic training data (multi-source)

Qwen and DeepDolphin can both generate training data; **every example must pass an
independent deterministic verifier** (oracle / executable executor) before it is
accepted. Unverifiable examples are quarantined, duplicates are rejected by
problem structure, and a protected hash set blocks leakage.

```bash
deepdolphin data cycle --n-dart 20 --n-qwen 2 --difficulty medium --train --approve auto
deepdolphin data stats
```

See [docs/DATA.md](docs/DATA.md). No reasoning improvement is claimed; the training
step demonstrates the reproducible data→train loop only.

## Continual learning

Experiences → verified examples → component training → evaluation gate →
explicit promotion/rollback. Memory is a separate, inspectable subsystem, and the
regression suite guards against forgetting and cost regressions.

```bash
deepdolphin learn status
deepdolphin learn dataset
deepdolphin learn train --component dart_decoder --steps 300
deepdolphin learn promote --candidate <id> --approve
deepdolphin learn rollback --component dart_decoder
deepdolphin learn schedule --policy n_examples --n 50
```

See [docs/LEARNING.md](docs/LEARNING.md). Promotion is never automatic, and no
reasoning improvement is claimed without held-out evaluation.

### DART decoder latency

The reported latency regression was a **cold-start measurement artifact**; warm
latency is unchanged (~139 ms). Length-aware decoding (stop after the L required
tokens) is an explicit optimisation: **~105 ms (−25%) with identical outputs**,
configured via `DEEPDOLPHIN_DART_DECODE=length` (default) or `standard`. The
candidate checkpoint was not promoted; the stable checkpoint is retained. See
[docs/LATENCY_INVESTIGATION.md](docs/LATENCY_INVESTIGATION.md) and
`tools/profile_decoder_latency.py`.

## Scene reasoning (non-DART)

`deepdolphin scenes` is a separate, from-scratch testbed for object/spatial
reasoning DART does not cover: grids, object tables, counting, cell lookup,
nearest object, and relative positions. Answers are deterministic oracle outputs;
evaluation uses fresh seeds, a memorisation probe, and a contamination check.

On 180 held-out scenes, a 1.86M-parameter model trained on 24k scenes reaches
**0.722 exact match** (matched random init: 0.000); fresh entropy draws give
**0.694** and **0.667** (four draws span 0.667–0.728).
`nearest` remains weak (~0.23). This is a synthetic in-distribution result, not a
vision or general-reasoning claim, and DART v1.0.0 is untouched.

See [docs/SCENES.md](docs/SCENES.md) for the protocol, results, limitations, and
reproduction commands.

## DART v2 research track

Separate from the frozen v1.0.0. Milestone 1 replaces the fixed 14-slot thought
canvas with a recurrent latent rollout, then tests lengths 2–10 → 11–40 (the
exact wall where v1 falls from 0.676 to 0.039). Stages 1–3 (Qwen latent
alignment, multi-domain verified data, PRM judge) are design-only; see
[docs/V2.md](docs/V2.md).

```bash
python -m deepdolphin.v2.latent_rollout train --steps 20000 --out bench_runs/v2
python -m deepdolphin.v2.latent_rollout eval --ckpt bench_runs/v2/latent_rollout_0.pt --max-len 40
```
