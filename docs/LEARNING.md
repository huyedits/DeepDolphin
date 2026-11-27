# Continual learning

DeepDolphin can accumulate verified experience, train candidate checkpoints, gate
them on independent evaluation, and promote or roll back — without modifying the
deployed checkpoint in place.

```
experience ──► verified dataset ──► component trainer ──► candidate
                                                          │
                              protected regression + validation
                                                          │
                                pass? ──no──► rejected (kept for inspection)
                                  │yes
                             explicit approval ──► promote (versioned) ──► rollback
```

## 1. Experience collection

Every interactive chat turn records an **experience**: task, category, mode,
engine, model version, whether DART ran, DART structured output, response,
verified outcome (when DART produced a verifiable result), latency, compute, and
failure classification.

- User feedback is stored in separate columns (`feedback_label`, `user_feedback`)
  and is **never** treated as verification.
- Conversations can be excluded (`POST /api/conversations/{id}/exclude`), and
  `learn prune --days N` enforces retention.
- Not every interaction is training data: only `verified=1` experiences are used.

## 2. Persistent memory

A separate store (`memory_items`) for facts, preferences, project context,
procedures and outcomes. Retrieval is keyword-based and injected into the prompt
under an explicit **"Persistent memory (user-approved/verified; separate from
model knowledge)"** heading, so it is distinguishable from model knowledge.
Full CRUD via `learn memory` and `/api/memory`.

## 3. Verified dataset

`learn dataset` converts verified experiences into examples. The expected answer
is **recomputed by the deterministic oracle**, never copied from the model.
Records carry source, provenance, verification method, confidence, validation
status, category and model version. Unverified examples are skipped/quarantined;
the existing dedup and protected-leakage guards still apply.

## 4. Independent trainers

| component | status |
|---|---|
| `dart_decoder` | **implemented and run** (decoder-only fine-tune on verified chains) |
| `qwen_adapter` | **implemented** (LoRA via peft; smoke-tested 1 step; requires manual evaluation) |
| `dart_planner` / `dart_simulator` / `dart_evaluator` | registered, explicitly unavailable in this build |

Components are never trained simultaneously; each produces its own candidate file.

## 5. Evaluation gate

`learn train` evaluates a candidate on the **protected regression suite**
(easy/medium/hard, seeded, excluded from training via the leakage guard) and
compares it to the current stable checkpoint. Checks: per-category accuracy,
overall delta, and **inference-cost regression** (latency > stable × 1.5 by
default → fail). Sampling is seeded and warmup samples are discarded for a fair,
reproducible comparison.

## 6. Promotion / rollback

`learn promote --candidate <id> --approve` requires `--approve` **and**
`passed=true`. It writes a new versioned `stable_vN.pt` (copy, never overwrite)
and records history. `learn rollback --component dart_decoder` restores the
previous version. The frozen DART v1.0.0 files are never modified.

## 7. Scheduler

`learn schedule --policy manual|n_examples|interval|gap` returns a recommendation
only. Training is always explicit, so it never interrupts active inference.

## 8. Experiment tracking

Every training run records: dataset version, config, base/candidate checkpoints,
duration, hardware, evaluation, and promotion decision (`experiments` table).
Candidate metrics are stored with the candidate.

## 9. Safety invariants

- No in-place modification of a deployed checkpoint.
- Only verified experiences become training examples; expected answers come from
  the deterministic oracle.
- Evaluation criteria live in code/config; the model cannot modify them.
- The protected regression suite is excluded from training.
- Promotion requires explicit human approval.

## Demonstrated in this build

- 30 experiences recorded (29 verified, 1 unverified by the oracle).
- `dart_decoder` candidate: +3.3pp accuracy but **+140% latency** → **blocked**
  by the cost-regression check (not promoted).
- Identical-decoder candidates: promotion v1 → v2 → rollback to v1 (approval
  enforced).
- `qwen_adapter`: LoRA 1-step smoke succeeded; candidate marked "manual
  evaluation required".
- 33 tests pass.

**Not claimed:** improved reasoning. The only measured tradeoff was
accuracy-vs-latency, and the gate rejected it.
## Reused from Symbio (vetted patterns)

| Symbio source | What was taken | Why it matters here |
|---|---|---|
| `symbio/cuda_lora.py` | `lora_target_modules()` (bare peft names, MLX paths still work) and prompt-masked `encode()` that can never mask a whole row | a fully-masked row trains on nothing and can produce a NaN loss |
| `bench/harness.py` | gold/null self-check before trusting a suite (reference answers ~100%, degenerate answers ~0%) | a broken or leaky checker is caught without running a model |
| `bench/harness.py` | grade the mode the product actually serves | the CLI now defaults to `--decode length`, matching `DEEPDOLPHIN_DART_DECODE=length`; `standard` remains available for comparison |
| `symbio/learn.py` | correction signals are user feedback, not verification | kept in the separate `feedback_*` columns; never training truth |

`learn train` runs the self-check first and aborts on a broken suite. The check
recomputes answers from the deterministic oracle and never trusts stored ones.
