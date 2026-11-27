# Multi-source synthetic data generation

DeepDolphin can generate training data with **Qwen** (language) and **DeepDolphin
/ DART** (structured), and every example must pass **independent verification**
before it can enter an accepted dataset.

## Sources and verification

| source | how generated | verification |
|---|---|---|
| Qwen | prompts → JSON problem + answer | deterministic oracle |
| DeepDolphin/DART | DART planner/simulator for arithmetic; BFS for planning | deterministic oracle / executable executor |
| human / external | imported | must match the verifier or be quarantined |
| unverifiable | any | **quarantined** (no automatic verifier) |

The verifier never trusts a generator's own answer. DART's wrong trajectories are
rejected exactly like anyone else's.

Domains: `arithmetic_chain` (left-to-right chains) and `blocks_world` (BFS plan
execution).

## Commands

```bash
deepdolphin data generate --source dart  --n 20 --difficulty medium --seed 12
deepdolphin data generate --source qwen  --n 2  --difficulty easy   --seed 3
deepdolphin data challenge --n 3            # adversarial: Qwen vs DART, disputes recorded
deepdolphin data cycle --n-dart 20 --n-qwen 2 --difficulty medium --train --approve auto
deepdolphin data stats
deepdolphin data approve --cycle-id <id>    # promote a candidate after review
deepdolphin data train --seed 0 --epochs 12
```

## Datasets

```
<data root>/
  datasets/{qwen,dart,human,external,rejected,disputed}/vNNNN.jsonl
  manifests/vNNNN.json          # counts, hashes, config, stats
  protected/test_hashes.json    # leakage guard
  cycle_reports/                # per-cycle JSON + markdown + candidates/
```

Every record keeps: source, domain, difficulty, generator config, verification
method/result, provenance, `canonical` fingerprint, dedup shingles, timestamps.

- **Dedup** keys on the *problem structure* (not the templated prose), so genuine
  variations are kept and superficial repeats are rejected.
- **Leakage guard**: a protected test hash set; matches are written to `rejected`.

## Cycle (10 steps)

identify weakness → select domain → generate (Qwen + DART) → verify → dedup/filter
→ add to versioned datasets → train candidate → evaluate → report → approval gate.
Candidates are **not** promoted automatically unless `--approve auto`.

## Honest limits

- The demonstration corpus is small; the candidate trainer is a small transformer
  on a few dozen examples and overfits (train acc 1.0 / val 0.18 in the demo).
  This proves the **data → verification → training** loop, not improved reasoning.
- `blocks_world` verification is executable, but Qwen generation is currently
  arithmetic-only.
- No reasoning improvement is claimed without held-out evaluation.