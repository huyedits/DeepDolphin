"""Convert verified experiences into training examples (never unverified truth)."""
from __future__ import annotations

import json

from ..data import domains
from ..data.store import DatasetStore


def build_from_experiences(lstore, dstore: DatasetStore, min_confidence: float = 1.0) -> dict:
    """Only verified, non-excluded experiences. The expected answer is
    recomputed by the deterministic oracle, never taken from the model."""
    added = skipped = 0
    for exp in lstore.verified_experiences():
        try:
            tj = json.loads(exp.get("task_json") or "{}")
        except Exception:
            tj = {}
        if tj.get("type") != "chain_arithmetic":
            skipped += 1
            continue
        problem = {"start": int(tj["start"]), "ops": [[str(o), int(v)] for o, v in tj["ops"]]}
        sol = domains.solve_arithmetic(problem)
        ex = {
            "source": "experience",
            "domain": "arithmetic_chain",
            "difficulty": _difficulty(len(problem["ops"])),
            "question": f"Compute this chain left to right: start {problem['start']}, then "
                        + ", then ".join(f"{o} {v}" for o, v in problem["ops"]) + ". Final result?",
            "problem": problem,
            "candidate": {"final": sol["final"], "steps": sol["steps"]},
            "generator": {"name": "experience_pipeline", "version": "0.3.0",
                          "config": {"experience_id": exp["id"]}},
            "verification": {"method": "deterministic_oracle", "passed": True,
                             "confidence": 1.0, "validation": "verified"},
            "provenance": {"experience_id": exp["id"], "model_version": exp.get("model_version"),
                           "dart_used": bool(exp.get("dart_used"))},
        }
        dstore.add(ex)
        added += 1
    manifest = dstore.write_manifest({"pipeline": "experiences", "min_confidence": min_confidence})
    return {"added": added, "skipped": skipped, "dataset_version": manifest["version"]}


def _difficulty(steps: int) -> str:
    return "easy" if steps <= 3 else "medium" if steps <= 6 else "hard"