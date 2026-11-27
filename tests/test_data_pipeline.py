"""Data pipeline tests: independent verification, rejection, dedup, leakage, provenance."""
from __future__ import annotations

import random

from deepdolphin.data import domains
from deepdolphin.data.adversarial import run_challenges
from deepdolphin.data.store import DatasetStore
from deepdolphin.data.verify import verify_example


def test_arithmetic_oracle_accepts_correct_and_rejects_wrong():
    p = {"domain": "arithmetic_chain", "difficulty": "easy",
         "problem": {"start": 7, "ops": [["+", 3], ["*", 2]]},
         "question": "start 7 + 3 * 2"}
    good = dict(p, candidate={"final": 20, "steps": [10, 20]})
    bad = dict(p, candidate={"final": 13})
    assert verify_example(good)["passed"] is True
    assert verify_example(bad)["passed"] is False


def test_blocks_world_executor():
    rng = random.Random(0)
    p = domains.make_blocks(rng, "easy")
    ref = dict(p, candidate={"plan": p["reference_plan"]})
    assert verify_example(ref)["passed"] is True
    # deliberately broken plan (swap the first move with a no-op)
    broken = dict(p, candidate={"plan": [{"block": "Z", "to": "table"}]})
    assert verify_example(broken)["passed"] is False


def test_dedup_and_leakage(tmp_path):
    store = DatasetStore(str(tmp_path))
    ex = {"source": "dart", "domain": "arithmetic_chain", "difficulty": "easy",
          "question": "Compute this chain: start 7 plus 3 times 2", "problem": {"start": 7, "ops": [["+", 3], ["*", 2]]},
          "candidate": {"final": 20}, "verification": {"method": "deterministic_oracle", "passed": True}}
    a = store.add(dict(ex))
    b = store.add(dict(ex))
    assert a["bucket"] == "dart"
    assert b["bucket"] == "rejected" and "duplicate" in b["bucket_reason"]

    store.set_protected(["Compute this chain: start 7 plus 3 times 2"])
    c = store.add(dict(ex, question="Compute this chain: start 7 plus 3 times 2"))
    assert c["bucket"] == "rejected" and "leakage" in c["bucket_reason"]


def test_quarantine_without_verifier(tmp_path):
    store = DatasetStore(str(tmp_path))
    ex = {"source": "qwen", "domain": "freeform", "difficulty": "easy",
          "question": "Explain the sea", "candidate": {"final": 1},
          "verification": {"method": "none", "passed": None}}
    out = store.add(ex)
    assert out["bucket"] == "disputed" and "quarantine" in out["bucket_reason"]


class _CorrectDart:
    def run(self, task):
        acc = task["start"]
        for sym, v in task["ops"]:
            acc = acc + v if sym == "+" else acc - v if sym == "-" else acc * v
        return {"final": acc}


class _WrongQwen:
    def complete(self, messages, **kw):
        return {"text": "The final answer is: 999999", "tokens_in": 1, "tokens_out": 1}


def test_adversarial_records_disagreement(tmp_path):
    store = DatasetStore(str(tmp_path))
    recs = run_challenges(store, _WrongQwen(), _CorrectDart(), n=3, seed=1, difficulty="easy")
    assert len(recs) == 3
    assert all(r["verdict"]["dart_correct"] for r in recs)
    assert all(not r["verdict"]["qwen_correct"] for r in recs)
    assert all(r["disagreement"] for r in recs)
    # only DART's correct examples are accepted; Qwen's wrong ones are not stored as accepted
    st = store.stats()
    assert st["buckets"]["dart"]["count"] == 3
    assert st["buckets"]["qwen"]["count"] == 0