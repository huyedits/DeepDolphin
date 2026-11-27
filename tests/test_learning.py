"""Continual-learning tests: experiences, memory, dataset, promotion gate, rollback."""
from __future__ import annotations

import json
from pathlib import Path

from deepdolphin.data.store import DatasetStore
from deepdolphin.db import open_db
from deepdolphin.learning import promotion, scheduler
from deepdolphin.learning.dataset import build_from_experiences
from deepdolphin.learning.store import LearningStore


def _store(tmp_path):
    db = open_db(f"sqlite:///{tmp_path / 'learn.db'}")
    return db, LearningStore(db)


def _experience(ls, start=7, ops=(("+", 3), ("*", 2))):
    return ls.record_experience(
        conversation_id="c1", task="start 7 + 3 * 2", task_json={"type": "chain_arithmetic",
        "start": start, "ops": [[o, v] for o, v in ops]}, category="arithmetic_chain",
        mode="augmented", engine="qwen+dart", model_version="qwen", dart_used=True,
        dart_output={"final": 20}, response="20", verified=True,
        verification_method="deterministic_oracle", compute={"tokens_out": 3}, latency_ms=10.0)


def test_experience_record_exclude_prune(tmp_path):
    db, ls = _store(tmp_path)
    e1 = _experience(ls)
    assert ls.stats()["experiences"] == 1 and ls.stats()["verified"] == 1
    ls.set_excluded(conversation_id="c1", excluded=True)
    assert ls.stats()["experiences"] == 0 and ls.stats()["excluded"] == 1
    ls.set_excluded(conversation_id="c1", excluded=False)
    assert ls.stats()["experiences"] == 1
    ls.prune(0)  # everything older than now
    assert ls.stats()["experiences"] == 0


def test_memory_crud_and_search(tmp_path):
    db, ls = _store(tmp_path)
    m = ls.add_memory("preference", "User prefers metric units", source="user", approved=True)
    ls.add_memory("fact", "Project uses ROCm on MI300X", source="user")
    assert ls.search_memory("metric units")[0]["id"] == m["id"]
    ls.update_memory(m["id"], content="User prefers metric units and Celsius")
    assert "Celsius" in ls.list_memory("preference")[0]["content"]
    ls.delete_memory(m["id"])
    assert ls.list_memory("preference") == []


def test_dataset_only_verified(tmp_path):
    db, ls = _store(tmp_path)
    _experience(ls)
    # unverified experience must not become an example
    ls.record_experience(conversation_id="c2", task="unverified", task_json={"type": "chain_arithmetic",
        "start": 1, "ops": [["+", 1], ["*", 2]]}, category="arithmetic_chain", mode="baseline",
        engine="qwen", model_version="qwen", dart_used=False, dart_output=None, response="?",
        verified=None, verification_method=None, compute={}, latency_ms=1.0)
    ds = DatasetStore(str(tmp_path / "data"))
    out = build_from_experiences(ls, ds)
    assert out["added"] == 1
    assert ds.stats()["buckets"]["experience"]["count"] == 1


def test_promotion_requires_approval_and_pass(tmp_path):
    db, ls = _store(tmp_path)
    cdir = tmp_path / "ckpt"; cdir.mkdir()
    cand_path = cdir / "candidate.pt"; cand_path.write_bytes(b"weights")
    c = ls.create_candidate("dart_decoder", None, str(cand_path), 1, {"seed": 0})
    ls.update_candidate(c["id"], metrics={"passed": False}, status="evaluated")
    assert promotion.promote(ls, str(tmp_path), c["id"], approve=True)["ok"] is False
    ls.update_candidate(c["id"], metrics={"passed": True}, status="evaluated")
    assert promotion.promote(ls, str(tmp_path), c["id"], approve=False)["ok"] is False
    out = promotion.promote(ls, str(tmp_path), c["id"], approve=True)
    assert out["ok"] and Path(out["stable"]).exists()


def test_rollback(tmp_path):
    db, ls = _store(tmp_path)
    cdir = tmp_path / "ckpt"; cdir.mkdir()
    for i in range(2):
        p = cdir / f"c{i}.pt"; p.write_bytes(b"w")
        c = ls.create_candidate("dart_decoder", None, str(p), 1, {})
        ls.update_candidate(c["id"], metrics={"passed": True}, status="evaluated")
        assert promotion.promote(ls, str(tmp_path), c["id"], approve=True)["ok"]
    assert promotion.current_stable(str(tmp_path), "dart_decoder").endswith("stable_v2.pt")
    assert promotion.rollback(ls, str(tmp_path), "dart_decoder")["ok"]
    assert promotion.current_stable(str(tmp_path), "dart_decoder").endswith("stable_v1.pt")


def test_scheduler_n_examples(tmp_path):
    db, ls = _store(tmp_path)
    _experience(ls)
    assert scheduler.recommend(ls, {"policy": "n_examples", "n": 2})["trigger"] is False
    assert scheduler.recommend(ls, {"policy": "n_examples", "n": 1})["trigger"] is True
    assert scheduler.recommend(ls, {"policy": "manual"})["trigger"] is False