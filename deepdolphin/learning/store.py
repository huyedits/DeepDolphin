"""Continual-learning persistence: experiences, memory, candidates, experiments."""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timedelta, timezone


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _toks(s: str):
    return set(re.findall(r"[a-z0-9]+", (s or "").lower()))


class LearningStore:
    def __init__(self, db):
        self.db = db

    # -- experiences ---------------------------------------------------------
    def record_experience(self, *, conversation_id, task, task_json, category, mode, engine,
                          model_version, dart_used, dart_output, response, verified,
                          verification_method, compute, latency_ms, failure_class=None) -> dict:
        eid = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO experiences(id,conversation_id,task,task_json,category,mode,engine,"
            "model_version,dart_used,dart_output_json,response,verified,verification_method,"
            "compute_json,latency_ms,failure_class,excluded,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,?)",
            (eid, conversation_id, task, json.dumps(task_json, default=str), category, mode, engine,
             model_version, 1 if dart_used else 0, json.dumps(dart_output, default=str),
             response, None if verified is None else (1 if verified else 0),
             verification_method, json.dumps(compute or {}, default=str), latency_ms,
             failure_class, utcnow()))
        return {"id": eid}

    def list_experiences(self, include_excluded=False, limit=500):
        q = "SELECT * FROM experiences"
        if not include_excluded:
            q += " WHERE excluded=0"
        q += " ORDER BY created_at DESC LIMIT ?"
        return self.db.query(q, (limit,))

    def verified_experiences(self):
        return self.db.query("SELECT * FROM experiences WHERE excluded=0 AND verified=1 ORDER BY created_at")

    def set_excluded(self, conversation_id=None, experience_id=None, excluded=True):
        if conversation_id:
            self.db.execute("UPDATE experiences SET excluded=? WHERE conversation_id=?",
                            (1 if excluded else 0, conversation_id))
        if experience_id:
            self.db.execute("UPDATE experiences SET excluded=? WHERE id=?",
                            (1 if excluded else 0, experience_id))

    def prune(self, retention_days: int):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat(timespec="milliseconds")
        self.db.execute("DELETE FROM experiences WHERE excluded=0 AND created_at <= ?", (cutoff,))

    def add_feedback(self, experience_id: str, label: str, text: str | None = None):
        # subjective, kept separate from "verified"
        self.db.execute("UPDATE experiences SET feedback_label=?, user_feedback=? WHERE id=?",
                        (label, text, experience_id))

    # -- memory --------------------------------------------------------------
    def add_memory(self, kind: str, content: str, source: str = "user", confidence: float = 1.0,
                   approved: bool = True, provenance: dict | None = None) -> dict:
        mid = uuid.uuid4().hex
        now = utcnow()
        self.db.execute(
            "INSERT INTO memory_items(id,kind,content,source,confidence,approved,provenance_json,"
            "created_at,updated_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (mid, kind, content, source, confidence, 1 if approved else 0,
             json.dumps(provenance or {}, default=str), now, now))
        return {"id": mid}

    def list_memory(self, kind: str | None = None):
        if kind:
            return self.db.query("SELECT * FROM memory_items WHERE kind=? ORDER BY updated_at DESC", (kind,))
        return self.db.query("SELECT * FROM memory_items ORDER BY updated_at DESC")

    def search_memory(self, query: str, k: int = 5):
        qt = _toks(query)
        if not qt:
            return []
        scored = []
        for row in self.list_memory():
            score = len(qt & _toks(row["content"]))
            if score:
                scored.append((score, row))
        scored.sort(key=lambda x: (-x[0], x[1]["updated_at"]))
        return [r for _, r in scored[:k]]

    def update_memory(self, mid: str, content: str | None = None, approved: bool | None = None):
        if content is not None:
            self.db.execute("UPDATE memory_items SET content=?, updated_at=? WHERE id=?",
                            (content, utcnow(), mid))
        if approved is not None:
            self.db.execute("UPDATE memory_items SET approved=?, updated_at=? WHERE id=?",
                            (1 if approved else 0, utcnow(), mid))

    def delete_memory(self, mid: str):
        self.db.execute("DELETE FROM memory_items WHERE id=?", (mid,))

    # -- candidates / experiments -------------------------------------------
    def create_candidate(self, component, base_checkpoint, candidate_path, dataset_version,
                         config, status="trained") -> dict:
        cid = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO candidates(id,component,base_checkpoint,candidate_path,dataset_version,"
            "config_json,metrics_json,status,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (cid, component, base_checkpoint, candidate_path, dataset_version,
             json.dumps(config, default=str), None, status, utcnow()))
        return {"id": cid}

    def update_candidate(self, cid, *, metrics=None, status=None):
        if metrics is not None:
            self.db.execute("UPDATE candidates SET metrics_json=? WHERE id=?",
                            (json.dumps(metrics, default=str), cid))
        if status is not None:
            self.db.execute("UPDATE candidates SET status=? WHERE id=?", (status, cid))

    def get_candidate(self, cid):
        return self.db.query_one("SELECT * FROM candidates WHERE id=?", (cid,))

    def list_candidates(self):
        return self.db.query("SELECT * FROM candidates ORDER BY created_at DESC")

    def record_experiment(self, candidate_id, dataset_version, config, hardware, train_seconds,
                          eval_result, promotion) -> dict:
        xid = uuid.uuid4().hex
        self.db.execute(
            "INSERT INTO experiments(id,candidate_id,dataset_version,config_json,hardware_json,"
            "train_seconds,eval_json,promotion,created_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (xid, candidate_id, dataset_version, json.dumps(config, default=str),
             json.dumps(hardware, default=str), train_seconds,
             json.dumps(eval_result, default=str), promotion, utcnow()))
        return {"id": xid}

    def stats(self):
        return {
            "experiences": self.db.query_one("SELECT count(*) c FROM experiences WHERE excluded=0")["c"],
            "excluded": self.db.query_one("SELECT count(*) c FROM experiences WHERE excluded=1")["c"],
            "verified": self.db.query_one("SELECT count(*) c FROM experiences WHERE excluded=0 AND verified=1")["c"],
            "memory": self.db.query_one("SELECT count(*) c FROM memory_items")["c"],
            "candidates": self.db.query_one("SELECT count(*) c FROM candidates")["c"],
            "experiments": self.db.query_one("SELECT count(*) c FROM experiments")["c"],
        }