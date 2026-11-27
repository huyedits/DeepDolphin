"""Checkpoint promotion and rollback. Never modifies a deployed checkpoint in place."""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def component_dir(base: str, component: str) -> Path:
    d = Path(base) / "checkpoints" / component
    d.mkdir(parents=True, exist_ok=True)
    return d


def stable_info(base: str, component: str) -> dict:
    p = component_dir(base, component) / "stable.json"
    if not p.exists():
        return {"current": None, "history": []}
    return json.loads(p.read_text())


def current_stable(base: str, component: str) -> str | None:
    return stable_info(base, component).get("current")


def promote(store, base: str, candidate_id: str, approve: bool) -> dict:
    cand = store.get_candidate(candidate_id)
    if not cand:
        return {"ok": False, "reason": "candidate not found"}
    metrics = json.loads(cand.get("metrics_json") or "{}")
    if not approve:
        return {"ok": False, "reason": "explicit approval required; not promoted"}
    if not metrics.get("passed"):
        return {"ok": False, "reason": "evaluation did not pass; not promoted", "metrics": metrics}
    d = component_dir(base, cand["component"])
    version = 1 + len([p for p in d.glob("stable_v*.pt")])
    dst = d / f"stable_v{version}.pt"
    shutil.copy(cand["candidate_path"], dst)          # copy, never move/overwrite
    info = stable_info(base, cand["component"])
    info["history"].append({"version": version, "path": str(dst), "candidate_id": candidate_id,
                            "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "metrics": metrics})
    info["current"] = str(dst)
    (d / "stable.json").write_text(json.dumps(info, indent=2))
    store.update_candidate(candidate_id, status="promoted")
    return {"ok": True, "stable": str(dst), "version": version, "history_len": len(info["history"])}


def rollback(store, base: str, component: str) -> dict:
    d = component_dir(base, component)
    info = stable_info(base, component)
    if len(info.get("history", [])) < 2:
        return {"ok": False, "reason": "no previous stable checkpoint to roll back to"}
    info["history"].pop()
    prev = info["history"][-1]
    info["current"] = prev["path"]
    (d / "stable.json").write_text(json.dumps(info, indent=2))
    return {"ok": True, "rolled_back_to": prev["path"], "version": prev["version"]}