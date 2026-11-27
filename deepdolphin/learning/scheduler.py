"""Learning scheduler: recommendations only; never runs training implicitly.

Policies: manual | n_examples | interval | gap. Training is explicit (`--run` is
handled by the caller) so it never interrupts active inference unexpectedly.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone


def recommend(store, config: dict) -> dict:
    policy = config.get("policy", "manual")
    stats = store.stats()
    out = {"policy": policy, "trigger": False, "reason": "", "stats": stats}

    if policy == "manual":
        out["reason"] = "manual: no automatic trigger"
        return out

    if policy == "n_examples":
        need = int(config.get("n", 50))
        out["trigger"] = stats["verified"] >= need
        out["reason"] = f"verified examples {stats['verified']} / {need}"
        return out

    if policy == "interval":
        hours = float(config.get("hours", 24))
        rows = store.db.query("SELECT created_at FROM experiments ORDER BY created_at DESC LIMIT 1")
        if not rows:
            out["trigger"] = True; out["reason"] = "no experiments yet"
            return out
        last = datetime.fromisoformat(rows[0]["created_at"])
        elapsed = (datetime.now(timezone.utc) - last).total_seconds() / 3600
        out["trigger"] = elapsed >= hours
        out["reason"] = f"{elapsed:.1f}h since last experiment (interval {hours}h)"
        return out

    if policy == "gap":
        target = float(config.get("target", 0.9))
        rows = store.db.query("SELECT eval_json FROM experiments ORDER BY created_at DESC LIMIT 1")
        if not rows or not rows[0]["eval_json"]:
            out["reason"] = "no evaluation history"; return out
        ev = json.loads(rows[0]["eval_json"])
        acc = (ev.get("candidate") or {}).get("overall")
        out["trigger"] = acc is not None and acc < target
        out["reason"] = f"last candidate overall {acc} vs target {target}"
        return out

    out["reason"] = f"unknown policy {policy}"
    return out