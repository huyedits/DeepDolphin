"""Conversation orchestration: Qwen (language) + optional DART (structured reasoning).

Every assistant message records whether DART actually ran, its structured output,
token counts, latency and mode. DART is never claimed when it did not run.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Iterator

from ..db.base import utcnow
from .router import decide

SYSTEM = """You are DeepDolphin, a local assistant.

Layers: Qwen3.6-35B-A3B handles natural language, conversation and response
generation. DART v1.0.0 is an OPTIONAL structured-reasoning module that handles
ONLY validated chain arithmetic (start 0-20, operands 0-9, 2-10 steps). DART is a
validated research prototype, not a general reasoning model.

Rules:
- Only say DART was used if a system message supplies a DART result.
- If DART is unavailable or the task is outside its scope, answer normally and
  do not claim DART was used.
- Do not invent details about your architecture, versions or benchmarks; use the
  provided metadata. Be concise and accurate.
"""


class ChatService:
    def __init__(self, settings, db, qwen, dart, learning=None):
        self.s = settings
        self.db = db
        self.qwen = qwen
        self.dart = dart
        self.learning = learning

    def _memory_context(self, user_text: str) -> str:
        if not self.learning:
            return ""
        hits = [m for m in self.learning.search_memory(user_text, k=3) if m.get("approved")]
        if not hits:
            return ""
        lines = "\n".join(f"- [{m['kind']}] {m['content']} (source: {m['source']})" for m in hits)
        return ("\n\nPersistent memory (user-approved/verified; separate from model knowledge, "
                "cite it as memory if used):\n" + lines)

    # -- metadata ------------------------------------------------------------
    def identity(self) -> dict:
        return {"name": "DeepDolphin", "version": "0.2.0",
                "layers": {"qwen": self.qwen.metadata(),
                           "dart": self.dart.metadata()},
                "modes": ["baseline", "augmented"]}

    def _system_prompt(self) -> str:
        q = self.qwen.metadata()
        d = self.dart.metadata()
        return (SYSTEM + f"\nMetadata: Qwen model={q['model_id']} dtype={q['dtype']} "
                f"device={q['device']}; DART version={d['version']} status={d['status']} "
                f"capabilities={d['capabilities']}.")

    # -- conversations -------------------------------------------------------
    def create_conversation(self, title: str | None = None, mode: str = "augmented") -> dict:
        cid = uuid.uuid4().hex
        now = utcnow()
        self.db.execute("INSERT INTO conversations(id,title,mode,created_at,updated_at) VALUES(?,?,?,?,?)",
                        (cid, title or "New chat", mode, now, now))
        return {"id": cid, "title": title or "New chat", "mode": mode, "created_at": now}

    def list_conversations(self) -> list[dict]:
        return self.db.query("SELECT * FROM conversations ORDER BY updated_at DESC LIMIT 100")

    def get_conversation(self, cid: str) -> dict | None:
        c = self.db.query_one("SELECT * FROM conversations WHERE id=?", (cid,))
        if not c:
            return None
        c["messages"] = self.db.query("SELECT * FROM chat_messages WHERE conversation_id=? ORDER BY created_at", (cid,))
        return c

    def history(self, cid: str, limit: int = 20) -> list[dict]:
        rows = self.db.query("SELECT role,content FROM chat_messages WHERE conversation_id=? ORDER BY created_at DESC LIMIT ?",
                             (cid, limit))
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def _save(self, cid, role, content, meta=None):
        self.db.execute("INSERT INTO chat_messages(id,conversation_id,role,content,meta_json,created_at) VALUES(?,?,?,?,?,?)",
                        (uuid.uuid4().hex, cid, role, content, json.dumps(meta or {}), utcnow()))
        self.db.execute("UPDATE conversations SET updated_at=? WHERE id=?", (utcnow(), cid))

    # -- response ------------------------------------------------------------
    def build_messages(self, cid: str, user_text: str, mode: str, route: dict, dart_out: dict | None):
        # Qwen's chat template requires exactly one system message at the start.
        system = self._system_prompt() + self._memory_context(user_text)
        if dart_out is not None:
            system += ("\n\nDART v1.0.0 produced this authoritative structured result: "
                       + json.dumps(dart_out) +
                       ". Use these exact intermediate results and final answer, and state that DART computed them.")
        msgs = [{"role": "system", "content": system}]
        msgs += self.history(cid)
        msgs.append({"role": "user", "content": user_text})
        return msgs

    def _record_experience(self, cid, task, mode, route, dart_out, response, latency, error=None):
        if not self.learning:
            return
        try:
            from ..data import domains
            verified = method = None
            category, task_json = "general", None
            if dart_out and route.get("task"):
                sol = domains.solve_arithmetic(route["task"])
                verified = (dart_out.get("final") == sol["final"])
                method = "deterministic_oracle"
                category, task_json = "arithmetic_chain", route["task"]
            self.learning.record_experience(
                conversation_id=cid, task=task, task_json=task_json, category=category,
                mode=mode, engine=("qwen+dart" if dart_out else "qwen"),
                model_version=self.qwen.metadata().get("model_id"),
                dart_used=dart_out is not None, dart_output=dart_out, response=response,
                verified=verified, verification_method=method,
                compute={"streamed": True}, latency_ms=latency,
                failure_class=("engine_error" if error else None))
        except Exception:
            pass

    def respond_stream(self, cid: str, user_text: str, mode: str = "augmented") -> Iterator[dict]:
        t0 = time.monotonic()
        self._save(cid, "user", user_text)
        route = {"dart": False, "reason": "baseline mode", "task": None}
        dart_out = None
        if mode == "augmented" and self.s.dart_enabled:
            route = decide(user_text, self.dart.available() or True)
            if route["dart"]:
                try:
                    dart_out = self.dart.run(route["task"])
                except Exception as e:  # noqa: BLE001
                    route = {"dart": False, "reason": f"DART error: {type(e).__name__}: {e}", "task": route["task"]}
        yield {"type": "meta", "mode": mode, "route": route,
               "dart_used": dart_out is not None, "dart_output": dart_out}
        msgs = self.build_messages(cid, user_text, mode, route, dart_out)
        parts = []
        try:
            for chunk in self.qwen.stream(msgs):
                parts.append(chunk)
                yield {"type": "token", "text": chunk}
        except Exception as e:  # noqa: BLE001
            meta = {"mode": mode, "dart_used": dart_out is not None, "dart_output": dart_out,
                    "route": route, "error": f"{type(e).__name__}: {e}"}
            self._save(cid, "assistant", "".join(parts), meta)
            self._record_experience(cid, user_text, mode, route, dart_out, "".join(parts),
                                    meta["latency_ms"], error=meta["error"])
            yield {"type": "error", "error": meta["error"]}
            return
        text = "".join(parts)
        latency = round((time.monotonic() - t0) * 1000, 1)
        meta = {"mode": mode, "dart_used": dart_out is not None, "dart_output": dart_out,
                "route": route, "latency_ms": latency}
        self._save(cid, "assistant", text, meta)
        self._record_experience(cid, user_text, mode, route, dart_out, text, latency)
        yield {"type": "done", **meta, "text": text}

    # -- non-streaming (benchmarks) -----------------------------------------
    def respond(self, cid: str, user_text: str, mode: str, max_new_tokens: int | None = None) -> dict:
        t0 = time.monotonic()
        route = {"dart": False, "reason": "baseline mode", "task": None}
        dart_out = None
        if mode == "augmented" and self.s.dart_enabled:
            route = decide(user_text, True)
            if route["dart"]:
                try:
                    dart_out = self.dart.run(route["task"])
                except Exception as e:  # noqa: BLE001
                    route = {"dart": False, "reason": f"DART error: {e}", "task": route["task"]}
        msgs = self.build_messages(cid, user_text, mode, route, dart_out)
        out = self.qwen.complete(msgs, max_new_tokens=max_new_tokens, temperature=0.0)
        return {"text": out["text"], "tokens_in": out["tokens_in"], "tokens_out": out["tokens_out"],
                "latency_ms": round((time.monotonic() - t0) * 1000, 1),
                "dart_used": dart_out is not None, "dart_output": dart_out, "route": route, "mode": mode}