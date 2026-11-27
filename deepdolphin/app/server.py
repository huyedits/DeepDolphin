"""DeepDolphin local web app (FastAPI).

Endpoints:
  GET  /                      chat UI
  GET  /api/health            Qwen/DART readiness + hardware
  GET  /api/metadata          authoritative identity + versions
  GET/POST /api/settings      inference settings
  GET  /api/conversations     list / create
  GET  /api/conversations/{id}
  POST /api/chat              SSE stream (baseline or augmented)
"""
from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..db import open_db
from .chat import ChatService
from .dart_tool import DARTTool
from .qwen import EngineNotAvailable, QwenEngine
from .settings import AppSettings
from ..learning.store import LearningStore

STATIC = Path(__file__).parent / "static"
_STATE: dict | None = None


def get_state() -> dict:
    global _STATE
    if _STATE is None:
        s = AppSettings.load()
        db = open_db(s.db_url)
        qwen = QwenEngine(s)
        dart = DARTTool(s.resolve_dart_dir(), device="cuda" if s.device == "auto" else s.device,
                        decode_mode=s.dart_decode)
        learning = LearningStore(db)
        _STATE = {"settings": s, "db": db, "qwen": qwen, "dart": dart, "learning": learning,
                  "chat": ChatService(s, db, qwen, dart, learning)}
    return _STATE


def hardware() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {"cuda": True, "device": torch.cuda.get_device_name(0),
                    "vram_total_gib": round(total / 2**30, 1),
                    "vram_free_gib": round(free / 2**30, 1)}
        return {"cuda": False, "device": "cpu"}
    except Exception as e:  # noqa: BLE001
        return {"cuda": False, "error": str(e)}


class ChatIn(BaseModel):
    conversation_id: str | None = None
    message: str
    mode: str = "augmented"


class ConvIn(BaseModel):
    title: str | None = None
    mode: str = "augmented"


class SettingsIn(BaseModel):
    mode: str | None = None
    max_new_tokens: int | None = None
    temperature: float | None = None
    thinking: bool | None = None


class FeedbackIn(BaseModel):
    conversation_id: str | None = None
    experience_id: str | None = None
    label: str
    text: str | None = None


class MemoryIn(BaseModel):
    kind: str
    content: str
    source: str = "user"
    confidence: float = 1.0
    approved: bool = True


class MemoryPatch(BaseModel):
    content: str | None = None
    approved: bool | None = None


def create_app() -> FastAPI:
    app = FastAPI(title="DeepDolphin", version="0.2.0")
    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        st = get_state()
        return {"hardware": hardware(), "qwen": st["qwen"].health(), "dart": st["dart"].health()}

    @app.get("/api/metadata")
    def metadata():
        st = get_state()
        return {"identity": st["chat"].identity(), "hardware": hardware(),
                "settings": st["settings"].public_dict()}

    @app.get("/api/settings")
    def get_settings():
        return get_state()["settings"].public_dict()

    @app.post("/api/settings")
    def set_settings(body: SettingsIn):
        s = get_state()["settings"]
        if body.mode in ("baseline", "augmented"):
            s.default_mode = body.mode
        if body.max_new_tokens is not None:
            s.max_new_tokens = max(16, min(4096, body.max_new_tokens))
        if body.temperature is not None:
            s.temperature = max(0.0, min(2.0, body.temperature))
        if body.thinking is not None:
            s.thinking = body.thinking
        return s.public_dict()

    @app.get("/api/conversations")
    def list_convs():
        return get_state()["chat"].list_conversations()

    @app.post("/api/conversations")
    def new_conv(body: ConvIn):
        return get_state()["chat"].create_conversation(body.title, body.mode)

    @app.get("/api/conversations/{cid}")
    def get_conv(cid: str):
        c = get_state()["chat"].get_conversation(cid)
        if not c:
            raise HTTPException(404, "conversation not found")
        return c

    @app.post("/api/chat")
    def chat(body: ChatIn, request: Request):
        st = get_state()
        chat_svc: ChatService = st["chat"]
        cid = body.conversation_id
        if not cid:
            cid = chat_svc.create_conversation(body.message[:60], body.mode)["id"]
        mode = body.mode if body.mode in ("baseline", "augmented") else st["settings"].default_mode

        def sse():
            yield f"data: {json.dumps({'type': 'conversation', 'conversation_id': cid})}\n\n"
            try:
                for ev in chat_svc.respond_stream(cid, body.message, mode):
                    yield f"data: {json.dumps(ev)}\n\n"
            except EngineNotAvailable as e:
                yield f"data: {json.dumps({'type': 'error', 'error': str(e)})}\n\n"
            except Exception as e:  # noqa: BLE001
                yield f"data: {json.dumps({'type': 'error', 'error': f'{type(e).__name__}: {e}'})}\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/qwen/load")
    def load_qwen():
        st = get_state()
        try:
            st["qwen"].load()
            return {"ok": True, **st["qwen"].metadata()}
        except EngineNotAvailable as e:
            return {"ok": False, "error": str(e)}

    # -- learning ------------------------------------------------------------
    @app.get("/api/learning/status")
    def learning_status():
        st = get_state()
        return st["learning"].stats()

    @app.post("/api/feedback")
    def feedback(body: FeedbackIn):
        st = get_state()
        lstore: LearningStore = st["learning"]
        eid = body.experience_id
        if not eid and body.conversation_id:
            row = st["db"].query_one(
                "SELECT id FROM experiences WHERE conversation_id=? ORDER BY created_at DESC LIMIT 1",
                (body.conversation_id,))
            eid = row["id"] if row else None
        if not eid:
            raise HTTPException(404, "no experience to attach feedback to")
        lstore.add_feedback(eid, body.label, body.text)
        return {"ok": True, "experience_id": eid}

    @app.post("/api/conversations/{cid}/exclude")
    def exclude(cid: str):
        get_state()["learning"].set_excluded(conversation_id=cid, excluded=True)
        return {"ok": True, "excluded": True}

    @app.post("/api/conversations/{cid}/include")
    def include(cid: str):
        get_state()["learning"].set_excluded(conversation_id=cid, excluded=False)
        return {"ok": True, "excluded": False}

    @app.get("/api/memory")
    def memory_list(kind: str | None = None, query: str | None = None):
        lstore: LearningStore = get_state()["learning"]
        rows = lstore.search_memory(query, 10) if query else lstore.list_memory(kind)
        return rows

    @app.post("/api/memory")
    def memory_add(body: MemoryIn):
        return get_state()["learning"].add_memory(body.kind, body.content, body.source,
                                                  body.confidence, body.approved)

    @app.patch("/api/memory/{mid}")
    def memory_patch(mid: str, body: MemoryPatch):
        get_state()["learning"].update_memory(mid, body.content, body.approved)
        return {"ok": True}

    @app.delete("/api/memory/{mid}")
    def memory_delete(mid: str):
        get_state()["learning"].delete_memory(mid)
        return {"ok": True}

    return app


app = create_app()