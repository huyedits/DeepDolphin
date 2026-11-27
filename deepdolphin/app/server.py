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

STATIC = Path(__file__).parent / "static"
_STATE: dict | None = None


def get_state() -> dict:
    global _STATE
    if _STATE is None:
        s = AppSettings.load()
        db = open_db(s.db_url)
        qwen = QwenEngine(s)
        dart = DARTTool(s.resolve_dart_dir(), device="cuda" if s.device == "auto" else s.device)
        _STATE = {"settings": s, "db": db, "qwen": qwen, "dart": dart,
                  "chat": ChatService(s, db, qwen, dart)}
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

    return app


app = create_app()