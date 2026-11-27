"""DeepDolphin CLI.

Orchestration:
  deepdolphin init | engines | run | status | tasks
Application:
  deepdolphin serve            launch the local chat app
  deepdolphin chat             terminal chat (baseline/augmented)
  deepdolphin doctor           hardware + model + DART readiness
  deepdolphin download-models  fetch Qwen + DART checkpoints
Benchmarks:
  deepdolphin bench controlled --n 20
  deepdolphin tbench validate --tasks DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from .config import Settings
from .db import open_db
from .engines import default_registry
from .orchestrator import ComputeBudget, Orchestrator, OrchestratorConfig


def _orchestrator(settings: Settings) -> Orchestrator:
    settings.ensure_dirs()
    db = open_db(settings.db_url)
    cfg = OrchestratorConfig(
        max_concurrency=settings.max_concurrency, max_depth=settings.max_depth,
        max_instances=settings.max_instances, task_timeout_s=settings.task_timeout_s,
        budget_steps=settings.budget_steps, budget_tokens=settings.budget_tokens,
        budget_wall_s=settings.budget_wall_s)
    orch = Orchestrator(db, default_registry(), cfg,
                        ComputeBudget(cfg.budget_steps, cfg.budget_tokens, cfg.budget_wall_s))
    if settings.dart_home and settings.dart_base_checkpoint and settings.dart_sim_checkpoint:
        from .engines.dart import DARTEngine

        def dart_factory():
            return DARTEngine(settings.dart_home, settings.dart_base_checkpoint,
                              settings.dart_sim_checkpoint, settings.dart_decoder_checkpoint,
                              slots=settings.dart_slots, max_train_len=settings.dart_max_train_len)
        orch.register_engine("dart", dart_factory)
    return orch


def _app_state(config: str | None):
    from .app.chat import ChatService
    from .app.dart_tool import DARTTool
    from .app.qwen import QwenEngine
    from .app.settings import AppSettings
    s = AppSettings.load(config)
    db = open_db(s.db_url)
    qwen = QwenEngine(s)
    dart = DARTTool(s.resolve_dart_dir(), device="cuda" if s.device == "auto" else s.device)
    return s, ChatService(s, db, qwen, dart)


def cmd_serve(args) -> int:
    if args.config:
        os.environ["DEEPDOLPHIN_APP_CONFIG"] = args.config
    import uvicorn
    uvicorn.run("deepdolphin.app.server:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_chat(args) -> int:
    s, chat = _app_state(args.config)
    mode = args.mode
    print(f"DeepDolphin chat — mode={mode}. Ctrl-D to exit. Model: {s.qwen_model}")
    cid = chat.create_conversation("terminal", mode)["id"]
    while True:
        try:
            text = input("\nyou> ").strip()
        except EOFError:
            print(); break
        if not text:
            continue
        print("bot> ", end="", flush=True)
        try:
            for ev in chat.respond_stream(cid, text, mode):
                if ev["type"] == "token":
                    print(ev["text"], end="", flush=True)
                elif ev["type"] == "done":
                    if ev.get("dart_used"):
                        print(f"\n  [DART used: {json.dumps(ev.get('dart_output'))}]", end="")
                    print()
                elif ev["type"] == "error":
                    print(f"\n[error] {ev['error']}")
        except Exception as e:  # noqa: BLE001
            print(f"\n[error] {type(e).__name__}: {e}")
    return 0


def cmd_doctor(args) -> int:
    from .app.settings import AppSettings
    s = AppSettings.load(args.config)
    report = {"deepdolphin_version": "0.2.0", "settings": s.public_dict()}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            report["hardware"] = {"cuda": True, "gpu": torch.cuda.get_device_name(0),
                                  "vram_total_gib": round(total / 2**30, 1),
                                  "vram_free_gib": round(free / 2**30, 1),
                                  "bf16_fits_35b": free / 2**30 > 72}
        else:
            report["hardware"] = {"cuda": False}
    except Exception as e:  # noqa: BLE001
        report["hardware"] = {"cuda": False, "error": str(e)}
    try:
        from huggingface_hub import snapshot_download
        p = snapshot_download(s.qwen_model, revision=s.qwen_revision, local_files_only=True)
        report["qwen"] = {"cached": True, "path": p}
    except Exception:
        report["qwen"] = {"cached": False, "note": "will download on first run (~70 GB)"}
    dd = s.resolve_dart_dir()
    report["dart"] = {"dir": dd, "available": bool(dd)}
    try:
        from .tbench.adapter import TBConfig, TerminalBenchAdapter
        report["tbench"] = TerminalBenchAdapter(TBConfig(tasks_dir=args.tbench_tasks or "")).check_environment()
    except Exception as e:  # noqa: BLE001
        report["tbench"] = {"error": str(e)}
    print(json.dumps(report, indent=2))
    return 0


def cmd_download(args) -> int:
    from .app.settings import AppSettings
    from huggingface_hub import snapshot_download
    s = AppSettings.load(args.config)
    print(f"Downloading Qwen {s.qwen_model} (large)…")
    p = snapshot_download(s.qwen_model, revision=s.qwen_revision)
    print("qwen ->", p)
    print(f"Downloading DART {s.dart_repo}…")
    d = snapshot_download(s.dart_repo, allow_patterns=["code/*.py", "checkpoints/*.safetensors", "config.json"])
    print("dart ->", d)
    return 0


def cmd_bench(args) -> int:
    s, chat = _app_state(args.config)
    if args.suite == "controlled":
        from .app.bench import run_benchmark
        run_benchmark(chat, s, n=args.n, seed=args.seed, out_dir=args.out)
        return 0
    print("unknown suite", args.suite)
    return 2


def cmd_tbench(args) -> int:
    from .tbench.adapter import TBConfig, TerminalBenchAdapter
    ad = TerminalBenchAdapter(TBConfig(tasks_dir=args.tasks))
    if args.action == "validate":
        print(json.dumps(ad.validate(), indent=2))
        return 0
    return 2


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="deepdolphin", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init")
    sub.add_parser("engines")
    r = sub.add_parser("run"); r.add_argument("--engine", default="mock"); r.add_argument("--name", default="task")
    r.add_argument("--input", default="{}"); r.add_argument("--input-file"); r.add_argument("--config", default="{}")
    s = sub.add_parser("status"); s.add_argument("task_id")
    t = sub.add_parser("tasks"); t.add_argument("--limit", type=int, default=20)

    sv = sub.add_parser("serve"); sv.add_argument("--config"); sv.add_argument("--host", default=None)
    sv.add_argument("--port", type=int, default=None)
    ch = sub.add_parser("chat"); ch.add_argument("--config"); ch.add_argument("--mode", default="augmented",
                                                                              choices=["baseline", "augmented"])
    dc = sub.add_parser("doctor"); dc.add_argument("--config"); dc.add_argument("--tbench-tasks", default=None)
    dl = sub.add_parser("download-models"); dl.add_argument("--config")
    b = sub.add_parser("bench"); b.add_argument("--config")
    bsub = b.add_subparsers(dest="suite", required=True)
    bc = bsub.add_parser("controlled"); bc.add_argument("--n", type=int, default=20)
    bc.add_argument("--seed", type=int, default=0); bc.add_argument("--out", default="bench_runs")
    tb = sub.add_parser("tbench"); tb.add_argument("--tasks", required=True)
    tsub = tb.add_subparsers(dest="action", required=True)
    tsub.add_parser("validate")

    args = p.parse_args(argv)
    if args.cmd == "init":
        st = Settings(); st.ensure_dirs(); db = open_db(st.db_url); print(f"initialized {st.db_url}"); db.close(); return 0
    if args.cmd in ("engines", "run", "status", "tasks"):
        orch = _orchestrator(Settings())
        if args.cmd == "engines":
            for name in orch.registry.names():
                d = orch.registry.descriptor(name)
                print(json.dumps({"engine": name, "version": d.version, "checkpoint_id": d.checkpoint_id}))
            return 0
        if args.cmd == "run":
            payload = json.load(open(args.input_file)) if args.input_file else json.loads(args.input)
            out = orch.run(args.name, payload, engine=args.engine, config=json.loads(args.config))
            print(json.dumps(out, indent=2, default=str)); return 0 if out["ok"] else 1
        if args.cmd == "status":
            print(json.dumps(orch.status(args.task_id), indent=2, default=str)); return 0
        if args.cmd == "tasks":
            print(json.dumps(orch.list_tasks(args.limit), indent=2, default=str)); return 0
    if args.cmd == "serve":
        return cmd_serve(args)
    if args.cmd == "chat":
        return cmd_chat(args)
    if args.cmd == "doctor":
        return cmd_doctor(args)
    if args.cmd == "download-models":
        return cmd_download(args)
    if args.cmd == "bench":
        return cmd_bench(args)
    if args.cmd == "tbench":
        return cmd_tbench(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())