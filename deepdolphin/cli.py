"""DeepDolphin CLI.

  deepdolphin init
  deepdolphin engines
  deepdolphin run --engine mock --input '{"op":"chain","start":7,"ops":[["+",3],["*",2]]}'
  deepdolphin run --engine dart --input '{"start":7,"ops":[["+",3],["*",2]]}'
  deepdolphin status <task_id>
  deepdolphin tasks
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import Settings
from .db import open_db
from .engines import default_registry
from .orchestrator import ComputeBudget, Orchestrator, OrchestratorConfig


def _build(settings: Settings) -> Orchestrator:
    settings.ensure_dirs()
    db = open_db(settings.db_url)
    reg = default_registry()
    cfg = OrchestratorConfig(
        max_concurrency=settings.max_concurrency, max_depth=settings.max_depth,
        max_instances=settings.max_instances, task_timeout_s=settings.task_timeout_s,
        budget_steps=settings.budget_steps, budget_tokens=settings.budget_tokens,
        budget_wall_s=settings.budget_wall_s)
    budget = ComputeBudget(cfg.budget_steps, cfg.budget_tokens, cfg.budget_wall_s)
    orch = Orchestrator(db, reg, cfg, budget)
    if settings.dart_home and settings.dart_base_checkpoint and settings.dart_sim_checkpoint:
        from .engines.dart import DARTEngine

        def dart_factory():
            return DARTEngine(settings.dart_home, settings.dart_base_checkpoint,
                              settings.dart_sim_checkpoint, settings.dart_decoder_checkpoint,
                              slots=settings.dart_slots,
                              max_train_len=settings.dart_max_train_len)
        orch.register_engine("dart", dart_factory)
    return orch


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="deepdolphin", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create the database and schema")
    sub.add_parser("engines", help="list registered engines")
    r = sub.add_parser("run", help="run a task")
    r.add_argument("--engine", default="mock")
    r.add_argument("--name", default="task")
    r.add_argument("--input", default="{}", help="JSON input")
    r.add_argument("--input-file", default=None)
    r.add_argument("--config", default="{}")
    s = sub.add_parser("status", help="show one task")
    s.add_argument("task_id")
    t = sub.add_parser("tasks", help="list recent tasks")
    t.add_argument("--limit", type=int, default=20)

    args = p.parse_args(argv)
    if args.cmd == "init":
        st = Settings(); st.ensure_dirs(); db = open_db(st.db_url)
        print(f"initialized {st.db_url}"); db.close(); return 0

    orch = _build(Settings())
    if args.cmd == "engines":
        for name in orch.registry.names():
            d = orch.registry.descriptor(name)
            print(json.dumps({"engine": name, "version": d.version,
                              "checkpoint_id": d.checkpoint_id,
                              "capabilities": d.capabilities}))
        return 0
    if args.cmd == "run":
        payload = json.load(open(args.input_file)) if args.input_file else json.loads(args.input)
        cfg = json.loads(args.config)
        out = orch.run(args.name, payload, engine=args.engine, config=cfg)
        print(json.dumps(out, indent=2, default=str))
        return 0 if out["ok"] else 1
    if args.cmd == "status":
        print(json.dumps(orch.status(args.task_id), indent=2, default=str)); return 0
    if args.cmd == "tasks":
        print(json.dumps(orch.list_tasks(args.limit), indent=2, default=str)); return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())