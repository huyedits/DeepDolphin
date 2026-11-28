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
from pathlib import Path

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


def cmd_data(args) -> int:
    from .app.settings import AppSettings
    from .data.store import DatasetStore
    s = AppSettings.load(args.config)
    root = os.getenv("DEEPDOLPHIN_DATA", str(Path.home() / ".deepdolphin" / "data"))
    store = DatasetStore(root, dedup_threshold=args.dedup)

    if args.action == "stats":
        print(json.dumps(store.stats(), indent=2)); return 0
    if args.action == "approve":
        p = Path(args.out) / "candidates" / f"{args.cycle_id}.json"
        if not p.exists():
            print(f"no candidate {args.cycle_id}"); return 2
        rec = json.loads(p.read_text()); rec["approved"] = True; rec["reviewed_by"] = "human"
        p.write_text(json.dumps(rec, indent=2)); print(json.dumps(rec, indent=2)); return 0

    def dart():
        from .app.dart_tool import DARTTool
        return DARTTool(s.resolve_dart_dir(), device="cuda" if s.device == "auto" else s.device)

    def qwen():
        from .app.qwen import QwenEngine
        q = QwenEngine(s); q.load(); return q

    if args.action == "generate":
        if args.source == "dart":
            from .data.generators import DARTGenerator
            exs = DARTGenerator(dart()).generate(args.n, args.domain, args.difficulty, args.seed)
        elif args.source == "qwen":
            from .data.generators import QwenGenerator
            exs = QwenGenerator(qwen()).generate(args.n, args.domain, args.difficulty, args.seed)
        else:
            print("source must be dart or qwen"); return 2
        for ex in exs:
            store.add(ex)
        print(json.dumps(store.stats(), indent=2)); return 0

    if args.action == "challenge":
        from .data.adversarial import run_challenges
        recs = run_challenges(store, qwen(), dart(), n=args.n, seed=args.seed, difficulty=args.difficulty)
        print(json.dumps(recs, indent=2)); return 0

    if args.action == "cycle":
        from .data.cycle import run_cycle
        rep = run_cycle(store, dart(), qwen() if args.n_qwen else None,
                        domain=args.domain, n_dart=args.n_dart, n_qwen=args.n_qwen,
                        difficulty=args.difficulty, weakness=args.weakness, seed=args.seed,
                        train=args.train, approve=args.approve, out_dir=args.out)
        print(json.dumps({k: rep[k] for k in ("cycle_id", "generated", "accepted", "rejected",
                                               "disputed", "dataset_version", "approval")}, indent=2))
        return 0

    if args.action == "train":
        from .data.train import train_on_store
        print(json.dumps(train_on_store(store, seed=args.seed, epochs=args.epochs), indent=2)); return 0
    return 2


def cmd_learn(args) -> int:
    from .app.settings import AppSettings
    from .data.store import DatasetStore
    from .db import open_db
    from .learning.store import LearningStore
    s = AppSettings.load(args.config)
    db = open_db(s.db_url)
    lstore = LearningStore(db)
    root = os.getenv("DEEPDOLPHIN_DATA", str(Path.home() / ".deepdolphin" / "data"))
    dstore = DatasetStore(root)
    work = os.getenv("DEEPDOLPHIN_WORKDIR", str(Path.home() / ".deepdolphin" / "work"))
    Path(work).mkdir(parents=True, exist_ok=True)

    if args.action == "status":
        print(json.dumps({"learning": lstore.stats(), "dataset": dstore.stats(),
                          "hardware": _hardware()}, indent=2)); return 0
    if args.action == "experiences":
        rows = lstore.list_experiences(include_excluded=args.include_excluded)
        print(json.dumps(rows, indent=2, default=str)); return 0
    if args.action == "exclude":
        lstore.set_excluded(conversation_id=args.conversation, experience_id=args.experience,
                            excluded=not args.include)
        print("updated"); return 0
    if args.action == "prune":
        lstore.prune(args.days); print("pruned"); return 0
    if args.action == "feedback":
        lstore.add_feedback(args.experience, args.label, args.text); print("recorded"); return 0
    if args.action == "memory":
        if args.mem_action == "add":
            print(json.dumps(lstore.add_memory(args.kind, args.content, args.source,
                                              args.confidence, not args.unapproved), indent=2))
            return 0
        if args.mem_action == "list":
            print(json.dumps(lstore.list_memory(args.kind), indent=2, default=str)); return 0
        if args.mem_action == "search":
            print(json.dumps(lstore.search_memory(args.query, args.k), indent=2, default=str)); return 0
        if args.mem_action == "delete":
            lstore.delete_memory(args.id); print("deleted"); return 0
        if args.mem_action == "approve":
            lstore.update_memory(args.id, approved=True); print("approved"); return 0
        return 2
    if args.action == "dataset":
        from .learning.dataset import build_from_experiences
        print(json.dumps(build_from_experiences(lstore, dstore), indent=2)); return 0
    if args.action == "selfcheck":
        from .learning import evaluation, selfcheck
        suite = evaluation.protected_suite(str(Path(work) / "protected" / "regression.json"))
        print(json.dumps(selfcheck.selfcheck_suite(suite), indent=2)); return 0
    if args.action == "train":
        from .learning import evaluation, promotion, trainers, selfcheck
        suite = evaluation.protected_suite(str(Path(work) / "protected" / "regression.json"))
        sc = selfcheck.selfcheck_suite(suite)                  # validate the benchmark itself
        if not sc["ok"]:
            print(json.dumps({"ok": False, "selfcheck": sc}, indent=2)); return 1
        dstore.set_protected([t["question"] for t in suite])   # keep regression out of training
        examples = dstore.accepted_examples()
        try:
            reg = trainers.registry(s.resolve_dart_dir(), s.qwen_model, s.qwen_revision)
        except Exception as e:  # noqa: BLE001
            print(f"DART runtime unavailable: {e}"); return 1
        trainer = reg[args.component]
        res = trainer.train(examples, out_dir=work, steps=args.steps, batch=args.batch,
                            lr=args.lr, seed=args.seed)
        if not res.ok:
            print(json.dumps({"ok": False, "error": res.error}, indent=2)); return 1
        cand = lstore.create_candidate(args.component, None, res.candidate_path,
                                       dstore.current_version(), res.config)
        if args.component == "dart_decoder":
            stable = promotion.current_stable(work, args.component)
            ev = evaluation.run_evaluation(s.resolve_dart_dir(), res.candidate_path, stable, suite,
                                           threshold=args.threshold, decode_mode=args.decode)
            lstore.update_candidate(cand["id"], metrics=ev, status="evaluated")
        else:
            ev = {"passed": None, "note": "automatic evaluation not implemented for this component; "
                                         "manual evaluation required before promotion"}
            lstore.update_candidate(cand["id"], metrics=ev, status="trained")
        lstore.record_experiment(cand["id"], dstore.current_version(), res.config,
                                 _hardware(), res.seconds, ev, "pending approval")
        print(json.dumps({"candidate_id": cand["id"], "component": args.component,
                          "seconds": res.seconds, "selfcheck": sc, "evaluation": ev}, indent=2))
        return 0
    if args.action == "evaluate":
        from .learning import evaluation
        suite = evaluation.protected_suite(str(Path(work) / "protected" / "regression.json"))
        cand = lstore.get_candidate(args.candidate)
        if not cand:
            print("candidate not found"); return 2
        ev = evaluation.run_evaluation(s.resolve_dart_dir(), cand["candidate_path"], None, suite,
                                       threshold=args.threshold, decode_mode=args.decode)
        lstore.update_candidate(args.candidate, metrics=ev, status="evaluated")
        print(json.dumps(ev, indent=2)); return 0
    if args.action == "promote":
        from .learning import promotion
        out = promotion.promote(lstore, work, args.candidate, approve=args.approve)
        print(json.dumps(out, indent=2)); return 0 if out["ok"] else 1
    if args.action == "rollback":
        from .learning import promotion
        print(json.dumps(promotion.rollback(lstore, work, args.component), indent=2)); return 0
    if args.action == "schedule":
        from .learning import scheduler
        cfg = {"policy": args.policy, "n": args.n, "hours": args.hours, "target": args.target}
        print(json.dumps(scheduler.recommend(lstore, cfg), indent=2, default=str)); return 0
    return 2


def _hardware() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            return {"gpu": torch.cuda.get_device_name(0), "vram_total_gib": round(total / 2**30, 1)}
    except Exception:
        pass
    return {"gpu": None}


def cmd_scenes(args) -> int:
    from .scenes import benchmark, generator, model
    if args.scene_action == "sample":
        t = generator.make_task(args.seed, args.difficulty, args.compositional)
        generator.validate(t)
        print(generator.sample_text(t))
        print(f"fingerprint={t['fingerprint']} oracle={generator.oracle_answer(t)}")
        return 0
    if args.scene_action == "oracle":
        print(json.dumps(benchmark.oracle_selfcheck(args.n, args.seed), indent=2)); return 0
    if args.scene_action == "train":
        res = model.train(examples=args.examples, epochs=args.epochs, batch=args.batch,
                          lr=args.lr, seed=args.seed, out=args.out, device=args.device,
                          d=args.d, layers=args.layers, amp=args.amp, val_n=args.val_n)
        print(json.dumps({k: res[k] for k in ("path", "params", "seconds", "val")}, indent=2))
        return 0
    if args.scene_action == "qwen":
        from .scenes import qwen_eval
        rep = qwen_eval.run(model_id=args.model_id, n_per_difficulty=args.n,
                            compositional_n=args.compositional_n, seed=args.seed,
                            device=args.device, out=args.out,
                            max_new_tokens=args.max_new_tokens)
        print(json.dumps({k: rep[k] for k in ("main", "compositional", "contamination",
                                              "baselines", "model", "files")}, indent=2))
        return 0
    if args.scene_action == "bench":
        rep = benchmark.run(model_path=args.model, n_per_difficulty=args.n,
                            compositional_n=args.compositional_n, probe_n=args.probe_n,
                            seed=args.seed, device=args.device, out=args.out)
        print(json.dumps({k: rep[k] for k in
                          ("main", "compositional", "memorisation_probe", "contamination",
                           "baselines", "files")}, indent=2))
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

    d = sub.add_parser("data")
    d.add_argument("--config"); d.add_argument("--dedup", type=float, default=0.9)
    dsub = d.add_subparsers(dest="action", required=True)
    dsub.add_parser("stats")
    dg = dsub.add_parser("generate"); dg.add_argument("--source", choices=["dart", "qwen"], required=True)
    dg.add_argument("--domain", default="arithmetic_chain"); dg.add_argument("--n", type=int, default=5)
    dg.add_argument("--difficulty", default="medium"); dg.add_argument("--seed", type=int, default=0)
    dc = dsub.add_parser("challenge"); dc.add_argument("--n", type=int, default=3)
    dc.add_argument("--difficulty", default="medium"); dc.add_argument("--seed", type=int, default=0)
    dcy = dsub.add_parser("cycle"); dcy.add_argument("--domain", default="arithmetic_chain")
    dcy.add_argument("--n-dart", type=int, default=10); dcy.add_argument("--n-qwen", type=int, default=0)
    dcy.add_argument("--difficulty", default="medium"); dcy.add_argument("--seed", type=int, default=0)
    dcy.add_argument("--weakness", default="long chains (7-10 steps)")
    dcy.add_argument("--train", action="store_true")
    dcy.add_argument("--approve", choices=["manual", "auto"], default="manual")
    dcy.add_argument("--out", default="cycle_reports")
    dt = dsub.add_parser("train"); dt.add_argument("--seed", type=int, default=0)
    dt.add_argument("--epochs", type=int, default=12)
    da = dsub.add_parser("approve"); da.add_argument("--cycle-id", required=True)
    da.add_argument("--out", default="cycle_reports")

    ln = sub.add_parser("learn")
    ln.add_argument("--config")
    lsub = ln.add_subparsers(dest="action", required=True)
    lsub.add_parser("status")
    le = lsub.add_parser("experiences"); le.add_argument("--include-excluded", action="store_true")
    lx = lsub.add_parser("exclude"); lx.add_argument("--conversation"); lx.add_argument("--experience")
    lx.add_argument("--include", action="store_true")
    lp = lsub.add_parser("prune"); lp.add_argument("--days", type=int, default=30)
    lf = lsub.add_parser("feedback"); lf.add_argument("--experience", required=True)
    lf.add_argument("--label", required=True); lf.add_argument("--text", default=None)
    lm = lsub.add_parser("memory"); lm.add_argument("mem_action", choices=["add", "list", "search", "delete", "approve"])
    lm.add_argument("--kind"); lm.add_argument("--content"); lm.add_argument("--source", default="user")
    lm.add_argument("--confidence", type=float, default=1.0); lm.add_argument("--unapproved", action="store_true")
    lm.add_argument("--query"); lm.add_argument("--k", type=int, default=5); lm.add_argument("--id")
    lsub.add_parser("dataset")
    lsub.add_parser("selfcheck")
    lt = lsub.add_parser("train"); lt.add_argument("--component", required=True)
    lt.add_argument("--steps", type=int, default=300); lt.add_argument("--batch", type=int, default=32)
    lt.add_argument("--lr", type=float, default=2e-4); lt.add_argument("--seed", type=int, default=0)
    lt.add_argument("--threshold", type=float, default=0.05)
    lt.add_argument("--decode", choices=["standard", "length"], default="length",
                    help="length = the mode the app serves (Symbio lesson: benchmark what ships)")
    le2 = lsub.add_parser("evaluate"); le2.add_argument("--candidate", required=True)
    le2.add_argument("--threshold", type=float, default=0.05)
    le2.add_argument("--decode", choices=["standard", "length"], default="length",
                     help="length = the mode the app serves (Symbio lesson: benchmark what ships)")
    lpr = lsub.add_parser("promote"); lpr.add_argument("--candidate", required=True)
    lpr.add_argument("--approve", action="store_true")
    lrb = lsub.add_parser("rollback"); lrb.add_argument("--component", required=True)
    ls = lsub.add_parser("schedule"); ls.add_argument("--policy", choices=["manual", "n_examples", "interval", "gap"], default="manual")
    ls.add_argument("--n", type=int, default=50); ls.add_argument("--hours", type=float, default=24)
    ls.add_argument("--target", type=float, default=0.9)

    sc = sub.add_parser("scenes", help="procedural object/scene reasoning (non-DART)")
    ssub = sc.add_subparsers(dest="scene_action", required=True)
    ss = ssub.add_parser("sample"); ss.add_argument("--seed", type=int, default=0)
    ss.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    ss.add_argument("--compositional", action="store_true")
    so = ssub.add_parser("oracle"); so.add_argument("--n", type=int, default=100)
    so.add_argument("--seed", type=int, default=7)
    st = ssub.add_parser("train")
    st.add_argument("--examples", type=int, default=16000); st.add_argument("--epochs", type=int, default=12)
    st.add_argument("--batch", type=int, default=64); st.add_argument("--lr", type=float, default=3e-4)
    st.add_argument("--d", type=int, default=192); st.add_argument("--layers", type=int, default=4)
    st.add_argument("--seed", type=int, default=0); st.add_argument("--device", default="cuda")
    st.add_argument("--amp", action="store_true", help="bf16 autocast (recommended for ~1B)")
    st.add_argument("--val-n", type=int, default=300)
    st.add_argument("--out", default="bench_runs/scenes/model")
    sb = ssub.add_parser("bench")
    sb.add_argument("--model", default=None); sb.add_argument("--n", type=int, default=40)
    sb.add_argument("--compositional-n", type=int, default=40)
    sb.add_argument("--probe-n", type=int, default=60)
    sb.add_argument("--seed", type=int, default=None,
                    help="omit for a fresh OS-entropy draw in the reserved eval band")
    sb.add_argument("--device", default="cuda")
    sb.add_argument("--out", default="bench_runs/scenes")
    sq = ssub.add_parser("qwen", help="zero-shot full Qwen on the scene suite")
    sq.add_argument("--model-id", default="Qwen/Qwen3.6-35B-A3B")
    sq.add_argument("--n", type=int, default=60); sq.add_argument("--compositional-n", type=int, default=60)
    sq.add_argument("--seed", type=int, default=424242)
    sq.add_argument("--device", default="cuda"); sq.add_argument("--out", default="bench_runs/scenes/qwen")
    sq.add_argument("--max-new-tokens", type=int, default=8)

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
    if args.cmd == "data":
        return cmd_data(args)
    if args.cmd == "learn":
        return cmd_learn(args)
    if args.cmd == "scenes":
        return cmd_scenes(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())