"""Continuous generation cycle (inspectable, 10 steps).

1 identify weakness · 2 select domain · 3 generate (Qwen + DART) · 4 verify ·
5 dedup/filter · 6 add to versioned datasets · 7 train candidate · 8 evaluate ·
9 report · 10 approval gate before promotion.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .generators import DARTGenerator, QwenGenerator


def _report_md(rep: dict) -> str:
    s = rep["stats"]["buckets"]
    md = ["# Generation cycle report", "",
          f"cycle `{rep['cycle_id']}` · weakness: {rep['weakness']} · domain: {rep['domain']} · "
          f"difficulty: {rep['difficulty']}", "",
          "| bucket | count |", "|---|---|"]
    for src, b in s.items():
        md.append(f"| {src} | {b['count']} |")
    md += ["", "## Generated this cycle", "",
           f"- candidates: {rep['generated']}",
           f"- accepted (verified + novel): {rep['accepted']}",
           f"- rejected: {rep['rejected']}",
           f"- disputed/quarantined: {rep['disputed']}", ""]
    if rep.get("training"):
        t = rep["training"]
        md += ["## Candidate training", "",
               f"- train/val: {t['n_train']}/{t['n_val']}",
               f"- train acc: {t['train_acc']} · val acc: {t['val_acc']}",
               f"- dataset version: {t['dataset_version']} · seed {t['seed']}", "",
               "_Pipeline demonstration on verified synthetic data; no reasoning claim._", ""]
    md += [f"**Approval:** {rep.get('approval', 'pending')} (promote only after review)."]
    return "\n".join(md) + "\n"


def run_cycle(store, dart_tool, qwen, domain: str, n_dart: int, n_qwen: int,
              difficulty: str, weakness: str, seed: int = 0, config: dict | None = None,
              train: bool = False, approve: str = "manual", out_dir: str = "cycle_reports"):
    config = config or {}
    rep = {"cycle_id": uuid.uuid4().hex[:12],
           "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
           "weakness": weakness, "domain": domain, "difficulty": difficulty,
           "config": config, "steps": []}

    # 1-2: weakness/domain selected by caller; record them
    rep["steps"] += ["1.identify_weakness", "2.select_domain"]

    # 3: generate
    exs = []
    if n_dart:
        exs += DARTGenerator(dart_tool).generate(n_dart, domain, difficulty, seed=seed)
    if n_qwen:
        if qwen is None:
            rep["steps"].append("3.generate_qwen:skipped (Qwen unavailable)")
        else:
            exs += QwenGenerator(qwen).generate(n_qwen, domain, difficulty, seed=seed)
    rep["steps"].append("3.generate")
    rep["generated"] = len(exs)

    # 4: verification was attached at generation; summarise verdicts
    rep["steps"].append("4.verify")

    # 5-6: dedup + add to versioned datasets
    accepted = rejected = disputed = 0
    for ex in exs:
        out = store.add(ex)
        if out["bucket"] in ("qwen", "dart", "human", "external"):
            accepted += 1
        elif out["bucket"] == "rejected":
            rejected += 1
        else:
            disputed += 1
    rep.update(accepted=accepted, rejected=rejected, disputed=disputed)
    rep["steps"] += ["5.dedup_filter", "6.add_versioned"]
    manifest = store.write_manifest(config)
    rep["dataset_version"] = manifest["version"]
    rep["stats"] = store.stats()

    # 7-8: optional candidate training + evaluation
    if train:
        from .train import train_on_store
        rep["training"] = train_on_store(store, seed=seed)
        rep["steps"] += ["7.train_candidate", "8.evaluate"]

    # 9-10: approval record, then report (so it includes everything)
    cand_dir = Path(out_dir) / "candidates"; cand_dir.mkdir(parents=True, exist_ok=True)
    approval = {"cycle_id": rep["cycle_id"], "dataset_version": rep["dataset_version"],
                "approved": approve == "auto", "mode": approve,
                "reviewed_by": "auto" if approve == "auto" else None}
    (cand_dir / f"{rep['cycle_id']}.json").write_text(json.dumps(approval, indent=2))
    rep["approval"] = "auto-approved" if approve == "auto" else "pending human review"
    rep["approval_record"] = approval
    rep["steps"] += ["9.report", "10.approval_gate"]

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"cycle_{rep['cycle_id']}.json").write_text(json.dumps(rep, indent=2))
    (Path(out_dir) / f"cycle_{rep['cycle_id']}.md").write_text(_report_md(rep))
    return rep