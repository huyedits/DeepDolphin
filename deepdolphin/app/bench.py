"""Controlled benchmark: Qwen baseline vs Qwen+DART (augmented).

Identical model, tasks, settings and scoring for both arms. DART is only invoked
on tasks inside its validated envelope. Produces per-task JSONL + a report +
a reproducibility manifest.
"""
from __future__ import annotations

import json
import random
import re
import time
from datetime import datetime, timezone
from pathlib import Path

ANSWER_INSTRUCTION = ("\n\nShow your reasoning briefly, then end with a line exactly of the form:\n"
                      "The final answer is: <number>")


def make_suite(n: int, seed: int = 0):
    """Deterministic arithmetic chain questions + oracle answers."""
    rng = random.Random(seed)
    tasks = []
    for i in range(n):
        L = rng.randint(2, 6)
        acc = rng.randint(0, 20)
        start = acc
        ops = []
        for _ in range(L):
            sym = rng.choice(["+", "-", "*"])
            for _ in range(60):
                b = rng.randint(0, 9)
                r = acc + b if sym == "+" else acc - b if sym == "-" else acc * b
                if 0 <= r <= 999:
                    break
            ops.append([sym, b]); acc = r
        words = {"+": "plus", "-": "minus", "*": "times"}
        q = f"Compute this chain left to right: start {start}, then " + \
            ", then ".join(f"{words[s]} {v}" for s, v in ops) + ". What is the final result?"
        tasks.append({"id": f"chain-{i:03d}", "question": q + ANSWER_INSTRUCTION,
                      "start": start, "ops": ops, "oracle": acc})
    return tasks


def extract_answer(text: str):
    m = re.findall(r"final answer is:\s*\**\s*(-?\d+)", text, re.I)
    if m:
        return int(m[-1])
    nums = re.findall(r"-?\d+", text)
    return int(nums[-1]) if nums else None


def run_benchmark(chat, settings, n: int = 20, seed: int = 0, out_dir: str = "bench_runs"):
    tasks = make_suite(n, seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl = out / f"controlled_{ts}.jsonl"
    manifest = {
        "timestamp": ts, "benchmark": "controlled-chain-arithmetic-v1",
        "n": n, "seed": seed,
        "qwen_model": settings.qwen_model, "qwen_revision": settings.qwen_revision,
        "dart_version": "1.0.0", "dart_checkpoints": chat.dart.metadata().get("checkpoints"),
        "deepdolphin_version": "0.2.0",
        "settings": {"temperature": 0.0, "max_new_tokens": settings.max_new_tokens},
    }
    (out / f"controlled_{ts}.manifest.json").write_text(json.dumps(manifest, indent=2))

    rows = []
    with open(jsonl, "w") as f:
        for t in tasks:
            row = {"id": t["id"], "question": t["question"], "oracle": t["oracle"], "start": t["start"], "ops": t["ops"]}
            for mode in ("baseline", "augmented"):
                cid = chat.create_conversation(t["id"], mode)["id"]
                r = chat.respond(cid, t["question"], mode=mode, max_new_tokens=settings.max_new_tokens)
                ans = extract_answer(r["text"])
                row[mode] = {"answer": ans, "correct": ans == t["oracle"],
                             "dart_used": r["dart_used"], "tokens_in": r["tokens_in"],
                             "tokens_out": r["tokens_out"], "latency_ms": r["latency_ms"],
                             "text": r["text"][-400:]}
            rows.append(row)
            f.write(json.dumps(row) + "\n"); f.flush()
            print(f"[{t['id']}] oracle={t['oracle']} baseline={row['baseline']['answer']} "
                  f"augmented={row['augmented']['answer']} dart={row['augmented']['dart_used']}", flush=True)

    def agg(arm):
        n_ok = sum(r[arm]["correct"] for r in rows)
        dart = sum(r[arm]["dart_used"] for r in rows)
        lat = sum(r[arm]["latency_ms"] for r in rows) / max(1, len(rows))
        tin = sum(r[arm]["tokens_in"] for r in rows)
        tout = sum(r[arm]["tokens_out"] for r in rows)
        return {"correct": n_ok, "accuracy": n_ok / max(1, len(rows)), "dart_used": dart,
                "mean_latency_ms": round(lat, 1), "tokens_in": tin, "tokens_out": tout}

    report = {"manifest": manifest, "baseline": agg("baseline"), "augmented": agg("augmented"),
              "per_task": [{"id": r["id"], "oracle": r["oracle"],
                            "baseline": r["baseline"]["correct"], "augmented": r["augmented"]["correct"],
                            "dart_used": r["augmented"]["dart_used"]} for r in rows]}
    (out / f"controlled_{ts}.report.json").write_text(json.dumps(report, indent=2))

    md = ["# Controlled benchmark — Qwen vs Qwen+DART", "",
          f"n={n}, seed={seed}, model `{settings.qwen_model}`, DART v1.0.0, temperature 0.", "",
          "| arm | correct | accuracy | DART used | mean latency (ms) | tokens in/out |",
          "|---|---|---|---|---|---|"]
    for arm in ("baseline", "augmented"):
        a = report[arm]
        md.append(f"| {arm} | {a['correct']}/{n} | {a['accuracy']:.3f} | {a['dart_used']} | "
                  f"{a['mean_latency_ms']} | {a['tokens_in']}/{a['tokens_out']} |")
    md += ["", "## Per-task", "", "| task | oracle | baseline | augmented | DART |", "|---|---|---|---|---|"]
    for r in report["per_task"]:
        md.append(f"| {r['id']} | {r['oracle']} | {'✓' if r['baseline'] else '✗'} | "
                  f"{'✓' if r['augmented'] else '✗'} | {r['dart_used']} |")
    (out / f"controlled_{ts}.report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md), flush=True)
    return report