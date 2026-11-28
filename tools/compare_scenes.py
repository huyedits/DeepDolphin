"""Compare scene benchmark reports (tiny, 1B, Qwen zero-shot) on identical seeds.

Reads the latest JSON report in each directory and prints a Markdown table.
Reports may have different schemas (Qwen has no memorisation probe), so every
field is optional and printed as n/a when absent.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path


def latest(directory: str | None) -> dict | None:
    if not directory:
        return None
    files = sorted(glob.glob(str(Path(directory) / "*.json")))
    if not files:
        return None
    return json.loads(Path(files[-1]).read_text())


def row(name: str, rep: dict | None) -> dict:
    if not rep:
        return {"name": name}
    m = rep.get("main", {})
    model = rep.get("model", {})
    mp = rep.get("memorisation_probe", {})
    return {
        "name": name,
        "params": model.get("parameters") or model.get("params"),
        "exact": m.get("exact"),
        "easy": (m.get("per_difficulty") or {}).get("easy"),
        "medium": (m.get("per_difficulty") or {}).get("medium"),
        "hard": (m.get("per_difficulty") or {}).get("hard"),
        "compositional": (rep.get("compositional") or {}).get("exact"),
        "probe_gap": mp.get("gap"),
        "contamination": (rep.get("contamination") or {}).get("fingerprint_overlap"),
        "warm_ms": m.get("warm_mean_ms"),
        "median_ms": m.get("median_ms"),
        "p95_ms": m.get("p95_ms"),
        "nearest": (m.get("per_qtype") or {}).get("nearest"),
        "seed_arg": (rep.get("protocol") or {}).get("seed_argument"),
    }


def fmt(v):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4f}" if v <= 1 else f"{v:.1f}"
    if isinstance(v, int) and v > 1000:
        return f"{v:,}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", default="bench_runs/scenes/trained_matched")
    ap.add_argument("--dart1b", default="bench_runs/scenes/dart_scenes_1b")
    ap.add_argument("--qwen", default="bench_runs/scenes/qwen_zero_shot")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [row("tiny 1.86M", latest(args.tiny)),
            row("DART-Scenes 1B", latest(args.dart1b)),
            row("Qwen3.6-35B zero-shot", latest(args.qwen))]
    cols = ["params", "exact", "easy", "medium", "hard", "compositional",
            "probe_gap", "contamination", "warm_ms", "median_ms", "p95_ms", "nearest"]
    head = "| model | " + " | ".join(cols) + " |"
    sep = "|---|" + "|".join(["---:"] * len(cols)) + "|"
    lines = [head, sep]
    for r in rows:
        lines.append("| " + r["name"] + " | " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        Path(args.out).write_text(text)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()