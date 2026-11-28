"""Benchmark harness for the scene tasks.

Design goals
------------
* **Fresh instances.** Evaluation seeds are drawn from a reserved band using OS
  entropy, so the exact scenes graded are new. No fixed test file to memorise.
* **No model-authored truth.** Every expected answer is recomputed by the oracle.
* **Memorisation probe.** The same model is scored on scenes it was trained on
  and on fresh scenes; a large gap is evidence of memorisation.
* **Contamination check.** Fingerprints of graded scenes are intersected with a
  large sample of training scenes; the count is reported, not assumed.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path

from . import generator as G
from . import model as M


def _sha16(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def build_eval(n_per_difficulty: int, compositional_n: int, seed: int | None = None):
    rng = random.Random(seed) if seed is not None else random.SystemRandom()
    seeds = G.fresh_seeds(n=n_per_difficulty * len(G.DIFFICULTIES), rng=rng)
    tasks, i = [], 0
    for d in G.DIFFICULTIES:
        for _ in range(n_per_difficulty):
            tasks.append(G.make_task(seeds[i], d)); i += 1
    cseeds = G.fresh_seeds(n=compositional_n, rng=rng)
    comp = [G.make_task(s, d, compositional=True)
            for s, d in zip(cseeds, [list(G.DIFFICULTIES)[k % 3] for k in range(compositional_n)])]
    return tasks, comp


def contamination(eval_tasks, n_train: int = 4000, seed: int = 0) -> dict:
    train = M.make_examples(n_train, band=G.TRAIN_BAND, seed=seed)
    train_fp = {t["fingerprint"] for t in train}
    hits = [t["id"] for t in eval_tasks if t["fingerprint"] in train_fp]
    dupes = len(eval_tasks) - len({t["fingerprint"] for t in eval_tasks})
    return {"train_sample": len(train), "fingerprint_overlap": len(hits),
            "overlapping_ids": hits[:5], "eval_duplicates": dupes,
            "bands": {"train": G.TRAIN_BAND, "eval": G.EVAL_BAND}}


def constant_baseline(tasks, answer: str) -> float:
    return round(sum(t["answer"] == answer for t in tasks) / max(len(tasks), 1), 4)


def oracle_selfcheck(n_per_difficulty: int = 100, seed: int = 7) -> dict:
    """Gold = oracle answer must match; degenerate answers must not score."""
    rng = random.Random(seed)
    tasks = []
    for d in G.DIFFICULTIES:
        for _ in range(n_per_difficulty):
            tasks.append(G.make_task(rng.randrange(1, 10**9), d))
    gold = sum(G.oracle_answer(t) == t["answer"] for t in tasks)
    nulls = {
        "empty": sum(("" == t["answer"]) for t in tasks),
        "constant yes": constant_baseline(tasks, "yes"),
        "constant 0": constant_baseline(tasks, "0"),
        "first object id": sum((t["answer"] == "0") for t in tasks) / max(len(tasks), 1),
    }
    n = len(tasks)
    flags = []
    if gold != n:
        flags.append(f"BROKEN ORACLE: {gold}/{n}")
    for k, v in nulls.items():
        if v > 0.6:
            flags.append(f"UNINFORMATIVE ANSWERS: '{k}' scores {v:.2f}")
    return {"n": n, "gold": round(gold / n, 4),
            "nulls": {k: round(v, 4) for k, v in nulls.items()},
            "ok": not flags, "flags": flags}


def run(model_path: str | None = None, n_per_difficulty: int = 40,
        compositional_n: int = 40, probe_n: int = 60, seed: int | None = None,
        device: str = "cuda", out: str | None = None,
        contamination_n: int = 4000) -> dict:
    tasks, comp = build_eval(n_per_difficulty, compositional_n, seed=seed)
    oracle_ok = all(G.oracle_answer(t) == t["answer"] for t in tasks + comp)
    if model_path:
        model = M.load(model_path, device=device)
        blob = __import__("torch").load(model_path, map_location="cpu", weights_only=False)
        probes = blob.get("probe_seeds") or []
    else:
        model = M.SceneLM().to(device).eval()
        blob, probes = {}, []

    t0 = time.monotonic()
    main = M.evaluate(model, tasks, device=device)
    comp_res = M.evaluate(model, comp, device=device)
    total_s = time.monotonic() - t0

    if probes:
        probe_tasks = [G.make_task(p["seed"], p["difficulty"]) for p in probes[:probe_n]]
        memorised = M.evaluate(model, probe_tasks, device=device)
    else:
        probe_tasks = M.make_examples(probe_n, band=G.TRAIN_BAND, seed=91)
        memorised = M.evaluate(model, probe_tasks, device=device)

    report = {
        "protocol": {
            "eval_seeds": [t["seed"] for t in tasks],
            "compositional_seeds": [t["seed"] for t in comp],
            "fresh_draw": seed is None,
            "seed_argument": seed,
            "device": device,
            "oracle_reverified": oracle_ok,
            "train_band": G.TRAIN_BAND, "eval_band": G.EVAL_BAND,
            "held_out_pair": G.HELD_OUT_PAIR,
            "note": ("expected answers come from the generator's oracle; every graded "
                 "instance is re-verified against oracle_answer() in this run"),
        },
        "model": {"path": model_path, "sha16": _sha16(model_path) if model_path else None,
                  "params": sum(p.numel() for p in model.parameters()),
                  "train_examples": blob.get("train_examples")},
        "main": main, "compositional": comp_res,
        "memorisation_probe": {
            "n": memorised["n"], "accuracy": memorised["exact"],
            "fresh_accuracy": main["exact"],
            "gap": round(memorised["exact"] - main["exact"], 4),
            "interpretation": "large positive gap would indicate memorisation",
        },
        "contamination": contamination(tasks + comp, n_train=contamination_n),
        "baselines": {"constant yes": constant_baseline(tasks, "yes"),
                      "constant no": constant_baseline(tasks, "no"),
                      "constant 0": constant_baseline(tasks, "0"),
                      "constant none": constant_baseline(tasks, "none")},
        "timing": {"seconds_total": round(total_s, 2)},
    }
    if out:
        outdir = Path(out); outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        (outdir / f"scenes_{stamp}.json").write_text(json.dumps(report, indent=2))
        (outdir / f"scenes_{stamp}.md").write_text(markdown(report))
        report["files"] = [str(outdir / f"scenes_{stamp}.json"),
                           str(outdir / f"scenes_{stamp}.md")]
    return report


def markdown(rep: dict) -> str:
    m, c, mp = rep["main"], rep["compositional"], rep["memorisation_probe"]
    lines = [
        "# Scene reasoning benchmark", "",
        f"- model: `{rep['model']['path']}` sha16 `{rep['model']['sha16']}`",
        f"- params: {rep['model']['params']:,} | train examples: {rep['model']['train_examples']}",
        f"- fresh eval draw: {rep['protocol']['fresh_draw']} "
        f"(seed arg {rep['protocol'].get('seed_argument')}, device {rep['protocol'].get('device')}) "
        f"(train band {rep['protocol']['train_band']}, "
        f"eval band {rep['protocol']['eval_band']})", "",
        "## Main (fresh scenes)", "",
        "| metric | value |", "|---|---:|",
        f"| exact match | **{m['exact']:.3f}** |",
        f"| n | {m['n']} |",
        f"| mean latency (cold start included) | {m['mean_ms']} ms |",
        f"| warm mean latency (first 5 dropped) | {m['warm_mean_ms']} ms |",
        f"| median latency | {m['median_ms']} ms |",
        f"| p95 latency | {m['p95_ms']} ms |", "",
        "Per difficulty: " + ", ".join(f"{k} {v:.2f}" for k, v in m["per_difficulty"].items()), "",
        "Per question type: " + ", ".join(f"{k} {v:.2f}" for k, v in m["per_qtype"].items() if v is not None), "",
        "## Compositional probe (held-out pair)", "",
        f"`{rep['protocol']['held_out_pair']}` never appears in training. "
        f"Accuracy **{c['exact']:.3f}** on {c['n']} fresh scenes.", "",
        "## Memorisation probe", "",
        f"- trained-scene accuracy: {mp['accuracy']:.3f}",
        f"- fresh-scene accuracy: {mp['fresh_accuracy']:.3f}",
        f"- gap: {mp['gap']:+.3f}",
        f"- interpretation: {mp['interpretation']}", "",
        f"- oracle re-verified on every graded instance: {rep['protocol']['oracle_reverified']}", "",
        "## Contamination", "",
        f"- fingerprint overlap with {rep['contamination']['train_sample']} train-band scenes: "
        f"**{rep['contamination']['fingerprint_overlap']}**",
        f"- duplicate eval instances: {rep['contamination']['eval_duplicates']}", "",
        "## Baselines", "",
        ", ".join(f"{k} {v:.3f}" for k, v in rep["baselines"].items()), "",
        "This is a synthetic object/spatial distribution. It is not a general",
        "visual-understanding benchmark, and no broad reasoning claim follows.", "",
    ]
    return "\n".join(lines)