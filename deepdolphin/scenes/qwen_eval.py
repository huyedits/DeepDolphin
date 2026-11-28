"""Zero-shot Qwen evaluation on the procedural scene tasks.

Same scenes, same oracle, same fresh-seed protocol as the small model. Qwen is
prompted with the rendered grid/object table/question and asked for a single
answer token. No fine-tuning and no DART involvement: this measures what the
full model does out of the box, which is the honest "both" comparison.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path

from . import generator as G

SYSTEM = ("You answer questions about a grid of object ids. Reply with exactly one "
          "answer: yes, no, none, or an object id.")
INSTRUCTION = "Answer with only the answer."

_ANSWERS = re.compile(r"^(yes|no|none|[0-9])\b")


def parse_answer(text: str) -> str:
    """First answer-looking token; never scans the question for numbers."""
    t = text.strip().lower()
    t = t.lstrip("`*\"' \n")
    m = _ANSWERS.match(t)
    if m:
        return m.group(1)
    m = re.search(r"\b(yes|no|none)\b", t[:40])
    if m:
        return m.group(1)
    m = re.search(r"\b([0-9])\b", t[:40])
    return m.group(1) if m else t[:20]


def _messages(task: dict):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": task["context"] + "\n" + INSTRUCTION}]


def load(model_id: str, device: str = "cuda", dtype: str = "bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=getattr(torch, dtype), trust_remote_code=True, device_map=device)
    return model.eval(), tok


def run(model_id: str = "Qwen/Qwen3.6-35B-A3B", n_per_difficulty: int = 60,
        compositional_n: int = 60, seed: int | None = 424242, device: str = "cuda",
        out: str | None = None, max_new_tokens: int = 8) -> dict:
    import torch
    from . import benchmark as B
    tasks, comp = B.build_eval(n_per_difficulty, compositional_n, seed=seed)
    oracle_ok = all(G.oracle_answer(t) == t["answer"] for t in tasks + comp)
    t0 = time.monotonic()
    model, tok = load(model_id, device=device)
    load_s = time.monotonic() - t0

    def grade(items):
        rows, lat = [], []
        for t in items:
            msgs = _messages(t)
            try:
                text = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                               tokenize=False, enable_thinking=False)
            except TypeError:
                text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            inputs = tok(text, return_tensors="pt").to(device)
            t1 = time.monotonic()
            with torch.inference_mode():
                ids = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                     do_sample=False, temperature=None, top_p=None,
                                     pad_token_id=tok.eos_token_id)
            dt = (time.monotonic() - t1) * 1000
            reply = tok.decode(ids[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
            pred = parse_answer(reply)
            lat.append(dt)
            rows.append({"id": t["id"], "difficulty": t["difficulty"], "qtype": t["qtype"],
                         "question": t["question"], "expected": t["answer"],
                         "predicted": pred, "ok": pred == t["answer"]})
        return _summary(rows, lat)

    main = grade(tasks)
    comp_res = grade(comp)
    report = {
        "protocol": {"eval_seeds": [t["seed"] for t in tasks],
                     "compositional_seeds": [t["seed"] for t in comp],
                     "fresh_draw": seed is None, "seed_argument": seed, "device": device,
                     "oracle_reverified": oracle_ok,
                     "train_band": G.TRAIN_BAND, "eval_band": G.EVAL_BAND,
                     "held_out_pair": G.HELD_OUT_PAIR,
                     "note": "zero-shot; no fine-tuning, no DART, no model-authored truth"},
        "model": {"path": model_id, "parameters": sum(p.numel() for p in model.parameters()),
                  "load_seconds": round(load_s, 1), "max_new_tokens": max_new_tokens},
        "main": main, "compositional": comp_res,
        "contamination": B.contamination(tasks + comp),
        "baselines": {"constant yes": B.constant_baseline(tasks, "yes"),
                      "constant no": B.constant_baseline(tasks, "no"),
                      "constant 0": B.constant_baseline(tasks, "0"),
                      "constant none": B.constant_baseline(tasks, "none")},
    }
    if out:
        outdir = Path(out); outdir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        (outdir / f"qwen_scenes_{stamp}.json").write_text(json.dumps(report, indent=2))
        report["files"] = [str(outdir / f"qwen_scenes_{stamp}.json")]
    return report


def _summary(rows, lat):
    lat = sorted(lat)
    warm = lat[5:] if len(lat) > 5 else lat
    per_d = {d: round(sum(r["ok"] for r in rows if r["difficulty"] == d) /
                      max(sum(1 for r in rows if r["difficulty"] == d), 1), 4)
             for d in G.DIFFICULTIES}
    per_q = {q: round(sum(r["ok"] for r in rows if r["qtype"] == q) /
                      max(sum(1 for r in rows if r["qtype"] == q), 1), 4)
             for q in G.QTYPES}
    return {"n": len(rows), "exact": round(sum(r["ok"] for r in rows) / max(len(rows), 1), 4),
            "per_difficulty": per_d, "per_qtype": per_q,
            "mean_ms": round(sum(lat) / max(len(lat), 1), 1),
            "warm_mean_ms": round(sum(warm) / max(len(warm), 1), 1),
            "median_ms": round(lat[len(lat) // 2], 1) if lat else None,
            "p95_ms": round(lat[max(0, int(0.95 * len(lat)) - 1)], 1) if lat else None,
            "rows": rows}