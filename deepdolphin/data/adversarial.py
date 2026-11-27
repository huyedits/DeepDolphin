"""Adversarial generation: Qwen and DeepDolphin challenge each other.

Disagreements are RECORDED, never resolved by majority vote. The independent
deterministic verifier is the arbiter of correctness (not the generators).
"""
from __future__ import annotations

import random
from datetime import datetime, timezone

from . import domains
from .verify import verify_example


def _qwen_answer(qwen, question: str):
    r = qwen.complete([{"role": "user", "content": question +
                        "\nEnd with 'The final answer is: <number>'."}],
                      max_new_tokens=256, temperature=0.0)
    import re
    nums = re.findall(r"final answer is:\s*\**\s*(-?\d+)", r["text"], re.I) or re.findall(r"-?\d+", r["text"])
    return int(nums[-1]) if nums else None


def run_challenges(store, qwen, dart_tool, n: int = 5, seed: int = 0, difficulty: str = "medium"):
    rng = random.Random(seed)
    records = []
    for i in range(n):
        p = domains.make_arithmetic(rng, difficulty)
        oracle = domains.solve_arithmetic(p["problem"])
        # DeepDolphin/DART answers
        dart_ans = None
        if dart_tool is not None:
            try:
                dart_ans = dart_tool.run({"type": "chain_arithmetic",
                                          "start": p["problem"]["start"],
                                          "ops": p["problem"]["ops"]})["final"]
            except Exception:
                dart_ans = None
        # Qwen answers
        qwen_ans = _qwen_answer(qwen, p["question"])
        verdict = {"oracle": oracle["final"],
                   "dart_correct": dart_ans == oracle["final"],
                   "qwen_correct": qwen_ans == oracle["final"]}
        disagreement = dart_ans != qwen_ans
        rec = {"type": "challenge", "question": p["question"], "problem": p["problem"],
               "dart_answer": dart_ans, "qwen_answer": qwen_ans, "verdict": verdict,
               "disagreement": disagreement,
               "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds")}
        records.append(rec)
        # Store a verified example from whichever generator was correct (never by vote).
        for src, ans, ok in (("dart", dart_ans, verdict["dart_correct"]),
                             ("qwen", qwen_ans, verdict["qwen_correct"])):
            if ok:
                ex = {"source": src, "domain": "arithmetic_chain", "difficulty": difficulty,
                      "question": p["question"], "problem": p["problem"],
                      "candidate": {"final": ans},
                      "generator": {"name": "adversarial", "version": "0.2.0",
                                    "config": {"seed": seed, "difficulty": difficulty}},
                      "provenance": {"challenge_index": i, "disagreement": disagreement}}
                ex["verification"] = verify_example(ex)
                store.add(ex)
    return records