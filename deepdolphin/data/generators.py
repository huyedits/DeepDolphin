"""Data generators: Qwen (language) and DeepDolphin/DART (structured).

Generators only PROPOSE. Every example is verified independently afterwards, and
a generator's own answer is never treated as truth.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone

from . import domains
from .verify import verify_example


def _example(source, gen_meta, dom_problem, candidate, extra=None):
    ex = {"source": source, "domain": dom_problem["domain"],
          "difficulty": dom_problem["difficulty"],
          "question": dom_problem["question"], "problem": dom_problem["problem"],
          "candidate": candidate,
          "generator": gen_meta,
          "provenance": {"created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                         **(extra or {})}}
    ex["verification"] = verify_example(ex)
    return ex


class DARTGenerator:
    """DeepDolphin-side generator. Uses DART for arithmetic candidates; BFS for
    blocks-world reference plans. Candidates are verified independently."""

    def __init__(self, dart_tool=None):
        self.dart = dart_tool

    def generate(self, n: int, domain: str, difficulty: str, seed: int = 0):
        rng = random.Random(seed)
        out = []
        for i in range(n):
            p = domains.generate(domain, rng, difficulty)
            if domain == "arithmetic_chain":
                if self.dart is not None:
                    try:
                        r = self.dart.run({"type": "chain_arithmetic",
                                           "start": p["problem"]["start"], "ops": p["problem"]["ops"]})
                        cand = {"final": r["final"], "steps": r["results"],
                                "trajectory": r.get("simulation")}
                        conf = "dart"
                    except Exception as e:  # noqa: BLE001
                        cand = {"error": f"{type(e).__name__}: {e}"}
                        conf = "dart-error"
                else:
                    sol = domains.solve_arithmetic(p["problem"])
                    cand = {"final": sol["final"], "steps": sol["steps"]}
                    conf = "dolphin-solver"
            else:
                cand = {"plan": p.get("reference_plan")}
                conf = "dolphin-bfs"
            out.append(_example("dart", {"name": "DARTGenerator", "version": "0.2.0",
                                         "config": {"domain": domain, "difficulty": difficulty,
                                                    "candidate": conf, "seed": seed}},
                                p, cand, {"index": i}))
        return out


QWEN_ARITH = """Generate ONE arithmetic chain problem. Return ONLY JSON of the form:
{{"start": <integer 0-20>, "ops": [["+"|"-"|"*", <integer 0-9>], ...], "answer": <integer>}}
Difficulty: {difficulty} (easy=2-3 ops, medium=4-6 ops, hard=7-10 ops). No prose."""


def _extract_json(text: str):
    depth = 0; start = None
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    return json.loads(text[start:i + 1])
                except Exception:
                    start = None
    return None


class QwenGenerator:
    def __init__(self, qwen):
        self.qwen = qwen

    def generate(self, n: int, domain: str, difficulty: str, seed: int = 0):
        if domain != "arithmetic_chain":
            raise ValueError("Qwen generator currently supports arithmetic_chain only")
        out = []
        for i in range(n):
            prompt = QWEN_ARITH.format(difficulty=difficulty)
            r = self.qwen.complete([{"role": "user", "content": prompt}],
                                   max_new_tokens=256, temperature=0.8)
            data = _extract_json(r["text"]) or {}
            if "start" in data and isinstance(data.get("ops"), list):
                p = {"domain": "arithmetic_chain", "difficulty": difficulty,
                     "problem": {"start": int(data["start"]),
                                 "ops": [[str(o), int(v)] for o, v in data["ops"]]},
                     "question": (f"Compute this chain left to right: start {data['start']}, then "
                                  + ", then ".join(f"{o} {v}" for o, v in data["ops"]) + ". Final result?")}
                cand = {"final": int(data.get("answer")) if data.get("answer") is not None else None}
            else:
                p = {"domain": "arithmetic_chain", "difficulty": difficulty,
                     "problem": {"start": 0, "ops": []},
                     "question": "malformed Qwen output"}
                cand = {"final": None, "raw": r["text"][:300]}
            out.append(_example("qwen", {"name": "QwenGenerator", "version": "0.2.0",
                                         "config": {"domain": domain, "difficulty": difficulty,
                                                    "seed": seed, "temperature": 0.8}},
                                p, cand, {"index": i, "tokens_in": r["tokens_in"],
                                          "tokens_out": r["tokens_out"]}))
        return out