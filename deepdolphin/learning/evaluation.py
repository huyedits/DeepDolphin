"""Candidate evaluation before promotion: validation + protected regression."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

from ..data import domains
from .dart_runtime import load_pipeline

SUITE_SEED = 4242
CATEGORIES = ("easy", "medium", "hard")


def protected_suite(path: str = "protected/regression.json", n: int = 30):
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text())["tasks"]
    rng = random.Random(SUITE_SEED)
    tasks = []
    for i in range(n):
        diff = CATEGORIES[i % 3]
        pr = domains.make_arithmetic(rng, diff)
        sol = domains.solve_arithmetic(pr["problem"])
        tasks.append({"id": f"reg-{i:02d}", "difficulty": diff,
                      "question": pr["question"], "problem": pr["problem"],
                      "expected": sol["final"], "expected_steps": sol["steps"]})
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"tasks": tasks}, indent=2))
    return tasks


def _run_suite(dart_dir, decoder_path, suite, device="cuda", warmup: int = 3, decode_mode: str = "standard"):
    import torch
    torch.manual_seed(1234)                 # deterministic diffusion sampling for fair comparison
    M, S, D, base, sim, judge = load_pipeline(dart_dir, device=device, decoder_path=decoder_path)
    per = {c: [0, 0] for c in CATEGORIES}
    lat = []
    for idx, t in enumerate(suite):
        ids = [D.START, t["problem"]["start"]]
        for sym, v in t["problem"]["ops"]:
            ids += [D.OP_TOK[str(sym)], int(v)]
        problem = torch.tensor([ids], device=device)
        pmask = problem == D.PAD
        L = len(t["problem"]["ops"])
        t0 = time.monotonic()
        with torch.no_grad():
            if decode_mode == "length":
                # stop after the L required output tokens (no truncation; outputs preserved)
                mem = base.encode_problem(problem, pmask)
                z, _ = base.sample_thoughts(mem, pmask, 1)
                traj = sim.rollout(mem, pmask, base.emb, problem[:, 1])
                with torch.enable_grad():
                    zg, _ = S.guided_refine(base, judge, mem, pmask, z, base.emb(traj),
                                            rounds=6, scale=0.0, energy_scale=3.0, tau=0.9)
                ys = S.decode_with_thoughts(base, problem, zg,
                                            torch.zeros(1, 14, dtype=torch.bool, device=device), L)
            else:
                ys, traj, score = S.generate_with_sim(base, sim, judge, problem, pmask,
                                                      rounds=6, energy_scale=3.0)
        if idx >= warmup:                    # discard CUDA/kernel warmup samples
            lat.append((time.monotonic() - t0) * 1000)
        ok = ys[0, :L].tolist() == t["expected_steps"]
        per[t["difficulty"]][0] += int(ok); per[t["difficulty"]][1] += 1
    total_ok = sum(v[0] for v in per.values()); total_n = sum(v[1] for v in per.values())
    return {"overall": total_ok / max(1, total_n), "n": total_n,
            "per_category": {c: (per[c][0] / per[c][1] if per[c][1] else None) for c in CATEGORIES},
            "latency_ms": round(sum(lat) / max(1, len(lat)), 1)}


def run_evaluation(dart_dir, candidate_path, stable_path, suite, device="cuda",
                   threshold: float = 0.05, max_latency_increase: float = 0.5,
                   decode_mode: str = "standard"):
    cand = _run_suite(dart_dir, candidate_path, suite, device, decode_mode=decode_mode)
    stable = _run_suite(dart_dir, stable_path, suite, device, decode_mode=decode_mode)
    regressions = [c for c in CATEGORIES
                   if stable["per_category"].get(c) is not None and cand["per_category"].get(c) is not None
                   and cand["per_category"][c] < stable["per_category"][c] - threshold]
    latency_regression = (stable["latency_ms"] > 0
                          and cand["latency_ms"] > stable["latency_ms"] * (1 + max_latency_increase))
    if latency_regression:
        regressions.append("latency")
    delta = cand["overall"] - stable["overall"]
    passed = delta >= -threshold and not regressions
    return {"candidate": cand, "stable": stable, "delta_overall": round(delta, 4),
            "threshold": threshold, "max_latency_increase": max_latency_increase,
            "latency_regression": bool(latency_regression),
            "regressions": regressions, "passed": bool(passed),
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}