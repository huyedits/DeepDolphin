"""Benchmark self-check, adapted from Symbio's ``bench/harness.py``.

Before trusting a suite, score reference answers (must be ~100%) and degenerate
answers (must be ~0%). A broken checker or a leaky one is caught without running
any model. This reads the protected suite; it never modifies it.
"""
from __future__ import annotations

from ..data import domains


def _score(output, task) -> bool:
    L = len(task["problem"]["ops"])
    return list(output[:L]) == list(task["expected_steps"])


def selfcheck_suite(suite, gold_min: float = 1.0, null_max: float = 0.0) -> dict:
    def L(t):
        return len(t["problem"]["ops"])

    # gold: recompute the oracle from the problem (does not trust stored answers)
    gold = [_score(domains.solve_arithmetic(t["problem"])["steps"], t) for t in suite]
    nulls = {
        "empty": [_score([], t) for t in suite],
        "constant 0": [_score([0] * L(t), t) for t in suite],
        "echo start": [_score([t["problem"]["start"]] * L(t), t) for t in suite],
        "all zeros (wide)": [_score([0] * 14, t) for t in suite],
    }
    n = max(1, len(suite))
    gold_pct = sum(gold) / n
    null_stats = {k: sum(v) / n for k, v in nulls.items()}
    flags = []
    if gold_pct < gold_min:
        flags.append(f"BROKEN CHECKER: gold {gold_pct:.3f} < {gold_min}")
    for k, v in null_stats.items():
        if v > null_max:
            flags.append(f"LEAKY CHECKER: null '{k}' {v:.3f} > {null_max}")
    return {"n": n, "gold": round(gold_pct, 4), "nulls": {k: round(v, 4) for k, v in null_stats.items()},
            "gold_min": gold_min, "null_max": null_max, "ok": not flags, "flags": flags}