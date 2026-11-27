"""Explicit Qwen -> DART adapter.

Deterministic extraction of chain-arithmetic requests. DART is only offered tasks
inside its validated envelope; everything else stays with Qwen. The router never
guesses silently: it returns a decision with a reason.
"""
from __future__ import annotations

import re

OPS = {"+", "-", "*"}
_WORD_OPS = [
    (r"\bmultiplied\s+by\b", "*"), (r"\btimes\b", "*"), (r"\bplus\b", "+"),
    (r"\badd(?:ed)?\b", "+"), (r"\bminus\b", "-"), (r"\bsubtract(?:ed)?\b", "-"),
    (r"\bx\b", "*"),
]


def _normalize(text: str) -> str:
    t = text.lower().replace("×", "*").replace("−", "-").replace(",", " ")
    for pat, sym in _WORD_OPS:
        t = re.sub(pat, sym, t)
    return t


def extract_chain(text: str):
    """Return a chain task if the text clearly encodes start + >=2 operations."""
    t = _normalize(text)
    m = re.search(r"\b(?:start(?:ing)?(?:\s+(?:at|with))?\s*)?(-?\d+)\b", t)
    if not m:
        return None
    start = int(m.group(1))
    rest = t[m.end():]
    pairs = re.findall(r"([+\-*])\s*(-?\d+)", rest)
    if len(pairs) < 2:
        return None
    ops = [[op, int(v)] for op, v in pairs]
    return {"type": "chain_arithmetic", "start": start, "ops": ops}


def decide(text: str, dart_available: bool) -> dict:
    from .dart_tool import DARTUnsupported, validate_task
    if not dart_available:
        return {"dart": False, "reason": "DART unavailable", "task": None}
    task = extract_chain(text)
    if task is None:
        return {"dart": False, "reason": "no chain-arithmetic structure detected", "task": None}
    try:
        task = validate_task(task)
    except DARTUnsupported as e:
        return {"dart": False, "reason": f"outside DART envelope: {e}", "task": task}
    return {"dart": True, "reason": "chain arithmetic inside DART's validated envelope", "task": task}