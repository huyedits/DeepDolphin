"""Independent verification.

The verifier uses only deterministic oracles/executors (domains.verify). It never
consults the generator's own claim. Examples with no automatic verifier are
returned with passed=None and must be quarantined.
"""
from __future__ import annotations

from . import domains


def verify_example(example: dict) -> dict:
    v = domains.verify(example)
    v = dict(v)
    v["verifier"] = "deepdolphin.deterministic"
    return v


def accepted(verification: dict) -> bool:
    return verification.get("passed") is True