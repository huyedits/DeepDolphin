"""Repository independence: DeepDolphin must not reference Symbio internals."""
from __future__ import annotations

import re
from pathlib import Path

PKG = Path(__file__).resolve().parents[1] / "deepdolphin"


def _python_files():
    return list(PKG.rglob("*.py"))


def test_no_symbio_references():
    # Must catch real dependency references (imports / hardcoded paths), not prose.
    pat = re.compile(r"(^\s*(?:from|import)\s+symbio\b|/root/Symbio|sys\.path[^\n]*[Ss]ymbio)", re.IGNORECASE)
    offenders = []
    for f in _python_files():
        text = f.read_text(encoding="utf-8")
        for i, line in enumerate(text.splitlines(), 1):
            if pat.search(line):
                offenders.append(f"{f.relative_to(PKG)}:{i}: {line.strip()}")
    assert not offenders, "Symbio dependency references found:\n" + "\n".join(offenders)


def test_core_imports_without_optional_deps():
    # Importing the core must not require torch, psycopg2, or any DART module.
    import importlib
    import deepdolphin
    from deepdolphin.engines import default_registry
    assert deepdolphin.__version__
    reg = default_registry()
    assert "mock" in reg.names()
    # ensure importing the core did not pull in torch
    import sys
    assert "torch" not in sys.modules, "core import must not require torch"


def test_dart_is_optional_and_path_based():
    from deepdolphin.engines.dart import DARTEngine
    # constructing without a runtime must fail clearly, not import anything
    try:
        DARTEngine(dart_home="/nonexistent/dart", base_checkpoint="x",
                   sim_checkpoint="y")
        assert False, "expected FileNotFoundError"
    except (FileNotFoundError, ValueError):
        pass