"""Qwen->DART router and DART task-contract tests (no GPU needed)."""
import pytest

from deepdolphin.app.dart_tool import DARTUnsupported, validate_task
from deepdolphin.app.router import decide, extract_chain


def test_extract_explicit_chain():
    t = extract_chain("start 7 + 3 * 2")
    assert t == {"type": "chain_arithmetic", "start": 7, "ops": [["+", 3], ["*", 2]]}


def test_extract_word_operators():
    t = extract_chain("starting at 5, plus 4, times 2, minus 3")
    assert t["start"] == 5 and t["ops"] == [["+", 4], ["*", 2], ["-", 3]]


def test_extract_none_for_prose():
    assert extract_chain("tell me a story about the sea") is None
    assert extract_chain("what is 2 + 2") is None          # only one op


def test_validate_envelope():
    assert validate_task({"type": "chain_arithmetic", "start": 7, "ops": [["+", 3], ["*", 2]]})
    with pytest.raises(DARTUnsupported):
        validate_task({"type": "chain_arithmetic", "start": 100, "ops": [["+", 3], ["*", 2]]})
    with pytest.raises(DARTUnsupported):
        validate_task({"type": "chain_arithmetic", "start": 7, "ops": [["/", 3], ["*", 2]]})
    with pytest.raises(DARTUnsupported):
        validate_task({"type": "chain_arithmetic", "start": 7, "ops": [["+", 3]]})


def test_decide_routes_only_inside_envelope():
    d = decide("start 7 + 3 * 2", dart_available=True)
    assert d["dart"] is True and d["task"]["start"] == 7
    d = decide("start 100 + 3 * 2", dart_available=True)
    assert d["dart"] is False and "outside DART envelope" in d["reason"]
    d = decide("start 7 + 3 * 2", dart_available=False)
    assert d["dart"] is False
    d = decide("write me a poem", dart_available=True)
    assert d["dart"] is False