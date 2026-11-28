"""Qwen zero-shot scene adapter: parsing and prompt shape (no model load)."""


def test_parse_answer_takes_the_first_answer_token():
    from deepdolphin.scenes.qwen_eval import parse_answer
    assert parse_answer("yes") == "yes"
    assert parse_answer("No.") == "no"
    assert parse_answer("none") == "none"
    assert parse_answer("`3`") == "3"
    assert parse_answer(" 0\n") == "0"
    assert parse_answer("The answer is no") == "no"


def test_messages_include_the_scene_and_instruction():
    from deepdolphin.scenes import generator as G
    from deepdolphin.scenes.qwen_eval import _messages
    t = G.make_task(7, "easy")
    msgs = _messages(t)
    assert msgs[0]["role"] == "system"
    assert "exactly one" in msgs[0]["content"]
    assert t["context"] in msgs[1]["content"]
    assert "Answer with only the answer" in msgs[1]["content"]
