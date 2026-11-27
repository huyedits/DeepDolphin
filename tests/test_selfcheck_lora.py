"""Tests for the reused Symbio patterns: gold/null self-check and LoRA helpers."""
from __future__ import annotations

import random

from deepdolphin.data import domains
from deepdolphin.learning.lora import encode, lora_target_modules, split_index
from deepdolphin.learning.selfcheck import selfcheck_suite


def _suite(n=30):
    rng = random.Random(4242)
    out = []
    for i in range(n):
        diff = ["easy", "medium", "hard"][i % 3]
        p = domains.make_arithmetic(rng, diff)
        sol = domains.solve_arithmetic(p["problem"])
        out.append({"id": f"reg-{i:02d}", "difficulty": diff, "question": p["question"],
                    "problem": p["problem"], "expected": sol["final"],
                    "expected_steps": sol["steps"]})
    return out


def test_selfcheck_gold_and_null():
    sc = selfcheck_suite(_suite())
    assert sc["ok"], sc["flags"]
    assert sc["gold"] == 1.0
    assert all(v == 0.0 for v in sc["nulls"].values())


def test_selfcheck_detects_broken_checker():
    suite = _suite()
    suite[0]["expected_steps"] = [999]  # corrupt the reference
    sc = selfcheck_suite(suite)
    assert not sc["ok"] and any("BROKEN" in f for f in sc["flags"])


def test_lora_target_modules():
    assert lora_target_modules("self_attn.q_proj,self_attn.v_proj") == ["q_proj", "v_proj"]
    assert lora_target_modules("q_proj, k_proj") == ["q_proj", "k_proj"]
    assert lora_target_modules("") == ["q_proj", "v_proj"]


class _FakeTok:
    def __call__(self, text, truncation=True, max_length=512):
        words = text.split()
        return {"input_ids": list(range(1, len(words) + 1))}


def test_encode_masks_prompt_but_never_all():
    tok = _FakeTok()
    text = "<|im_start|>user\nhello there<|im_end|>\n<|im_start|>assistant\n42"
    enc = encode(text, tok, max_len=64, mask_prompt=True)
    cut = split_index(text)
    prompt_len = len(tok(text[:cut])["input_ids"])
    assert enc["labels"][:prompt_len] == [-100] * prompt_len
    assert any(l != -100 for l in enc["labels"])
    # prompt filling the window must not mask the whole row
    enc2 = encode("assistant\n", tok, max_len=64, mask_prompt=True)
    assert any(l != -100 for l in enc2["labels"])