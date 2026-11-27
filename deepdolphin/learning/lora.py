"""LoRA helpers adapted from Symbio's ``symbio/cuda_lora.py`` (Apache-2.0).

Reused here because they encode two lessons learned there:
  * target modules are matched on the bare peft name, so MLX-style paths like
    ``self_attn.q_proj`` work unchanged;
  * prompt tokens must be masked out of the loss, but a row whose prompt fills
    the window must never be fully masked (that trains on nothing / NaN loss).
"""
from __future__ import annotations

ASSISTANT_MARKERS = ("<|im_start|>assistant\n", "<|assistant|>", "assistant\n")


def lora_target_modules(keys: str) -> list[str]:
    out: list[str] = []
    for raw in (k.strip() for k in keys.split(",")):
        if not raw:
            continue
        name = raw.rsplit(".", 1)[-1]
        if name not in out:
            out.append(name)
    return out or ["q_proj", "v_proj"]


def split_index(text: str) -> int:
    best = 0
    for marker in ASSISTANT_MARKERS:
        idx = text.rfind(marker)
        if idx != -1:
            best = max(best, idx + len(marker))
    return best


def encode(text: str, tokenizer, max_len: int, mask_prompt: bool = True) -> dict:
    ids = tokenizer(text, truncation=True, max_length=max_len)["input_ids"]
    labels = list(ids)
    if mask_prompt:
        cut = split_index(text)
        if cut:
            prompt_len = len(tokenizer(text[:cut], truncation=True,
                                       max_length=max_len)["input_ids"])
            if 0 < prompt_len < len(labels):
                labels[:prompt_len] = [-100] * prompt_len
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}