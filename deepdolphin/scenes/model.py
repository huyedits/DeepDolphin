"""A small causal Transformer that learns the object/scene tasks.

This is deliberately *not* Qwen and *not* DART: it is a compact model trained
from scratch on procedurally generated scenes, so a learning result can be
measured cheaply and honestly. It reads the grid, the object table and the
question as one token sequence and emits a short answer.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from . import generator as G

SPECIALS = ["<pad>", "<eos>"]
WORDS = [
    "grid", "objects", "question", "=>", ".", "|",
    "circle", "square", "triangle", "star",
    "red", "blue", "green", "yellow",
    "small", "large",
    "is", "the", "left", "of", "above", "same", "row", "are", "and", "in",
    "how", "many", "there", "what", "at", "column", "which", "object",
    "closest", "to", "answer", "its", "id",
    "yes", "no", "none",
] + [str(i) for i in range(11)]

VOCAB = SPECIALS + WORDS
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}
PAD = TOKEN_ID["<pad>"]
EOS = TOKEN_ID["<eos>"]


def encode(text: str) -> list[int]:
    return [TOKEN_ID[t] for t in text.split()]


def decode(ids) -> str:
    return " ".join(VOCAB[i] for i in ids if i not in (PAD, EOS))


class SceneLM(nn.Module):
    def __init__(self, vocab_size: int = len(VOCAB), d: int = 128, layers: int = 3,
                 heads: int = 4, max_len: int = 320):
        super().__init__()
        self.cfg = {"vocab_size": vocab_size, "d": d, "layers": layers,
                    "heads": heads, "max_len": max_len}
        self.tok = nn.Embedding(vocab_size, d)
        self.pos = nn.Embedding(max_len, d)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab_size)

    def forward(self, ids, pad_mask=None):
        B, T = ids.shape
        x = self.tok(ids) + self.pos(torch.arange(T, device=ids.device))[None]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=ids.device), 1)
        h = self.body(x, mask=causal, src_key_padding_mask=pad_mask)
        return self.head(self.ln(h))


def _batch(seqs, max_len):
    T = min(max(len(s) for s in seqs), max_len)
    ids = torch.full((len(seqs), T), PAD, dtype=torch.long)
    labels = torch.full((len(seqs), T), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        s = s[:T]
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        # supervise only the answer (everything after "=>"), shifted by one:
        # logits[t] predicts token t+1, so label[t] = token[t+1].
        try:
            cut = s.index(TOKEN_ID["=>"]) + 1
        except ValueError:
            cut = max(0, len(s) - 2)
        if cut < len(s):
            labels[i, cut - 1:len(s) - 1] = ids[i, cut:len(s)]
    return ids, labels, ids == PAD


def example_sequence(task: dict) -> list[int]:
    return encode(task["context"] + " => " + task["answer"]) + [EOS]


def make_examples(n: int, band=G.TRAIN_BAND, seed: int = 0, difficulties=("easy", "medium", "hard")):
    """n scenes with distinct seeds when the band can supply them.

    Drawing with replacement produced ~7% duplicate scenes at n=120k over a 1M
    band. Sampling without replacement keeps the effective dataset the size it
    claims to be.
    """
    rng = random.Random(f"examples:{seed}:{band}:{n}")
    lo, hi = band
    if n <= hi - lo + 1:
        seeds = rng.sample(range(lo, hi + 1), n)
    else:
        seeds = [rng.randrange(lo, hi + 1) for _ in range(n)]
    return [G.make_task(s, rng.choice(difficulties)) for s in seeds]


@torch.no_grad()
def answer(model, task, device="cuda", max_new: int = 3) -> str:
    model.eval()
    ids = encode(task["context"] + " =>")
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids], device=device)
        logits = model(x, x == PAD)
        nxt = int(logits[0, -1].argmax())
        if nxt == EOS:
            break
        out.append(nxt)
        ids.append(nxt)
    return decode(out)


def train(examples: int = 12000, epochs: int = 8, batch: int = 64, lr: float = 3e-4,
          seed: int = 0, out: str = "work/scenes", device: str = "cuda",
          d: int = 128, layers: int = 3, amp: bool = False, val_n: int = 300,
          log=print) -> dict:
    torch.manual_seed(seed)
    random.seed(seed)
    tasks = make_examples(examples, seed=seed)
    seqs = [example_sequence(t) for t in tasks]
    val_tasks = make_examples(val_n, band=G.VAL_BAND, seed=seed + 1)
    val_seqs = [example_sequence(t) for t in val_tasks]

    model = SceneLM(d=d, layers=layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    use_amp = bool(amp and str(device).startswith("cuda"))
    steps_per_epoch = max(1, len(seqs) // batch)
    history = []
    t0 = time.monotonic()
    for ep in range(1, epochs + 1):
        model.train()
        order = list(range(len(seqs)))
        random.Random(seed * 1000 + ep).shuffle(order)
        total, seen = 0.0, 0
        for i in range(0, steps_per_epoch * batch, batch):
            chunk = [seqs[j] for j in order[i:i + batch]]
            ids, labels, pad = _batch(chunk, model.cfg["max_len"])
            ids, labels, pad = ids.to(device), labels.to(device), pad.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(ids, pad)
                loss = nn.functional.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                    ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(chunk)
            seen += len(chunk)
        val = evaluate(model, val_tasks, device=device)
        rec = {"epoch": ep, "train_loss": round(total / max(seen, 1), 4),
               "val_accuracy": val["exact"], "seconds": round(time.monotonic() - t0, 1)}
        history.append(rec)
        log(f"epoch {ep}: loss {rec['train_loss']} val {rec['val_accuracy']:.3f} "
            f"({rec['seconds']}s)")

    Path(out).mkdir(parents=True, exist_ok=True)
    path = Path(out) / f"scene_lm_{seed}.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": model.cfg, "vocab": VOCAB, "history": history,
                "train_examples": examples, "train_band": G.TRAIN_BAND,
                "amp": use_amp, "d": d, "layers": layers,
                "probe_seeds": [{"seed": t["seed"], "difficulty": t["difficulty"]}
                                for t in tasks[:100]]}, path)
    val = evaluate(model, val_tasks, device=device)
    return {"path": str(path), "history": history, "val": val,
            "params": sum(p.numel() for p in model.parameters()),
            "seconds": round(time.monotonic() - t0, 1)}


def load(path: str, device: str = "cuda") -> SceneLM:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = SceneLM(**{k: blob["config"][k] for k in ("d", "layers", "heads", "max_len")})
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def evaluate(model, tasks, device="cuda") -> dict:
    rows, lat, order = [], [], []
    for t in tasks:
        t0 = time.monotonic()
        pred = answer(model, t, device=device)
        dt = (time.monotonic() - t0) * 1000
        lat.append(dt)
        order.append(dt)          # execution order, for dropping cold-start calls
        rows.append({"id": t["id"], "difficulty": t["difficulty"], "qtype": t["qtype"],
                     "question": t["question"], "expected": t["answer"],
                     "predicted": pred, "ok": pred == t["answer"]})
    lat.sort()
    warm = order[5:] if len(order) > 5 else order   # drop the first 5 calls
    exact = sum(r["ok"] for r in rows) / max(len(rows), 1)
    per_d = {}
    for d in G.DIFFICULTIES:
        sub = [r for r in rows if r["difficulty"] == d]
        per_d[d] = round(sum(r["ok"] for r in sub) / len(sub), 4) if sub else None
    per_q = {}
    for q in G.QTYPES:
        sub = [r for r in rows if r["qtype"] == q]
        per_q[q] = round(sum(r["ok"] for r in sub) / len(sub), 4) if sub else None
    return {"n": len(rows), "exact": round(exact, 4), "per_difficulty": per_d,
            "per_qtype": per_q, "mean_ms": round(sum(lat) / max(len(lat), 1), 2),
            "warm_mean_ms": round(sum(warm) / max(len(warm), 1), 2),
            "median_ms": round(lat[len(lat) // 2], 2) if lat else None,
            "p95_ms": round(lat[max(0, int(0.95 * len(lat)) - 1)], 2) if lat else None,
            "rows": rows}