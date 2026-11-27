"""Reproducible training on verified, accepted examples.

Deliberately small: a GRU that maps a chain problem to its final result. This
demonstrates that accepted data can drive a versioned, seeded training run with a
held-out split. It is NOT a claim that reasoning improved.
"""
from __future__ import annotations

import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn

OP_TOK = {"+": 1001, "-": 1002, "*": 1003}
START = 1000
PAD = 1005


def tokenize(problem: dict):
    ids = [START, int(problem["start"])]
    for sym, v in problem["ops"]:
        ids += [OP_TOK[str(sym)], int(v)]
    return ids


class TinyChain(nn.Module):
    """Small transformer encoder over the problem (no RNN/MIOpen).
    Pipeline demonstrator for the data->training loop, not a reasoning claim."""
    def __init__(self, emb=64, d=128, heads=4, layers=2, vocab=1006, out=1000):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.inp = nn.Linear(emb, d)
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(d, out)

    def forward(self, x):
        h = self.inp(self.emb(x))
        pad = x == PAD
        h = self.enc(h, src_key_padding_mask=pad)
        idx = (~pad).sum(1).clamp_min(1) - 1
        return self.head(h[torch.arange(h.size(0), device=h.device), idx])


def _pad(batch):
    m = max(len(x) for x in batch)
    out = torch.full((len(batch), m), PAD, dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, :len(x)] = torch.tensor(x)
    return out


def train_on_store(store, out_dir: str = "runs", seed: int = 0, epochs: int = 12,
                   lr: float = 3e-3, val_frac: float = 0.2, device: str = "cpu"):
    exs = [e for e in store.accepted_examples()
           if e.get("domain") == "arithmetic_chain"
           and (e.get("candidate") or {}).get("final") is not None]
    # deterministic split by hash
    exs.sort(key=lambda e: e["norm_hash"])
    n_val = max(1, int(len(exs) * val_frac)) if len(exs) >= 5 else 0
    val, train = exs[:n_val], exs[n_val:]
    if len(train) < 2:
        raise RuntimeError(f"not enough accepted arithmetic examples to train ({len(train)})")

    torch.manual_seed(seed); random.seed(seed)
    dev = device
    model = TinyChain().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    X = [tokenize(e["problem"]) for e in train]
    y = torch.tensor([int(e["candidate"]["final"]) for e in train], device=dev)
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 16):
            idx = perm[i:i + 16].tolist()
            xb = _pad([X[j] for j in idx]).to(dev)
            yb = y[idx]
            loss = nn.functional.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    # eval
    model.eval()
    def acc(rows):
        if not rows:
            return None
        with torch.no_grad():
            xb = _pad([tokenize(e["problem"]) for e in rows]).to(dev)
            pred = model(xb).argmax(-1).cpu().tolist()
        return sum(p == int(e["candidate"]["final"]) for p, e in zip(pred, rows)) / len(rows)
    train_acc = acc(train); val_acc = acc(val)

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(out_dir) / f"tiny_{ts}"; out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    manifest = {"timestamp": ts, "seed": seed, "epochs": epochs, "lr": lr,
                "device": dev, "dataset_version": store.current_version(),
                "n_train": len(train), "n_val": len(val),
                "train_acc": train_acc, "val_acc": val_acc,
                "note": "pipeline demonstration on verified synthetic data; not a reasoning claim"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (out / "report.json").write_text(json.dumps(manifest, indent=2))
    return manifest