"""DART v2 milestone 1: recurrent latent rollout instead of fixed thought slots.

The v1 limit
------------
v1 allocates a fixed canvas of 14 thought slots; every reasoning step owns one
slot. Accuracy is 0.676 at length 10 and 0.039 at length 11, because length 11
has no slot to live in. More slots only move the wall.

This prototype removes the allocation entirely:
  * the encoder reads the problem;
  * a fixed-size recurrent state ``h`` is carried from step to step (GRUCell);
  * the decoder sees ``[h ; emitted tokens so far]`` and predicts the next step;
  * ``h`` is updated with the token just emitted (teacher-forced in training).

There is no slot index and no maximum depth. The state is a fixed-size window
that is *iterated*, which is what "recurrent latent rollout" means here. This is
a research prototype, not DART v2 and not a modification of v1.

Run (after installing torch):
  python -m deepdolphin.v2.latent_rollout train --steps 20000
  python -m deepdolphin.v2.latent_rollout eval --ckpt work/v2/latent.pt --max-len 40
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

# Chain-arithmetic token scheme, identical to the frozen v1 task.
START, PLUS, MINUS, MUL, EOS, PAD = 1000, 1001, 1002, 1003, 1004, 1005
VOCAB = 1006
OP_TOK = {"+": PLUS, "-": MINUS, "*": MUL}


def make_chain(rng: random.Random, length: int):
    acc = rng.randint(0, 20)
    start = acc
    ops, vals, results = [], [], []
    for _ in range(length):
        op = rng.choice(["+", "-", "*"])
        while True:
            b = rng.randint(0, 9)
            r = acc + b if op == "+" else acc - b if op == "-" else acc * b
            if 0 <= r <= 999:
                break
        ops.append(op)
        vals.append(b)
        results.append(r)
        acc = r
    return start, ops, vals, results


def problem_tokens(start, ops, vals):
    ids = [START, start]
    for op, v in zip(ops, vals):
        ids += [OP_TOK[op], v]
    return ids


def make_batch(rng: random.Random, n: int, lengths, device="cuda"):
    probs, outs = [], []
    for _ in range(n):
        L = rng.choice(lengths)
        start, ops, vals, res = make_chain(rng, L)
        probs.append(problem_tokens(start, ops, vals))
        outs.append(res + [EOS])
    P = max(len(p) for p in probs)
    O = max(len(o) for o in outs)
    prob = torch.full((n, P), PAD, dtype=torch.long)
    out = torch.full((n, O), PAD, dtype=torch.long)
    for i, (p, o) in enumerate(zip(probs, outs)):
        prob[i, :len(p)] = torch.tensor(p)
        out[i, :len(o)] = torch.tensor(o)
    return prob.to(device), (prob == PAD).to(device), out.to(device)


def _sin_pos(n: int, d: int, device):
    half = d // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=device).float() / half)
    pos = torch.arange(n, device=device).float()
    args = pos[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class LatentRollout(nn.Module):
    def __init__(self, d: int = 256, heads: int = 4, enc_layers: int = 2,
                 dec_layers: int = 3, max_pos: int = 512):
        super().__init__()
        self.cfg = {"d": d, "heads": heads, "enc_layers": enc_layers,
                    "dec_layers": dec_layers, "max_pos": max_pos}
        self.emb = nn.Embedding(VOCAB, d)
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0,
                                         batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, enc_layers, enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0,
                                         batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(dec, dec_layers)
        self.state0 = nn.Linear(d, d)
        self.gru = nn.GRUCell(d, d)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB)

    def encode(self, prob, pmask):
        B, T = prob.shape
        x = self.emb(prob) + _sin_pos(T, self.cfg["d"], prob.device)[None]
        mem = self.enc(x, src_key_padding_mask=pmask)
        keep = (~pmask).float().unsqueeze(-1)
        pooled = (mem * keep).sum(1) / keep.sum(1).clamp_min(1.0)
        return mem, torch.tanh(self.state0(pooled))

    def step(self, h, prev_tokens, mem, pmask):
        """One rollout step: decoder reads [h ; previous tokens], predicts next."""
        B, L = prev_tokens.shape
        emb = self.emb(prev_tokens) + _sin_pos(L, self.cfg["d"], prev_tokens.device)[None]
        tgt = torch.cat([h.unsqueeze(1), emb], dim=1)
        causal = torch.triu(torch.ones(L + 1, L + 1, dtype=torch.bool, device=tgt.device), 1)
        out = self.dec(tgt, mem, tgt_mask=causal, memory_key_padding_mask=pmask)
        return self.head(self.ln(out[:, 0]))

    def forward_teacher(self, prob, pmask, target):
        mem, h = self.encode(prob, pmask)
        loss = 0.0
        for t in range(target.size(1)):
            logits = self.step(h, target[:, :t], mem, pmask)
            loss = loss + nn.functional.cross_entropy(logits, target[:, t], ignore_index=PAD)
            h = self.gru(self.emb(target[:, t]), h)
        return loss / max(target.size(1), 1)

    @torch.no_grad()
    def generate(self, prob, pmask, max_len: int = 64):
        mem, h = self.encode(prob, pmask)
        B = prob.size(0)
        out = torch.full((B, 0), PAD, dtype=torch.long, device=prob.device)
        done = torch.zeros(B, dtype=torch.bool, device=prob.device)
        for _ in range(max_len):
            logits = self.step(h, out, mem, pmask)
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, EOS), nxt)
            out = torch.cat([out, nxt[:, None]], dim=1)
            done |= nxt == EOS
            h = self.gru(self.emb(nxt), h)
            if bool(done.all()):
                break
        return out


def oracle_steps(problem_tokens_row):
    """Recompute the intermediate results from a padded problem row."""
    toks = [int(t) for t in problem_tokens_row if int(t) != PAD]
    acc, out = int(toks[1]), []
    rest = toks[2:]
    for k in range(0, len(rest), 2):
        op, v = rest[k], rest[k + 1]
        acc = acc + v if op == PLUS else acc - v if op == MINUS else acc * v
        out.append(acc)
    return out


def accuracy(model, lengths, n=256, seed=1234, device="cuda", batch=64):
    rng = random.Random(seed)
    ok = total = 0
    per_len = {}
    for L in lengths:
        good = 0
        for _ in range(max(1, n // batch)):
            prob, pmask, _ = make_batch(rng, batch, [L], device)
            ys = model.generate(prob, pmask, max_len=L + 8)
            for i in range(batch):
                got = ys[i, :L].tolist()
                total += 1
                hit = got == oracle_steps(prob[i].tolist())
                good += hit
                ok += hit
        per_len[str(L)] = round(good / max(1, batch * max(1, n // batch)), 4)
    return {"exact": round(ok / max(total, 1), 4), "per_len": per_len, "n": total}


def train(steps: int = 20000, batch: int = 256, lr: float = 3e-4, d: int = 256,
          max_train_len: int = 10, seed: int = 0, device: str = "cuda",
          out: str = "work/v2", eval_every: int = 2000, log=print) -> dict:
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = LatentRollout(d=d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history, t0 = [], time.monotonic()
    for step in range(1, steps + 1):
        prob, pmask, target = make_batch(rng, batch, list(range(2, max_train_len + 1)), device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = model.forward_teacher(prob, pmask, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 500 == 0:
            log(f"step {step} loss={loss.item():.4f} ({(time.monotonic()-t0)/step*1000:.0f} ms/step)")
        if step % eval_every == 0 or step == steps:
            model.eval()
            idr = accuracy(model, list(range(2, max_train_len + 1)), n=128, device=device)
            ood = accuracy(model, [11, 12, 16, 20, 30, 40], n=128, device=device)
            model.train()
            rec = {"step": step, "loss": round(loss.item(), 4), "id": idr["exact"],
                   "ood": ood["exact"], "ood_per_len": ood["per_len"]}
            history.append(rec)
            log(f"  EVAL step {step}: ID={idr['exact']:.3f} OOD={ood['exact']:.3f} {ood['per_len']}")
    Path(out).mkdir(parents=True, exist_ok=True)
    path = Path(out) / f"latent_rollout_{seed}.pt"
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": model.cfg, "history": history,
                "max_train_len": max_train_len}, path)
    return {"path": str(path), "history": history,
            "params": sum(p.numel() for p in model.parameters())}


def load(path: str, device: str = "cuda") -> LatentRollout:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = LatentRollout(**{k: blob["config"][k] for k in
                             ("d", "heads", "enc_layers", "dec_layers", "max_pos")})
    model.load_state_dict(blob["state_dict"])
    return model.to(device).eval()


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--steps", type=int, default=20000); tr.add_argument("--batch", type=int, default=256)
    tr.add_argument("--lr", type=float, default=3e-4); tr.add_argument("--d", type=int, default=256)
    tr.add_argument("--max-train-len", type=int, default=10); tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default="cuda"); tr.add_argument("--out", default="work/v2")
    tr.add_argument("--eval-every", type=int, default=2000)
    ev = sub.add_parser("eval")
    ev.add_argument("--ckpt", required=True); ev.add_argument("--max-len", type=int, default=40)
    ev.add_argument("--device", default="cuda"); ev.add_argument("--n", type=int, default=256)
    ev.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        print(json.dumps(train(steps=args.steps, batch=args.batch, lr=args.lr, d=args.d,
                               max_train_len=args.max_train_len, seed=args.seed,
                               device=args.device, out=args.out, eval_every=args.eval_every),
                         indent=2))
        return 0
    model = load(args.ckpt, device=args.device)
    lens = list(range(2, args.max_len + 1))
    res = accuracy(model, lens, n=args.n, device=args.device)
    print(json.dumps(res, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())