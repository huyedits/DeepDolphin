"""Profile DART decoder inference: cold vs warm, stages, decode steps, memory.

Compares checkpoints under identical conditions with seeded sampling and warmup.
    python tools/profile_decoder_latency.py --a frozen --b <candidate.pt> [--c <candidate.pt>]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepdolphin.app.settings import AppSettings
from deepdolphin.learning.dart_runtime import load_pipeline, load_runtime
from deepdolphin.learning.evaluation import CATEGORIES, protected_suite

FROZEN = "frozen"


def sha16(p: str) -> str | None:
    if not p or p == FROZEN:
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def set_decoder(base, ck, path):
    if path == FROZEN:
        base.decoder.load_state_dict(load_file(str(ck / "dec_long.safetensors")))
    else:
        base.decoder.load_state_dict(torch.load(path, map_location="cpu"))


def decode_counted(base, D, problem, thoughts, slot_mask, max_len=12):
    cfg = base.cfg
    B = problem.size(0)
    ys = torch.full((B, 0), 0, dtype=torch.long, device=problem.device)
    done = torch.zeros(B, dtype=torch.bool, device=problem.device)
    steps = 0
    for _ in range(max_len):
        start = torch.full((B, 1), cfg.vocab - 1, device=problem.device, dtype=torch.long)
        shifted = torch.cat([start, ys], dim=1)
        seq = torch.cat([problem, shifted], dim=1)
        spm = torch.cat([problem == D.PAD,
                         torch.zeros(B, shifted.size(1), dtype=torch.bool, device=problem.device)], dim=1)
        logits = base.decoder(base.embed(seq), thoughts, slot_mask, seq_pad_mask=spm)
        nxt = logits[:, -1].argmax(-1)
        nxt = torch.where(done, torch.full_like(nxt, cfg.vocab - 1), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt == cfg.vocab - 2
        steps += 1
        if bool(done.all()):
            break
    return ys, steps


def run_case(decoder_path, suite, dart_dir, device, seeds=(0, 1, 2), warmup=5, decode_mode="standard"):
    M, S, D, base, sim, judge = load_pipeline(dart_dir, device=device)
    ck = Path(dart_dir) / "checkpoints"
    set_decoder(base, ck, decoder_path)
    slot_mask = torch.zeros(1, 14, dtype=torch.bool, device=device)

    def one(t):
        max_len = 12 if decode_mode == "standard" else len(t["problem"]["ops"])
        ids = [D.START, t["problem"]["start"]]
        for sym, v in t["problem"]["ops"]:
            ids += [D.OP_TOK[str(sym)], int(v)]
        problem = torch.tensor([ids], device=device)
        pmask = problem == D.PAD
        with torch.no_grad():
            mem = base.encode_problem(problem, pmask)
            t_enc = time.monotonic()
            z, sm = base.sample_thoughts(mem, pmask, 1)
            t_plan = time.monotonic()
            traj = sim.rollout(mem, pmask, base.emb, problem[:, 1])
            t_sim = time.monotonic()
            with torch.enable_grad():
                zg, _ = S.guided_refine(base, judge, mem, pmask, z.clone(), base.emb(traj),
                                        rounds=6, scale=0.0, energy_scale=3.0, tau=0.9)
            t_guide = time.monotonic()
            ys, steps = decode_counted(base, D, problem, zg, slot_mask, max_len)
            t_dec = time.monotonic()
        L = len(t["problem"]["ops"])
        ok = ys[0, :L].tolist() == t["expected_steps"]
        return ok, steps, {"encode": (t_enc - (t_dec - (t_dec - t_enc))) , "plan": t_plan - t_enc,
                          "sim": t_sim - t_plan, "guide": t_guide - t_sim, "decode": t_dec - t_guide}

    # cold start: first call after load
    torch.manual_seed(1234)
    t0 = time.monotonic()
    first = one(suite[0])
    cold_ms = (time.monotonic() - t0) * 1000

    # warmup (discarded)
    for t in suite[:warmup]:
        one(t)

    per_seed = []
    for seed in seeds:
        torch.manual_seed(seed)
        lat, steps_l, per_cat, fails = [], [], {c: [0, 0] for c in CATEGORIES}, 0
        rows = []
        stages = {"encode": 0.0, "plan": 0.0, "sim": 0.0, "guide": 0.0, "decode": 0.0}
        for t in suite:
            t0 = time.monotonic()
            ok, steps, st = one(t)
            dt = (time.monotonic() - t0) * 1000
            lat.append(dt); steps_l.append(steps)
            for k in stages: stages[k] += st[k]
            per_cat[t["difficulty"]][0] += int(ok); per_cat[t["difficulty"]][1] += 1
            if not ok: fails += 1
            rows.append({"id": t["id"], "difficulty": t["difficulty"], "ok": ok, "steps": steps, "ms": round(dt, 1)})
        lat_sorted = sorted(lat)
        per_seed.append({
            "seed": seed, "n": len(suite), "exact": sum(r["ok"] for r in rows) / len(rows),
            "per_category": {c: (per_cat[c][0] / per_cat[c][1] if per_cat[c][1] else None) for c in CATEGORIES},
            "mean_ms": round(statistics.mean(lat), 1), "median_ms": round(statistics.median(lat), 1),
            "p95_ms": round(lat_sorted[int(0.95 * len(lat_sorted)) - 1], 1),
            "mean_decode_steps": round(statistics.mean(steps_l), 2),
            "stages_mean_ms": {k: round((v / len(suite)) * 1000, 1) for k, v in stages.items()},
            "failures": fails, "per_example": rows,
        })
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
    return {"decoder": decoder_path, "sha16": sha16(decoder_path), "cold_ms": round(cold_ms, 1),
            "peak_vram_gib": round(peak, 2), "seeds": per_seed}


def aggregate(case):
    acc = [s["exact"] for s in case["seeds"]]
    lat = [s["mean_ms"] for s in case["seeds"]]
    med = [s["median_ms"] for s in case["seeds"]]
    p95 = [s["p95_ms"] for s in case["seeds"]]
    steps = [s["mean_decode_steps"] for s in case["seeds"]]
    return {"decoder": case["decoder"], "sha16": case["sha16"], "cold_ms": case["cold_ms"],
            "accuracy_mean": round(statistics.mean(acc), 4), "accuracy_std": round(statistics.stdev(acc), 4) if len(acc) > 1 else 0.0,
            "latency_mean_ms": round(statistics.mean(lat), 1), "latency_std": round(statistics.stdev(lat), 1) if len(lat) > 1 else 0.0,
            "median_ms": round(statistics.mean(med), 1), "p95_ms": round(statistics.mean(p95), 1),
            "mean_decode_steps": round(statistics.mean(steps), 2),
            "peak_vram_gib": case["peak_vram_gib"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=FROZEN)
    ap.add_argument("--b", required=True)
    ap.add_argument("--c", default=None)
    ap.add_argument("--out", default="bench_runs/latency")
    ap.add_argument("--a-mode", choices=["standard", "length"], default="standard")
    ap.add_argument("--b-mode", choices=["standard", "length"], default="standard")
    ap.add_argument("--c-mode", choices=["standard", "length"], default="length")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    s = AppSettings.load()
    dart = s.resolve_dart_dir()
    suite = protected_suite(str(Path(args.out) / "regression_snapshot.json"))
    dev = "cuda"
    torch.cuda.reset_peak_memory_stats()
    result = {"suite": "protected/regression (30 tasks)", "device": dev, "cases": {}}
    seeds = tuple(int(x) for x in args.seeds.split(","))
    for name, path, mode in (("A_stable", args.a, args.a_mode), ("B_candidate", args.b, args.b_mode), ("C_optimised", args.c, args.c_mode)):
        if not path:
            continue
        print(f"[profile] {name}: {path} mode={mode}", flush=True)
        case = run_case(path, suite, dart, dev, seeds=seeds, decode_mode=mode)
        result["cases"][name] = case
        agg = aggregate(case)
        result.setdefault("summary", {})[name] = {**agg, "decode_mode": mode}
        print(json.dumps(agg, indent=2), flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "profile.json").write_text(json.dumps(result, indent=2))
    print(f"saved {args.out}/profile.json", flush=True)


if __name__ == "__main__":
    main()