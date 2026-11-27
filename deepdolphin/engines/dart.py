"""DART adapter — ONE reasoning engine behind the stable interface.

DART is loaded from a *configurable runtime directory* (env
`DEEPDOLPHIN_DART_HOME` or the `dart_home` argument). Nothing here imports a
Symbio package or hardcodes a repository path. The adapter converts a task
("start + ops" chain) into DART problem tokens, runs the plan-required pipeline
(propose -> simulate -> judge -> iterate -> decode), and returns the results.

The DART runtime is expected to contain `model.py`, `sim.py`, `data.py`, and the
checkpoints named in Settings. If it is absent, constructing the engine raises a
clear error and the rest of DeepDolphin keeps working with other engines.
"""
from __future__ import annotations

import hashlib
import importlib
import sys
import threading
import time
from pathlib import Path

from .base import (EngineDescriptor, EngineResult, ExecutionContext,
                   ReasoningEngine, ResourceUsage, TaskSpec)


def _sha16(path: str | None) -> str | None:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def load_runtime(home: str):
    """Import DART's model/sim/data modules from a directory, not a repo layout."""
    home = str(Path(home).resolve())
    if not Path(home, "sim.py").exists():
        raise FileNotFoundError(f"DART runtime not found at {home} (need model.py/sim.py/data.py)")
    added = home not in sys.path
    if added:
        sys.path.insert(0, home)
    try:
        # `sim` imports `model` by name, so both must be importable together.
        model = importlib.import_module("model")
        sim = importlib.import_module("sim")
        data = importlib.import_module("data")
    finally:
        if added and home in sys.path:
            sys.path.remove(home)
    return model, sim, data


class DARTEngine(ReasoningEngine):
    def __init__(self, dart_home: str, base_checkpoint: str, sim_checkpoint: str,
                 decoder_checkpoint: str | None = None, slots: int = 14,
                 max_train_len: int = 10, device: str = "cuda"):
        if not dart_home:
            raise ValueError("dart_home is required (set DEEPDOLPHIN_DART_HOME)")
        self.dart_home = dart_home
        self.model_mod, self.sim_mod, self.data_mod = load_runtime(dart_home)
        self.base_checkpoint = base_checkpoint
        self.sim_checkpoint = sim_checkpoint
        self.decoder_checkpoint = decoder_checkpoint
        self.slots = slots
        self.max_train_len = max_train_len
        self.device = device
        self._lock = threading.Lock()       # torch forwards are not concurrency-safe
        self._loaded = None
        self.descriptor = EngineDescriptor(
            name="dart", version=importlib.import_module("deepdolphin").__version__,
            checkpoint_id=_sha16(base_checkpoint),
            capabilities=["chain"], meta={"slots": slots, "max_train_len": max_train_len})

    # -- lazy model load -----------------------------------------------------
    def _models(self):
        if self._loaded is not None:
            return self._loaded
        import torch
        M, S, D = self.model_mod, self.sim_mod, self.data_mod
        cfg = M.Config(d=256, use_thoughts=True, rope=True, decoder_pad_mask=True,
                       plan_required=True, stable_sampler=True, per_sample_guidance=True,
                       slot_pos=True, slots=self.slots)
        base = M.DART(cfg).to(self.device)
        base.load_state_dict(torch.load(self.base_checkpoint, map_location=self.device), strict=False)
        if self.decoder_checkpoint:
            base.decoder.load_state_dict(torch.load(self.decoder_checkpoint, map_location=self.device))
        ck = torch.load(self.sim_checkpoint, map_location=self.device)
        sim = S.Simulator(256, 4, 3, self.slots, cfg.vocab, rope=True).to(self.device)
        sim.load_state_dict(ck["sim"])
        judge = S.Judge(256, 4, 2).to(self.device)
        judge.load_state_dict(ck["judge"])
        if "encoder" in ck:
            base.encoder.load_state_dict(ck["encoder"])
        base.eval(); sim.eval(); judge.eval()
        for m in (base, sim, judge):
            for p in m.parameters():
                p.requires_grad_(False)
        self._loaded = (torch, base, sim, judge, cfg)
        return self._loaded

    # -- execution -----------------------------------------------------------
    def execute(self, task: TaskSpec, ctx: ExecutionContext) -> EngineResult:
        t0 = time.monotonic()
        usage = ResourceUsage()
        try:
            ctx.check_alive()
            torch, base, sim, judge, cfg = self._models()
            D = self.data_mod
            inp = task.input
            start = int(inp["start"])
            ops = inp["ops"]
            ids = [D.START, start]
            for sym, val in ops:
                ids += [D.OP_TOK[sym], int(val)]
            problem = torch.tensor([ids], dtype=torch.long, device=self.device)
            pmask = problem == D.PAD
            usage.tokens_in = len(ids)
            usage.steps = len(ops)
            with self._lock:
                ctx.check_alive()
                with torch.no_grad():
                    ys, traj, score = self.sim_mod.generate_with_sim(
                        base, sim, judge, problem, pmask, rounds=6, energy_scale=3.0, tau=0.9)
            L = len(ops)
            results = ys[0, :L].tolist()
            usage.tokens_out = len(results)
            usage.wall_ms = (time.monotonic() - t0) * 1000
            return EngineResult(
                ok=True,
                output={"results": results, "simulation": traj[0, :L].tolist(),
                        "consistency": float(score[0])},
                resource=usage,
                metadata={"engine": "dart", "checkpoint_id": self.descriptor.checkpoint_id,
                          "rounds": 6, "energy_scale": 3.0})
        except Exception as e:
            usage.wall_ms = (time.monotonic() - t0) * 1000
            return EngineResult(ok=False, error=f"{type(e).__name__}: {e}", resource=usage,
                                metadata={"engine": "dart"})