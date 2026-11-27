"""DART v1.0.0 adapter for the application.

Explicit contract — DART accepts ONLY validated chain arithmetic:
    {"type": "chain_arithmetic", "start": 0..20, "ops": [["+"|"-"|"*", 0..9], ...]}
with 2..10 steps (its trained envelope). Anything else is rejected so the caller
(the Qwen layer) answers alone and never pretends DART solved it.

Weights are the frozen v1.0.0 safetensors; loading is read-only and does not
modify DART.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import sys
import threading
from pathlib import Path

OPS = {"+", "-", "*"}
START_MAX, OPERAND_MAX, MIN_STEPS, MAX_STEPS = 20, 9, 2, 10


class DARTUnavailable(RuntimeError):
    pass


class DARTUnsupported(ValueError):
    pass


def _sha16(p: Path) -> str | None:
    if not p.exists():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def validate_task(task: dict) -> dict:
    if not isinstance(task, dict) or task.get("type") != "chain_arithmetic":
        raise DARTUnsupported("not a chain_arithmetic task")
    start = int(task["start"])
    ops = task["ops"]
    if not (0 <= start <= START_MAX):
        raise DARTUnsupported(f"start {start} outside DART's validated range 0..{START_MAX}")
    if not (MIN_STEPS <= len(ops) <= MAX_STEPS):
        raise DARTUnsupported(f"{len(ops)} steps outside DART's validated range {MIN_STEPS}..{MAX_STEPS}")
    out = []
    for pair in ops:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] in OPS):
            raise DARTUnsupported(f"bad op {pair!r}")
        v = int(pair[1])
        if not (0 <= v <= OPERAND_MAX):
            raise DARTUnsupported(f"operand {v} outside DART's validated range 0..{OPERAND_MAX}")
        out.append([pair[0], v])
    return {"type": "chain_arithmetic", "start": start, "ops": out}


class DARTTool:
    def __init__(self, dart_dir: str | None, device: str = "cuda", decode_mode: str = "length"):
        self.dir = Path(dart_dir) if dart_dir else None
        self.device = device
        self.decode_mode = decode_mode
        self._loaded = None
        self._lock = threading.Lock()
        self.load_error: str | None = None
        self._hashes = {}

    def available(self) -> bool:
        return self._loaded is not None

    def health(self) -> dict:
        return {"available": self.available(), "error": self.load_error, "dir": str(self.dir) if self.dir else None}

    # -- load ----------------------------------------------------------------
    def _load(self):
        if self._loaded is not None:
            return self._loaded
        with self._lock:
            if self._loaded is not None:
                return self._loaded
            if not self.dir or not (self.dir / "code" / "model.py").exists():
                self.load_error = f"DART runtime not found at {self.dir}"
                raise DARTUnavailable(self.load_error)
            code = str(self.dir / "code")
            if code not in sys.path:
                sys.path.insert(0, code)
            try:
                import torch
                from safetensors.torch import load_file
                M = importlib.import_module("model")
                S = importlib.import_module("sim")
                D = importlib.import_module("data")
                ck = self.dir / "checkpoints"
                base = M.DART(M.Config(d=256, use_thoughts=True, rope=True, decoder_pad_mask=True,
                                       plan_required=True, stable_sampler=True,
                                       per_sample_guidance=True, slot_pos=True, slots=14)).to(self.device)
                base.load_state_dict(load_file(ck / "hybrid_long2.safetensors"), strict=False)
                base.decoder.load_state_dict(load_file(ck / "dec_long.safetensors"))
                flat = load_file(ck / "sim_long.safetensors")
                sim = S.Simulator(256, 4, 3, 14, 1006, rope=True).to(self.device)
                sim.load_state_dict({k[4:]: v for k, v in flat.items() if k.startswith("sim.")})
                judge = S.Judge(256, 4, 2).to(self.device)
                judge.load_state_dict({k[6:]: v for k, v in flat.items() if k.startswith("judge.")})
                base.encoder.load_state_dict({k[8:]: v for k, v in flat.items() if k.startswith("encoder.")})
                base.eval(); sim.eval(); judge.eval()
                for m in (base, sim, judge):
                    for p in m.parameters():
                        p.requires_grad_(False)
                self._hashes = {n: _sha16(ck / n) for n in
                                ["hybrid_long2.safetensors", "dec_long.safetensors", "sim_long.safetensors"]}
                self._loaded = (torch, base, sim, judge, D, S)
                return self._loaded
            except Exception as e:  # noqa: BLE001
                self.load_error = f"{type(e).__name__}: {e}"
                raise DARTUnavailable(self.load_error) from e

    def metadata(self) -> dict:
        return {"engine": "dart", "version": "1.0.0", "status": "validated research prototype",
                "capabilities": ["chain_arithmetic"], "slots": 14,
                "validated": {"start": [0, START_MAX], "operand": [0, OPERAND_MAX],
                              "steps": [MIN_STEPS, MAX_STEPS]},
                "checkpoints": self._hashes}

    # -- run -----------------------------------------------------------------
    def run(self, task: dict) -> dict:
        task = validate_task(task)
        torch, base, sim, judge, D, S = self._load()
        ids = [D.START, task["start"]]
        for sym, v in task["ops"]:
            ids += [D.OP_TOK[sym], v]
        problem = torch.tensor([ids], device=self.device)
        pmask = problem == D.PAD
        L = len(task["ops"])
        with self._lock, torch.no_grad():
            if self.decode_mode == "length":
                # stop after the L required tokens (outputs preserved; measured -25% latency)
                mem = base.encode_problem(problem, pmask)
                z, _ = base.sample_thoughts(mem, pmask, 1)
                traj = sim.rollout(mem, pmask, base.emb, problem[:, 1])
                with torch.enable_grad():
                    zg, _ = S.guided_refine(base, judge, mem, pmask, z, base.emb(traj),
                                            rounds=6, scale=0.0, energy_scale=3.0, tau=0.9)
                ys = S.decode_with_thoughts(base, problem, zg,
                                            torch.zeros(1, 14, dtype=torch.bool, device=self.device), L)
                score = None
            else:
                ys, traj, score = S.generate_with_sim(base, sim, judge, problem, pmask,
                                                      rounds=6, energy_scale=3.0)
        return {"type": "chain_arithmetic", "results": ys[0, :L].tolist(),
                "simulation": traj[0, :L].tolist(),
                "consistency": (float(score[0]) if score is not None else None),
                "final": int(ys[0, L - 1]), "decode_mode": self.decode_mode,
                "checkpoint": self._hashes.get("hybrid_long2.safetensors")}