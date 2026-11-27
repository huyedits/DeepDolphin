"""Load the DART runtime + pipeline with an optional decoder override."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path


def load_runtime(dart_dir: str):
    code = str(Path(dart_dir) / "code")
    if code not in sys.path:
        sys.path.insert(0, code)
    M = importlib.import_module("model")
    S = importlib.import_module("sim")
    D = importlib.import_module("data")
    return M, S, D


def _load_decoder(torch, base, ck, decoder_path):
    if decoder_path and Path(decoder_path).exists():
        if str(decoder_path).endswith(".safetensors"):
            from safetensors.torch import load_file
            base.decoder.load_state_dict(load_file(str(decoder_path)))
        else:
            base.decoder.load_state_dict(torch.load(decoder_path, map_location="cpu"))
    else:
        from safetensors.torch import load_file
        base.decoder.load_state_dict(load_file(str(ck / "dec_long.safetensors")))


def load_pipeline(dart_dir: str, device: str = "cuda", decoder_path: str | None = None):
    import torch
    from safetensors.torch import load_file
    M, S, D = load_runtime(dart_dir)
    ck = Path(dart_dir) / "checkpoints"
    base = M.DART(M.Config(d=256, use_thoughts=True, rope=True, decoder_pad_mask=True,
                           plan_required=True, stable_sampler=True,
                           per_sample_guidance=True, slot_pos=True, slots=14)).to(device)
    base.load_state_dict(load_file(str(ck / "hybrid_long2.safetensors")), strict=False)
    _load_decoder(torch, base, ck, decoder_path)
    flat = load_file(str(ck / "sim_long.safetensors"))
    sim = S.Simulator(256, 4, 3, 14, 1006, rope=True).to(device)
    sim.load_state_dict({k[4:]: v for k, v in flat.items() if k.startswith("sim.")})
    judge = S.Judge(256, 4, 2).to(device)
    judge.load_state_dict({k[6:]: v for k, v in flat.items() if k.startswith("judge.")})
    base.encoder.load_state_dict({k[8:]: v for k, v in flat.items() if k.startswith("encoder.")})
    base.eval(); sim.eval(); judge.eval()
    for m in (base, sim, judge):
        for p in m.parameters():
            p.requires_grad_(False)
    return M, S, D, base, sim, judge