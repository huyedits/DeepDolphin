"""Independent per-component training pipelines.

Each component has its own trainer and produces a separate candidate checkpoint.
Components are never updated simultaneously, and nothing is written in place.
"""
from __future__ import annotations

import json
import random
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import torch

from .dart_runtime import load_pipeline
from .lora import encode, lora_target_modules


@dataclass
class TrainResult:
    ok: bool
    candidate_path: str | None = None
    seconds: float = 0.0
    config: dict | None = None
    error: str | None = None


def _decode_arithmetic(rows):
    out = []
    for e in rows:
        if e.get("domain") == "arithmetic_chain" and (e.get("candidate") or {}).get("final") is not None:
            out.append(e)
    return out


class DartDecoderTrainer:
    component = "dart_decoder"

    def __init__(self, dart_dir: str):
        self.dart_dir = dart_dir

    def train(self, examples, out_dir: str, steps: int = 300, batch: int = 32,
              lr: float = 2e-4, seed: int = 0, device: str = "cuda") -> TrainResult:
        t0 = time.monotonic()
        rows = _decode_arithmetic(examples)
        if len(rows) < 4:
            return TrainResult(False, error=f"need >=4 verified arithmetic examples, have {len(rows)}")
        torch.manual_seed(seed); random.seed(seed)
        M, S, D, base, sim, judge = load_pipeline(self.dart_dir, device=device)
        for p in base.parameters():
            p.requires_grad_(False)
        for p in base.decoder.parameters():
            p.requires_grad_(True)
        opt = torch.optim.AdamW(base.decoder.parameters(), lr=lr)

        def tokens(e):
            ids = [D.START, int(e["problem"]["start"])]
            for sym, v in e["problem"]["ops"]:
                ids += [D.OP_TOK[str(sym)], int(v)]
            return ids

        def pad(batch_ids):
            m = max(len(x) for x in batch_ids)
            t = torch.full((len(batch_ids), m), D.PAD, dtype=torch.long)
            for i, x in enumerate(batch_ids):
                t[i, :len(x)] = torch.tensor(x)
            return t.to(device)

        for step in range(1, steps + 1):
            batch_rows = [rows[random.randrange(len(rows))] for _ in range(min(batch, len(rows)))]
            prob = pad([tokens(e) for e in batch_rows])
            # targets: results + EOS
            tgt = torch.full((len(batch_rows), 14), D.PAD, dtype=torch.long)
            for i, e in enumerate(batch_rows):
                res = e["candidate"]["steps"]
                tgt[i, :len(res)] = torch.tensor(res)
                tgt[i, len(res)] = D.EOS
            tgt = tgt.to(device)
            B = prob.size(0)
            pmask = prob == D.PAD
            dec_problem = prob.clone(); dec_problem[:, 2:] = D.PAD
            dpad = dec_problem == D.PAD
            res_for_plan = torch.full((B, 14), D.PAD, dtype=torch.long)
            for i, e in enumerate(batch_rows):
                res_for_plan[i, :len(e["candidate"]["steps"])] = torch.tensor(e["candidate"]["steps"])
            res_for_plan = res_for_plan.to(device)
            shifted = torch.cat([torch.full((B, 1), D.PAD, dtype=torch.long, device=device),
                                 tgt[:, :-1]], dim=1)
            seq = torch.cat([dec_problem, shifted], dim=1)
            spm = torch.cat([dpad, torch.zeros(B, shifted.size(1), dtype=torch.bool, device=device)], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                with torch.no_grad():
                    thoughts = base.emb(res_for_plan)
                logits = base.decoder(base.embed(seq), thoughts,
                                      torch.zeros(B, 14, dtype=torch.bool, device=device),
                                      seq_pad_mask=spm)
                P = dec_problem.size(1)
                loss = torch.nn.functional.cross_entropy(
                    logits[:, P:].reshape(-1, base.cfg.vocab), tgt.reshape(-1), ignore_index=D.PAD)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(base.decoder.parameters(), 1.0); opt.step()

        out = Path(out_dir) / "checkpoints" / "dart_decoder"
        out.mkdir(parents=True, exist_ok=True)
        cid = uuid.uuid4().hex[:12]
        path = out / f"candidate_{cid}.pt"
        torch.save(base.decoder.state_dict(), path)
        return TrainResult(True, str(path), round(time.monotonic() - t0, 1),
                           {"steps": steps, "batch": batch, "lr": lr, "seed": seed,
                            "n_examples": len(rows), "component": "dart_decoder"})


class QwenAdapterTrainer:
    component = "qwen_adapter"

    def __init__(self, model_id: str, revision: str | None = None,
                 lora_keys: str = "self_attn.q_proj,self_attn.v_proj"):
        self.model_id = model_id
        self.revision = revision
        self.lora_keys = lora_keys

    def train(self, examples, out_dir: str, steps: int = 10, batch: int = 1, lr: float = 1e-4,
              seed: int = 0, device: str = "cuda") -> TrainResult:
        t0 = time.monotonic()
        try:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except Exception as e:  # noqa: BLE001
            return TrainResult(False, error=f"peft/transformers unavailable: {e}")
        rows = _decode_arithmetic(examples)
        if not rows:
            return TrainResult(False, error="no arithmetic examples")
        torch.manual_seed(seed)
        tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True, revision=self.revision)
        model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.bfloat16,
                                                     device_map=device, trust_remote_code=True,
                                                     revision=self.revision)
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, bias="none",
                         target_modules=lora_target_modules(self.lora_keys), task_type="CAUSAL_LM")
        model = get_peft_model(model, cfg)
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
        for step in range(1, steps + 1):
            e = rows[random.randrange(len(rows))]
            prompt = e["question"]
            answer = str(e["candidate"]["final"])
            msgs = [{"role": "user", "content": prompt + "\nEnd with 'The final answer is: <number>'."}]
            text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            enc = encode(text + answer, tok, max_len=512, mask_prompt=True)
            ids = torch.tensor([enc["input_ids"]], device=device)
            attn = torch.tensor([enc["attention_mask"]], device=device)
            labels = torch.tensor([enc["labels"]], device=device)
            out = model(input_ids=ids, attention_mask=attn, labels=labels)
            opt.zero_grad(set_to_none=True); out.loss.backward(); opt.step()
        outdir = Path(out_dir) / "checkpoints" / "qwen_adapter"
        outdir.mkdir(parents=True, exist_ok=True)
        cid = uuid.uuid4().hex[:12]
        path = outdir / f"candidate_{cid}"
        model.save_pretrained(str(path))
        return TrainResult(True, str(path), round(time.monotonic() - t0, 1),
                           {"steps": steps, "lr": lr, "seed": seed,
                            "n_examples": len(rows), "component": "qwen_adapter"})


class UnavailableTrainer:
    def __init__(self, component, reason):
        self.component = component
        self.reason = reason

    def train(self, *a, **k):
        return TrainResult(False, error=f"{self.component} training is not supported in this build: {self.reason}")


def registry(dart_dir: str, qwen_model: str, qwen_revision: str | None):
    from .dart_runtime import load_runtime
    _ = load_runtime(dart_dir)  # fail fast if the runtime is missing
    return {
        "dart_decoder": DartDecoderTrainer(dart_dir),
        "qwen_adapter": QwenAdapterTrainer(qwen_model, qwen_revision),
        "dart_planner": UnavailableTrainer("dart_planner", "planner fine-tune not implemented; frozen v1.0"),
        "dart_simulator": UnavailableTrainer("dart_simulator", "simulator/encoder fine-tune not implemented here"),
        "dart_evaluator": UnavailableTrainer("dart_evaluator", "evaluator fine-tune not implemented here"),
    }