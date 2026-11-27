"""Qwen3.6-35B-A3B local inference engine.

Lazy-loaded, streaming, with hardware checks and clear startup errors. Owns only
natural-language generation; it knows nothing about DART.
"""
from __future__ import annotations

import threading
import time
from typing import Iterator

from .settings import AppSettings


class EngineNotAvailable(RuntimeError):
    pass


class QwenEngine:
    def __init__(self, settings: AppSettings):
        self.s = settings
        self._tok = None
        self._model = None
        self._device = None
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()   # one generation at a time per process
        self._load_error: str | None = None
        self.load_seconds: float | None = None

    # -- lifecycle -----------------------------------------------------------
    def _pick_device(self):
        import torch
        if self.s.device != "auto":
            return self.s.device
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self):
        if self._model is not None or self._load_error:
            return
        with self._load_lock:
            if self._model is not None or self._load_error:
                return
            t0 = time.monotonic()
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                device = self._pick_device()
                if device == "cuda":
                    free, total = torch.cuda.mem_get_info()
                    free_gib = free / 2**30
                    if free_gib < 72 and self.s.dtype == "bfloat16":
                        raise EngineNotAvailable(
                            f"not enough free VRAM: {free_gib:.0f} GiB free, ~72 GiB needed for bf16. "
                            "Free GPU memory, use a smaller dtype/model, or set DEEPDOLPHIN_DEVICE=cpu "
                            "(very slow).")
                dtype = getattr(torch, self.s.dtype)
                self._tok = AutoTokenizer.from_pretrained(self.s.qwen_model, trust_remote_code=True,
                                                          revision=self.s.qwen_revision)
                kwargs = dict(dtype=dtype, trust_remote_code=True, device_map=device,
                              revision=self.s.qwen_revision)
                try:
                    self._model = AutoModelForCausalLM.from_pretrained(self.s.qwen_model, **kwargs)
                except TypeError:
                    kwargs.pop("dtype", None)
                    kwargs["torch_dtype"] = dtype
                    self._model = AutoModelForCausalLM.from_pretrained(self.s.qwen_model, **kwargs)
                self._model.eval()
                self._device = device
                self.load_seconds = round(time.monotonic() - t0, 2)
            except EngineNotAvailable as e:
                self._load_error = str(e)
                raise
            except Exception as e:  # noqa: BLE001
                self._load_error = f"{type(e).__name__}: {e}"
                raise EngineNotAvailable(self._load_error) from e

    def available(self) -> bool:
        return self._model is not None

    def health(self) -> dict:
        return {"loaded": self.available(), "error": self._load_error,
                "device": self._device, "load_seconds": self.load_seconds}

    # -- metadata ------------------------------------------------------------
    def metadata(self) -> dict:
        import torch
        nparams = None
        if self._model is not None:
            nparams = sum(p.numel() for p in self._model.parameters())
        return {
            "engine": "qwen",
            "model_id": self.s.qwen_model,
            "revision": self.s.qwen_revision,
            "architecture": "Qwen3.5-MoE (Qwen3_5MoeForConditionalGeneration)",
            "dtype": self.s.dtype,
            "device": self._device,
            "parameters": nparams,
            "context_window": 262144,
            "license": "Apache-2.0",
            "thinking": self.s.thinking,
            "max_new_tokens": self.s.max_new_tokens,
        }

    # -- inference -----------------------------------------------------------
    def _prompt(self, messages: list[dict]) -> str:
        try:
            return self._tok.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
                enable_thinking=self.s.thinking)
        except TypeError:
            return self._tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)

    def _inputs(self, messages):
        import torch
        text = self._prompt(messages)
        return self._tok(text, return_tensors="pt").to(self._device)

    def stream(self, messages: list[dict], max_new_tokens: int | None = None) -> Iterator[str]:
        self.load()
        import torch
        from transformers import TextIteratorStreamer
        inputs = self._inputs(messages)
        streamer = TextIteratorStreamer(self._tok, skip_prompt=True, skip_special_tokens=True)
        err: list[Exception] = []
        params = dict(max_new_tokens=max_new_tokens or self.s.max_new_tokens,
                      do_sample=self.s.temperature > 0,
                      temperature=max(self.s.temperature, 1e-5),
                      top_p=0.95)

        def run():
            try:
                with torch.no_grad():
                    self._model.generate(**inputs, streamer=streamer, **params)
            except Exception as e:  # noqa: BLE001
                err.append(e)
            finally:
                try:
                    streamer.end()
                except Exception:
                    pass

        th = threading.Thread(target=run, daemon=True)
        with self._gen_lock:
            th.start()
            for chunk in streamer:
                yield chunk
            th.join()
        if err:
            raise err[0]

    def complete(self, messages: list[dict], max_new_tokens: int | None = None,
                 temperature: float | None = None) -> dict:
        self.load()
        import torch
        inputs = self._inputs(messages)
        temp = self.s.temperature if temperature is None else temperature
        with self._gen_lock, torch.no_grad():
            out = self._model.generate(
                **inputs, max_new_tokens=max_new_tokens or self.s.max_new_tokens,
                do_sample=temp > 0, temperature=max(temp, 1e-5), top_p=0.95,
                return_dict_in_generate=True, output_scores=False)
        prompt_len = inputs["input_ids"].shape[-1]
        gen = out.sequences[0][prompt_len:]
        text = self._tok.decode(gen, skip_special_tokens=True)
        return {"text": text, "tokens_in": int(prompt_len), "tokens_out": int(gen.shape[-1])}