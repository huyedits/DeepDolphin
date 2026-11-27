"""Application settings for the conversational DeepDolphin app.

No machine-specific paths are hardcoded. Resolution order for each value:
  1. environment variable
  2. config file (--config / DEEPDOLPHIN_APP_CONFIG, JSON)
  3. model/checkpoint ids resolved through the Hugging Face cache/downloader
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class AppSettings:
    # Qwen (natural language). Default is the HF repo id; transformers resolves
    # the local cache automatically (or downloads on first use).
    qwen_model: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_QWEN_MODEL", "Qwen/Qwen3.6-35B-A3B"))
    qwen_revision: str | None = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_QWEN_REVISION") or None)
    device: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DEVICE", "auto"))
    dtype: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DTYPE", "bfloat16"))
    max_new_tokens: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_MAX_NEW_TOKENS", "512")))
    temperature: float = field(default_factory=lambda: float(os.getenv("DEEPDOLPHIN_TEMPERATURE", "0.7")))
    thinking: bool = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_THINKING", "0") == "1")

    # DART (structured reasoning). Directory containing code/ + checkpoints/.
    dart_dir: str | None = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_DIR") or None)
    dart_repo: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_REPO", "HuyEdits/DeepDolphin-DART"))
    dart_enabled: bool = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_ENABLED", "1") == "1")
    # decode mode: "length" (measured optimisation, outputs preserved) or "standard"
    dart_decode: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DART_DECODE", "length"))

    # App
    db_url: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_DB", str(Path.home() / ".deepdolphin" / "app.db")))
    default_mode: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_MODE", "augmented"))
    host: str = field(default_factory=lambda: os.getenv("DEEPDOLPHIN_HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("DEEPDOLPHIN_PORT", "7860")))

    @classmethod
    def load(cls, config_path: str | None = None) -> "AppSettings":
        s = cls()
        path = config_path or os.getenv("DEEPDOLPHIN_APP_CONFIG")
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text())
            for k, v in data.items():
                if hasattr(s, k):
                    setattr(s, k, v)
        s.ensure_dirs()
        return s

    def ensure_dirs(self) -> None:
        if self.db_url.startswith("sqlite:///"):
            Path(self.db_url[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
        elif not self.db_url.startswith(("postgres://", "postgresql://")):
            Path(self.db_url).parent.mkdir(parents=True, exist_ok=True)

    def public_dict(self) -> dict:
        d = asdict(self)
        d.pop("dart_dir", None)  # local path, not user-facing
        return d

    def resolve_dart_dir(self) -> str | None:
        if self.dart_dir:
            return self.dart_dir
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(self.dart_repo, allow_patterns=[
                "code/*.py", "checkpoints/*.safetensors", "config.json", "FROZEN.md", "README.md"],
                local_files_only=os.getenv("HF_HUB_OFFLINE", "0") == "1")
        except Exception:
            return None