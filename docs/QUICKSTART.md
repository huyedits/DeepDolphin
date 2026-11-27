# DeepDolphin quick start

## 1. Requirements

- Python ≥ 3.10.
- **NVIDIA/AMD GPU with ≥ 80 GB VRAM for bf16** (Qwen3.6-35B-A3B is ~70 GB). A 192 GB
  MI300X is what this was validated on. CPU works but is extremely slow.
- ~80 GB disk for the Qwen weights + ~0.4 GB for DART.
- Docker **only** for Terminal-Bench runs.

Check before installing:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Install

```bash
git clone https://github.com/huyedits/DeepDolphin
cd DeepDolphin
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
```

## 3. Get the models

```bash
deepdolphin download-models      # Qwen (~70 GB) + DART v1.0.0 (~0.4 GB)
```

Or set local paths in a config file (see `config.example.json`):

```bash
export DEEPDOLPHIN_QWEN_MODEL=/path/to/Qwen3.6-35B-A3B
export DEEPDOLPHIN_DART_DIR=/path/to/DeepDolphin-DART
```

## 4. Verify

```bash
deepdolphin doctor
```

It prints hardware, whether the Qwen weights are cached, DART readiness, and
whether Docker is available (needed only for Terminal-Bench).

## 5. Launch

```bash
deepdolphin serve --port 7860
```

Open **http://127.0.0.1:7860**. The first message loads Qwen (can take a minute).

### Modes

- **Baseline (Qwen)** — language model only.
- **Augmented (+DART)** — for chain-arithmetic requests inside DART's validated
  envelope, DART computes the result and Qwen explains it. Everything else is
  answered by Qwen alone.

The right-hand panel shows whether DART was actually used and its structured
output. The status bar shows hardware and model readiness.

## 6. Terminal chat

```bash
deepdolphin chat --mode augmented
```