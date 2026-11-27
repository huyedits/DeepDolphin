# Troubleshooting

## "not enough free VRAM" at startup

Qwen3.6-35B-A3B in bf16 needs ~70 GB. Free GPU memory, use a bigger GPU, or set
`DEEPDOLPHIN_DEVICE=cpu` (very slow). `deepdolphin doctor` shows free VRAM.

## Model download fails / offline

Set a local path and run offline:

```bash
export DEEPDOLPHIN_QWEN_MODEL=/path/to/model
export HF_HUB_OFFLINE=1
```

## "DART unavailable"

- Run `deepdolphin doctor`; it prints the resolved DART directory.
- Set `DEEPDOLPHIN_DART_DIR=/path/to/DeepDolphin-DART` (contains `code/` and
  `checkpoints/*.safetensors`).
- Or pre-download: `deepdolphin download-models`.
- DART is optional: baseline mode works without it.

## Chat returns "TemplateError: System message must be at the beginning"

This was a bug in early builds; the current code folds DART context into the
single leading system message. Upgrade if you see it.

## DART answers a different number than Qwen

DART evaluates a **left-to-right chain** (`start 7, then +3, then *2` → 20).
Standard arithmetic precedence would give 13. This is intentional: DART's task
contract is sequential. Phrase chain questions explicitly ("left to right").

## Terminal-Bench

`deepdolphin tbench validate --tasks <dir>` checks task definitions and the
environment. Full runs require **Docker** (`docker info` must succeed) and the
official `tb` CLI. Without Docker the adapter refuses rather than faking results.
Also note: DART handles chain arithmetic only and is not expected to help
shell-task benchmarks.

## Port already in use

```bash
deepdolphin serve --port 7861
```