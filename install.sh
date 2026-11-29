#!/usr/bin/env bash
# DeepDolphin installer.
#
#   ./install.sh            core CLI only (stdlib; certified repair works)
#   ./install.sh --full     PyTorch backend (CUDA where available, CPU otherwise)
#   ./install.sh --cpu      force the CPU-only PyTorch wheel
#   ./install.sh --mlx      macOS arm64 only; adds the optional MLX backend
#   ./install.sh --no-install   skip pip; fetch weights + smoke test only
#   ./install.sh --venv     install into ./.venv-ddp
#
# Windows: use install.ps1 (PowerShell). MLX is Apple-silicon only.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"

PY="${PY:-python3}"
FULL=0
CPU=0
MLX=0
INSTALL=1
VENV=0
for arg in "$@"; do
  case "$arg" in
    --full) FULL=1 ;;
    --cpu) CPU=1; FULL=1 ;;
    --mlx) MLX=1; FULL=1 ;;
    --no-install|--no-model) INSTALL=0 ;;
    --venv) VENV=1 ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

OS="$(uname -s 2>/dev/null || echo unknown)"
ARCH="$(uname -m 2>/dev/null || echo unknown)"

case "$OS" in
  MINGW*|MSYS*|CYGWIN*)
    cat >&2 <<'WIN'
Windows detected. Use the PowerShell installer instead:

  powershell -ExecutionPolicy Bypass -File .\install.ps1
  powershell -ExecutionPolicy Bypass -File .\install.ps1 -Full

MLX is Apple-silicon only; Windows uses the PyTorch backend (CPU or CUDA).
WIN
    exit 2
    ;;
esac

MLX_OK=0
if [ "$OS" = "Darwin" ] && [ "$ARCH" = "arm64" ]; then MLX_OK=1; fi

if [ "$MLX" = "1" ] && [ "$MLX_OK" != "1" ]; then
  cat >&2 <<EOF
--mlx requested, but MLX is Apple-silicon only (this is $OS/$ARCH).
Use the supported backend instead:

  ./install.sh --full          # PyTorch, CUDA if present, otherwise CPU
  ./install.sh --cpu           # force CPU-only wheels

DeepDolphin's runtime itself is unchanged; only the inference backend differs.
EOF
  exit 2
fi

"$PY" - <<'PYEOF'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python >= 3.10 required, found {sys.version.split()[0]}")
print(f"python {sys.version.split()[0]} ok")
PYEOF

if [ "$VENV" = "1" ] && [ "$INSTALL" = "1" ]; then
  "$PY" -m venv .venv-ddp
  # shellcheck disable=SC1091
  source .venv-ddp/bin/activate
  PY=python
fi

if [ "$MLX_OK" = "1" ]; then
  echo "platform: macOS/arm64 — PyTorch backend primary, MLX optional"
else
  echo "platform: $OS/$ARCH — PyTorch backend only (MLX unavailable by design)"
fi

if [ "$INSTALL" = "1" ]; then
  if [ "$FULL" = "1" ]; then
    if [ "$CPU" = "1" ]; then
      echo "installing CPU-only PyTorch"
      "$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
    fi
    echo "installing core + PyTorch backend (numpy, safetensors, huggingface_hub)"
    "$PY" -m pip install -e ".[ddp]"
    if [ "$MLX" = "1" ]; then
      echo "installing optional MLX backend"
      "$PY" -m pip install -e ".[mlx]"
    fi
  else
    echo "installing core CLI (stdlib only; no torch, no MLX)"
    "$PY" -m pip install -e .
  fi
fi

echo "fetching DeepDolphin weights (skips files already present)"
"$PY" -m deepdolphin.cli_ddp fetch || echo "fetch skipped (install the fetch extra for downloads)"

echo "smoke test: certified repair (platform-independent)"
"$PY" -m deepdolphin.cli_ddp repair --file examples/theory.json

cat <<EOF

Installed on $OS/$ARCH.

  deepdolphin-ddp models
  deepdolphin-ddp repair --file examples/theory.json
  deepdolphin-ddp try --model audit --version v0001 --tasks 4   # needs PyTorch
  deepdolphin-ddp serve --port 8077 --connector mock

Backends:
  core / certified repair   any OS, stdlib only
  PyTorch inference         Linux, Windows, macOS (CUDA or CPU)
  MLX inference             macOS arm64 only (optional, not required)

Weights: https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART
EOF