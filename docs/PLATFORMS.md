# Platform support

DeepDolphin's runtime is platform-independent. Only the *optional* MLX inference
path is Apple-silicon specific, and it is never required.

| capability | Linux | Windows | macOS (Intel) | macOS (arm64) |
|---|---|---|---|---|
| certified repair, certificate, version store, HTTP API | **yes** | **yes** | **yes** | **yes** |
| `deepdolphin-ddp` CLI (core, stdlib only) | **yes** | **yes** | **yes** | **yes** |
| PyTorch inference (`try`, `--use-model`) | yes (CUDA/ROCm/CPU) | yes (CUDA/CPU) | yes (CPU/MPS) | yes (CPU/MPS) |
| MLX inference | **no** | **no** | **no** | optional |

## Tested here

| check | result |
|---|---|
| Linux/x86_64, clean venv, `pip install -e .` (no numpy/torch) | repair solved, `certified_minimal: true` |
| Linux ROCm, PyTorch backend | used for every experiment in this repo |
| `install.sh --mlx` on Linux | exits 2 with "Apple-silicon only" and the PyTorch command |
| `setup.sh` under a simulated `MINGW64` shell | exits 2 and prints the PowerShell command |
| Windows PowerShell installer | **written, not executed here** (no PowerShell on this box) |
| macOS arm64 / MLX | **not executed here** (no Apple hardware) |

## The error that prompted this

> "Symbio runs on macOS. MLX is Apple-silicon only, and there is no CPU fallback."

That message came from a **different repository** (`huyedits/Symbio`) which the
old `setup.sh` cloned by default. DeepDolphin never depended on MLX, and the
wrong repo is no longer cloned: `setup.sh` now defaults to the DeepDolphin
source archive and only clones a repo if `DD_REPO` is set explicitly.

## Backend selection

```bash
./install.sh            # core: no torch, no MLX, works everywhere
./install.sh --full     # PyTorch: CUDA if present, CPU otherwise
./install.sh --cpu      # force CPU-only wheels
./install.sh --mlx      # macOS arm64 only; refuses elsewhere
```

Windows:

```powershell
.\install.ps1           # core
.\install.ps1 -Full     # PyTorch (CUDA or CPU)
.\install.ps1 -Cpu      # force CPU wheels
```

## What is *not* supported

- MLX on Windows or Linux. There is no CPU fallback inside MLX, and adding one
  would be misrepresenting the backend.
- CUDA on macOS (driver model); use MPS or CPU.
- ROCm on Windows.

If PyTorch is unavailable, the certified-repair path still works: it is pure
Python and does not import torch or MLX.
