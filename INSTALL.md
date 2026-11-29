# Install DeepDolphin

DeepDolphin has two install sizes. **The core is dependency-free** — certified
repair, the CLI, the version store and the HTTP API run on plain Python. The
model stack adds PyTorch for the learned proposal path. MLX is optional and
Apple-silicon only.

## Quick start

**Linux / macOS**

```bash
curl -fsSL https://raw.githubusercontent.com/huyedits/DeepDolphin/main/setup.sh | bash
```

**Windows (PowerShell)**

```powershell
iwr -UseB https://raw.githubusercontent.com/huyedits/DeepDolphin/main/install.ps1 -OutFile install.ps1
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Either command installs the core, fetches the weights, and finishes with a real
repair:

```
status: solved
consistent: true
certified_minimal: true
```

## Options

| command | installs | needs |
|---|---|---|
| `./install.sh` | core CLI, certificates, HTTP API | Python 3.10+ only |
| `./install.sh --full` | + PyTorch (CUDA if available, else CPU) | ~2.5 GB disk |
| `./install.sh --cpu` | + CPU-only PyTorch wheels | ~1 GB disk |
| `./install.sh --mlx` | + optional MLX backend | **macOS arm64 only** |
| `./install.sh --venv` | same, into `./.venv-ddp` | — |
| `./install.sh --no-install` | skip pip; fetch + smoke test | — |

Windows equivalents: `install.ps1`, `-Full`, `-Cpu`, `-Venv`, `-NoInstall`.
There is no `-Mlx` on Windows: MLX does not exist there, and nothing else needs it.

## Manual install

```bash
git clone https://github.com/huyedits/DeepDolphin.git
cd DeepDolphin

python3 -m venv .venv && source .venv/bin/activate   # optional
pip install -e .                 # core, no dependencies
pip install -e ".[ddp]"          # model stack: torch, numpy, safetensors, hf
python -m deepdolphin.cli_ddp fetch   # weights (~250 MB, skips existing)
```

Weights are also downloadable directly:
**https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART**

## Verify

```bash
deepdolphin-ddp models                          # checkpoints available
deepdolphin-ddp repair --file examples/theory.json
deepdolphin-ddp versions list                   # current weights + history
deepdolphin-ddp try --model audit --version v0001 --tasks 4   # needs PyTorch
deepdolphin-ddp serve --port 8077 --connector mock &          # HTTP API
curl -s localhost:8077/version
```

Expected repair output: `status: solved`, `consistent: true`,
`certified_minimal: true`.

## Platform support

| capability | Linux | Windows | macOS Intel | macOS arm64 |
|---|---|---|---|---|
| repair, certificates, CLI, HTTP | ✅ | ✅ | ✅ | ✅ |
| PyTorch inference | ✅ CUDA/ROCm/CPU | ✅ CUDA/CPU | ✅ CPU/MPS | ✅ CPU/MPS |
| MLX inference | ❌ | ❌ | ❌ | optional |

Full matrix and test evidence: `docs/PLATFORMS.md`.

## Backends, plainly

- **Core / certified repair**: pure Python, no torch, no MLX. Works anywhere.
- **PyTorch**: the default learned backend on Linux, Windows and macOS. Uses
  CUDA if the wheel supports it, otherwise CPU.
- **MLX**: optional accelerator for macOS arm64 only. DeepDolphin never imports
  it elsewhere. Asking for `--mlx` on another platform exits with an explanation,
  it does not silently fall back.

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `deepdolphin-ddp: command not found` | venv not active, or `~/.local/bin` not on `PATH` | `python -m deepdolphin.cli_ddp …` |
| `ModuleNotFoundError: numpy` on `try` | model stack not installed | `pip install -e ".[ddp]"` |
| `ModuleNotFoundError: torch` on `try` | same | same |
| `--mlx requested, but MLX is Apple-silicon only` | wrong backend for the platform | `./install.sh --full` or `--cpu` |
| `404` from the raw GitHub URL | repo private or branch renamed | use the Hugging Face URL below |
| Hugging Face `429` during fetch | rate limit | rerun; `fetch` skips files already present |
| `setup.sh` prints "This machine is Windows" | running under Git Bash | use `install.ps1`; `DD_ALLOW_WINDOWS=1` to force |
| slow first `try` | 35B-class connector loaded | use `--connector mock` or a smaller endpoint |

## Fallback URLs (no GitHub required)

```bash
curl -fsSL https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART/resolve/main/setup.sh | bash
```

```powershell
iwr -UseB https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART/resolve/main/install.ps1 -OutFile install.ps1; .\install.ps1
```

## Uninstall

```bash
rm -rf ~/DeepDolphin .venv-ddp            # clone and venv
rm -rf ~/.cache/huggingface/hub/models--* # optional: cached weights
```

Nothing is installed system-wide when `--venv` is used; without it, only the
`deepdolphin` and `deepdolphin-ddp` console scripts are added to the active
environment.

## Next

- `docs/DDP.md` — protocol, connectors, runtime cycle.
- `docs/PLATFORMS.md` — what is genuinely supported.
- `docs/STATUS.md` — what works, what measurably does not.
- `BENCHMARK.md` — score yourself in one command.