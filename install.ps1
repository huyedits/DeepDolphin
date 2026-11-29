# DeepDolphin installer for Windows (PowerShell).
#
#   .\install.ps1              core CLI only (stdlib; certified repair works)
#   .\install.ps1 -Full        PyTorch backend (CUDA wheel if available, else CPU)
#   .\install.ps1 -Cpu         force the CPU-only PyTorch wheel
#   .\install.ps1 -Venv        install into .\.venv-ddp
#   .\install.ps1 -NoInstall   skip pip; fetch weights + smoke test only
#
# MLX is Apple-silicon only. It is not installed, imported, or required here.

param(
    [switch]$Full,
    [switch]$Cpu,
    [switch]$Venv,
    [switch]$NoInstall
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$py = "python"
& $py -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Error "Python >= 3.10 is required. Install it from https://python.org and rerun."
    exit 1
}
Write-Host "python ok"

if ($Venv -and -not $NoInstall) {
    if (-not (Test-Path ".venv-ddp")) {
        & $py -m venv .venv-ddp
    }
    $py = Join-Path $PSScriptRoot ".venv-ddp\Scripts\python.exe"
}

Write-Host "platform: windows/$([System.Runtime.InteropServices.RuntimeInformation]::OSArchitecture) — PyTorch backend only (MLX is macOS-only)"

if (-not $NoInstall) {
    if ($Full) {
        if ($Cpu) {
            Write-Host "installing CPU-only PyTorch"
            & $py -m pip install --index-url https://download.pytorch.org/whl/cpu torch
        }
        Write-Host "installing core + PyTorch backend"
        & $py -m pip install -e ".[ddp]"
    } else {
        Write-Host "installing core CLI (stdlib only; no torch, no MLX)"
        & $py -m pip install -e .
    }
}

Write-Host "fetching DeepDolphin weights (skips existing files)"
& $py -m deepdolphin.cli_ddp fetch
if ($LASTEXITCODE -ne 0) { Write-Host "fetch skipped (install huggingface_hub to download)" }

Write-Host "smoke test: certified repair"
& $py -m deepdolphin.cli_ddp repair --file examples\theory.json

Write-Host @"

Installed on Windows.

  deepdolphin-ddp models
  deepdolphin-ddp repair --file examples\theory.json
  deepdolphin-ddp try --model audit --version v0001 --tasks 4   # needs PyTorch
  deepdolphin-ddp serve --port 8077 --connector mock

Backends:
  certified repair   any OS, stdlib only
  PyTorch inference  Windows (CUDA or CPU)
  MLX inference      macOS arm64 only, not used here

Weights: https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART
"@