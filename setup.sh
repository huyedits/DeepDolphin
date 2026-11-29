#!/usr/bin/env bash
# DeepDolphin one-line installer.
#
#   curl -fsSL https://raw.githubusercontent.com/huyedits/Symbio/main/setup.sh | bash
#   curl -fsSL .../setup.sh | bash -s -- --full
#
# Environment overrides:
#   DD_REPO   git URL           (default https://github.com/huyedits/Symbio.git)
#   DD_BRANCH branch            (default main)
#   DD_DEST   clone directory   (default ~/DeepDolphin)
#   DD_DIR    existing checkout (skips cloning)
set -euo pipefail

REPO="${DD_REPO:-}"
BRANCH="${DD_BRANCH:-main}"
DEST="${DD_DEST:-$HOME/DeepDolphin}"
TARBALL="${DD_TARBALL:-https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART/resolve/main/deepdolphin-src.tar.gz}"

say() { printf '\n== %s\n' "$*"; }

case "$(uname -s 2>/dev/null || echo unknown)" in
  MINGW*|MSYS*|CYGWIN*)
    cat >&2 <<'WIN'
This machine is Windows. setup.sh needs a POSIX shell and is not the right
entry point here, because DeepDolphin's MLX backend is macOS-only and its
Windows backend is PyTorch.

Run this in PowerShell instead:

  git clone <repo-url> DeepDolphin; cd DeepDolphin
  powershell -ExecutionPolicy Bypass -File .\install.ps1

or install without git:

  powershell -ExecutionPolicy Bypass -c "iwr -UseB https://huggingface.co/datasets/HuyEdits/DeepDolphin-DART/resolve/main/install.ps1 -OutFile install.ps1; .\install.ps1"

Set DD_ALLOW_WINDOWS=1 to force the POSIX path under Git Bash/WSL.
WIN
    if [ "${DD_ALLOW_WINDOWS:-0}" != "1" ]; then exit 2; fi
    ;;
esac

if [ -n "${DD_DIR:-}" ]; then
  DIR="$DD_DIR"
  say "using existing checkout: $DIR"
else
  fetch_tarball() {
    say "downloading source archive"
    mkdir -p "$DEST"
    curl -fsSL "$TARBALL" -o /tmp/dd-src.tar.gz
    tar -xzf /tmp/dd-src.tar.gz -C "$DEST" --strip-components=1
    rm -f /tmp/dd-src.tar.gz
  }

  if [ -z "$REPO" ]; then
    fetch_tarball
  elif [ -d "$DEST/.git" ]; then
    say "updating $DEST"
    git -C "$DEST" fetch --depth 1 origin "$BRANCH" || true
    git -C "$DEST" checkout "$BRANCH" || true
    git -C "$DEST" pull --ff-only || true
  elif command -v git >/dev/null 2>&1; then
    say "cloning $REPO ($BRANCH) into $DEST"
    git clone --depth 1 --branch "$BRANCH" "$REPO" "$DEST" || fetch_tarball
  else
    fetch_tarball
  fi
  DIR="$DEST"
fi

INSTALL="$(find "$DIR" -maxdepth 4 -name install.sh -type f | head -1 || true)"
if [ -z "$INSTALL" ]; then
  echo "could not find install.sh inside $DIR" >&2
  echo "If the code lives in a subdirectory, set DD_DIR=$(pwd) and run again." >&2
  exit 1
fi

say "running $(dirname "$INSTALL")/install.sh $*"
cd "$(dirname "$INSTALL")"
exec ./install.sh "$@"