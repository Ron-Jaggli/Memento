#!/usr/bin/env bash
# Memento installer for Arch Linux (and derivatives: EndeavourOS, Manjaro, CachyOS…).
#
#   ./install.sh                 # core install + optional Ollama
#   ./install.sh --no-ollama     # skip Ollama
#   ./install.sh --crawl         # also install the headless-browser crawler (crawl4ai + chromium)
#   ./install.sh --memory        # also install torch/transformers for the parametric-memory scripts
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/memento"
WANT_OLLAMA=1
EXTRAS=()

for arg in "$@"; do
  case "$arg" in
    --no-ollama) WANT_OLLAMA=0 ;;
    --crawl) EXTRAS+=(--extra crawl) ;;
    --memory) EXTRAS+=(--extra memory) ;;
    -h|--help) sed -n 2,8p "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

say()  { printf '\033[1;36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m!!\033[0m %s\n' "$*"; }
ask()  { local r; read -r -p "$1 [Y/n] " r; [[ -z "$r" || "$r" =~ ^[Yy] ]]; }

if ! command -v pacman >/dev/null; then
  warn "pacman not found – this script targets Arch. Install uv and ffmpeg yourself, then re-run."
fi

# --- system packages ---------------------------------------------------------
pkgs=()
command -v uv >/dev/null     || pkgs+=(uv)
command -v ffmpeg >/dev/null || pkgs+=(ffmpeg)
command -v unzip >/dev/null  || pkgs+=(unzip)
if ((${#pkgs[@]})) && command -v pacman >/dev/null; then
  say "Installing system packages: ${pkgs[*]}"
  sudo pacman -S --needed --noconfirm "${pkgs[@]}"
fi
command -v uv >/dev/null || { warn "uv is required (sudo pacman -S uv)"; exit 1; }

# --- Ollama (local open-source models) --------------------------------------
if ((WANT_OLLAMA)) && ! command -v ollama >/dev/null && command -v pacman >/dev/null; then
  pkg=ollama
  if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
    pkg=ollama-cuda
  elif lspci 2>/dev/null | grep -Eiq 'vga|3d|display' && lspci 2>/dev/null | grep -Eiq 'amd|ati|radeon'; then
    pkg=ollama-rocm
  fi
  if ask "Install Ollama ($pkg) to run open-source models locally?"; then
    sudo pacman -S --needed --noconfirm "$pkg"
    sudo systemctl enable --now ollama.service
  fi
fi

# --- Python environment (uv downloads its own Python 3.12; Arch's 3.14 is too new for some wheels)
say "Creating virtualenv with uv"
cd "$REPO"
uv sync "${EXTRAS[@]}"

if [[ " ${EXTRAS[*]} " == *" crawl "* ]]; then
  say "Installing headless Chromium for crawl4ai"
  uv run playwright install chromium || warn "playwright install failed; the 'crawl' tool will be unavailable"
fi

# --- command on PATH ----------------------------------------------------------
mkdir -p "$BIN_DIR"
ln -sf "$REPO/.venv/bin/memento" "$BIN_DIR/memento"
say "Linked $BIN_DIR/memento"
case ":$PATH:" in
  *":$BIN_DIR:"*) ;;
  *) warn "$BIN_DIR is not on your PATH. Add this to ~/.bashrc or ~/.zshrc:"
     echo "    export PATH=\"\$HOME/.local/bin:\$PATH\"" ;;
esac

# --- config ------------------------------------------------------------------
mkdir -p "$CONFIG_DIR"
if [[ ! -f "$CONFIG_DIR/.env" ]]; then
  cp "$REPO/.env.example" "$CONFIG_DIR/.env"
  chmod 600 "$CONFIG_DIR/.env"
  say "Wrote $CONFIG_DIR/.env (add API keys there if you use cloud providers)"
fi

# --- default local model -------------------------------------------------------
if command -v ollama >/dev/null && systemctl is-active --quiet ollama 2>/dev/null; then
  if ! ollama list 2>/dev/null | grep -q '^qwen3:8b'; then
    if ask "Pull qwen3:8b (5 GB, good tool-calling model for 8 GB+ GPUs)?"; then
      ollama pull qwen3:8b
    fi
  fi
fi

say "Done. Try:"
echo "    memento --ollama qwen3:8b \"what is the tallest building in Lima?\""
echo "    memento --providers"
