#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# Install Spacetimer inference: public Cosmos 3 (cosmos-framework) at a pinned commit, our patch, our package.
#   ./install.sh [--cuda cu130|cu128] [--builder] [--dir DIR]
set -euo pipefail
COSMOS_COMMIT=692c410583a2e1271cdc355ffe2ffe574c2ae625  # "Release 2026-07-14"
VGGT_OMEGA_COMMIT=48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6
MAPANYTHING_COMMIT=3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9
CUDA=cu130 BUILDER=0 DIR=cosmos-framework
usage() {
  cat <<'EOF'
Usage: ./install.sh [--cuda cu130|cu128] [--builder] [--dir DIR]

Options:
  --cuda cu130|cu128  CUDA wheel group to install (default: cu130)
  --builder           Also install request-builder dependencies (VGGT-Omega, MapAnything, UniCeption)
  --dir DIR           Directory to clone NVIDIA/cosmos-framework into (default: cosmos-framework)
  -h, --help          Show this help message and exit
EOF
}
while [[ $# -gt 0 ]]; do
  case $1 in
    --cuda)
      [[ $# -ge 2 ]] || { echo "--cuda requires a value (cu130 or cu128)" >&2; exit 2; }
      CUDA=$2; shift 2 ;;
    --builder) BUILDER=1; shift ;;
    --dir)
      [[ $# -ge 2 ]] || { echo "--dir requires a path" >&2; exit 2; }
      DIR=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1 (try --help)" >&2; exit 2 ;;
  esac
done
case $CUDA in
  cu130|cu128) ;;
  *) echo "unsupported --cuda '$CUDA' (expected cu130 or cu128)" >&2; exit 2 ;;
esac
export PATH="$HOME/.local/bin:$PATH"  # where uv's installer puts it
command -v uv >/dev/null || {
  echo "Install uv >= 0.11.3 first: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
}
command -v ffmpeg >/dev/null || echo "note: system ffmpeg not found on PATH; Spacetimer will fall back to imageio-ffmpeg from .venv" >&2
HERE=$(cd "$(dirname "$0")" && pwd)
PATCH=$HERE/patches/cosmos-framework.patch

export GIT_LFS_SKIP_SMUDGE=1  # the LFS files are media that inference does not need
if [[ ! -e $DIR ]]; then
  git clone https://github.com/NVIDIA/cosmos-framework.git "$DIR"
elif [[ ! -e $DIR/.git ]]; then
  echo "$DIR exists and is not a git checkout; remove it or pass another --dir" >&2
  exit 1
fi
cd "$DIR"
git checkout --quiet "$COSMOS_COMMIT"
if git apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "patch already applied"
else
  git apply "$PATCH"
fi

# Cosmos's own setup (docs/setup.md) from its lock file. Extra "train" only: Cosmos imports multi-storage-client from it
# at inference; the other extras are not needed.
# Skip train-only packages that inference never imports (source builds or extra git repos).
uv sync --extra train --group="$CUDA" \
  --no-install-package xatlas --no-install-package evdev \
  --no-install-package lerobot --no-install-package megatron-core
source .venv/bin/activate
uv pip install -e "$HERE"
# uv sync removed the request-builder packages of an earlier --builder install: put them back.
if [[ $BUILDER == 1 || -e .spacetimer_builder ]]; then
  # --no-deps: their declared pins conflict (numpy<2 vs numpy>=2) and would replace Cosmos's locked packages.
  uv pip install --no-deps "uniception==0.1.7" \
    "vggt-omega @ git+https://github.com/facebookresearch/vggt-omega.git@$VGGT_OMEGA_COMMIT" \
    "mapanything @ git+https://github.com/facebookresearch/map-anything.git@$MAPANYTHING_COMMIT"
  uv pip install -e "$HERE[builder]"
  touch .spacetimer_builder
fi
echo "Installed. Activate with: source $PWD/.venv/bin/activate"
