#!/usr/bin/env bash
# Copyright (c) Meta Platforms, Inc. and affiliates.

# One-command check of a Spacetimer install on a GPU machine with internet access (GitHub, PyPI, Hugging Face).
# It installs from scratch, builds synthetic requests (exact depth, no download; one more at 720p for 720p models),
# runs them and compares the videos with the references stored with the weights under verify/: md5, else mean
# per-frame PSNR >= the per-request threshold below.
#
#   ./verify_public_install.sh --repo <spacetimer checkout> [--model nano|super|both] [--cuda cu130|cu128]
#                              [--gpus N] [--weights-nano <dir>] [--weights-super <dir>] [--work <dir>]
#
# GPU needs: README.md#hardware-and-runtime. --weights-*: local copies of the weight repositories (default: download).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# Pass thresholds per model and request (mean per-frame PSNR vs the H100 reference): the lowest score of a correct
# install minus 1 dB, calibrated with the released weights (H100 reruns are md5-identical):
#   run                         bullet_time  orbit
#   Nano  A100 40/80 GB         30.23        30.02
#   Nano  B200                  28.30        29.28
#   Nano  GB200                 29.67        28.56
#   Super A100 40/80 GB x8      24.66        24.68
#   Super B200                  29.03        24.38
#   Super GB200 x2              24.90        22.62
#   wrong weights, Nano         18.00        15.62
#   wrong weights, Super        17.06        14.22
THRESHOLDS_nano=bullet_time=27.3,orbit=27.6
THRESHOLDS_super=bullet_time=23.7,orbit=21.6
REPO="" MODEL=nano CUDA=cu130 GPUS="" NANO="" SUPER="" WORK=$PWD/spacetimer_verify_$(date +%Y%m%d_%H%M%S)
usage() {
  cat <<'EOF'
Usage: ./verify_public_install.sh --repo DIR [options]

Options:
  --repo DIR             Path to the spacetimer checkout (required)
  --model nano|super|both  Model(s) to verify (default: nano)
  --cuda cu130|cu128     CUDA wheel group passed to install.sh (default: cu130)
  --gpus N               GPU count passed to spacetimer-infer (default: model preset)
  --weights-nano DIR     Local copy of Spacetimer-Nano weights
  --weights-super DIR    Local copy of Spacetimer weights
  --work DIR             Working directory for the scratch install and outputs
  -h, --help             Show this help message and exit
EOF
}
while [[ $# -gt 0 ]]; do
  case $1 in
    --repo)
      [[ $# -ge 2 ]] || { echo "--repo requires a directory" >&2; exit 2; }
      REPO=$(cd "$2" && pwd); shift 2 ;;
    --model)
      [[ $# -ge 2 ]] || { echo "--model requires nano, super, or both" >&2; exit 2; }
      MODEL=$2; shift 2 ;;
    --cuda)
      [[ $# -ge 2 ]] || { echo "--cuda requires cu130 or cu128" >&2; exit 2; }
      CUDA=$2; shift 2 ;;
    --gpus)
      [[ $# -ge 2 ]] || { echo "--gpus requires a positive integer" >&2; exit 2; }
      GPUS=$2; shift 2 ;;
    --weights-nano)
      [[ $# -ge 2 ]] || { echo "--weights-nano requires a directory" >&2; exit 2; }
      NANO=$(cd "$2" && pwd); shift 2 ;;
    --weights-super)
      [[ $# -ge 2 ]] || { echo "--weights-super requires a directory" >&2; exit 2; }
      SUPER=$(cd "$2" && pwd); shift 2 ;;
    --work)
      [[ $# -ge 2 ]] || { echo "--work requires a directory" >&2; exit 2; }
      WORK=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option $1 (try --help)" >&2; exit 2 ;;
  esac
done
[[ -n $REPO ]] || { echo "need --repo" >&2; exit 2; }
case $MODEL in
  nano|super|both) ;;
  *) echo "unknown --model '$MODEL' (expected nano, super, or both)" >&2; exit 2 ;;
esac
case $CUDA in
  cu130|cu128) ;;
  *) echo "unsupported --cuda '$CUDA' (expected cu130 or cu128)" >&2; exit 2 ;;
esac
if [[ -n $GPUS && ! $GPUS =~ ^[1-9][0-9]*$ ]]; then
  echo "invalid --gpus '$GPUS' (expected a positive integer)" >&2; exit 2
fi
WORK=$(mkdir -p "$WORK" && cd "$WORK" && pwd)
cd "$WORK"
exec > >(tee "$WORK/verify.log") 2>&1
echo "== $(date -u +%FT%TZ) host $(hostname) GPUs: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"

t0=$(date +%s)
"$REPO/install.sh" --cuda "$CUDA" --dir "$WORK/cosmos-framework"
source "$WORK/cosmos-framework/.venv/bin/activate"
echo "== install took $(( $(date +%s) - t0 )) s"
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__)"
python - "$MODEL" "$GPUS" <<'PY'  # before any weights are downloaded
import sys

import torch
from spacetimer.weights import PRESETS

model, gpus = sys.argv[1:]
need = int(gpus) if gpus else max(p.gpus for name, p in PRESETS.items() if model in (name, "both"))
if not torch.cuda.is_available():
    sys.exit("PyTorch sees no CUDA GPU: check the NVIDIA driver, or --cuda cu128 for a CUDA 12.8 driver")
found = torch.cuda.device_count()
if found < need:
    sys.exit(f"--model {model} needs {need} GPU(s), PyTorch sees {found}: pass --gpus N (README.md#hardware-and-runtime)")
PY

# The inputs are encoded with the ffmpeg binary pinned by Cosmos's lock file (imageio-ffmpeg), so they are identical
# on every machine.
mkdir -p "$WORK/bin" && ln -sf "$(python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" "$WORK/bin/ffmpeg"
PATH=$WORK/bin:$PATH python "$HERE/make_inputs.py" "$WORK/inputs"

run() {  # model, local weights dir (or empty)
  local model=$1 weights=$2 out=$WORK/out_$1
  if [[ -z $weights ]]; then
    weights=$(python -c "from huggingface_hub import snapshot_download; from spacetimer.weights import PRESETS; \
repo, rev = PRESETS['$model'].weights; print(snapshot_download(repo, revision=rev))")
  fi
  t0=$(date +%s)
  local gpu_args=()
  [[ -n $GPUS ]] && gpu_args=(--gpus "$GPUS")
  spacetimer-infer --model "$model" -i "$WORK/inputs/requests/requests.jsonl" -o "$out" --seed 0 --weights-dir "$weights" "${gpu_args[@]}"
  local refs=$weights/verify
  local gpus=${GPUS:-$(python -c "from spacetimer.weights import PRESETS; print(PRESETS['$model'].gpus)")}
  if [[ -d $refs/orbit720 ]]; then  # 720p models also check one 720p request
    if (( gpus == 1 && $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0) < 46080 )); then
      echo "== 720p check skipped: needs ≥ 45 GiB per GPU or --gpus 2"
      refs=$WORK/refs_$model && mkdir -p "$refs" && ln -sfn "$weights"/verify/{bullet_time,orbit} "$refs"/
    else
      spacetimer-infer --model "$model" -i "$WORK/inputs/720/requests/requests.jsonl" -o "$out" --seed 0 \
        --weights-dir "$weights" "${gpu_args[@]}"
    fi
  fi
  echo "== $model: $(( $(date +%s) - t0 )) s (incl. load)"
  local thresholds=THRESHOLDS_$model
  python "$HERE/compare.py" "$out" "$refs" "${!thresholds}"
}
[[ $MODEL == super ]] || run nano "$NANO"
[[ $MODEL == nano ]] || run super "$SUPER"
echo "== done; log: $WORK/verify.log"
