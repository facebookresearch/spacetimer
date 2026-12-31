# Copyright (c) Meta Platforms, Inc. and affiliates.

"""spacetimer-infer: run Spacetimer requests (JSONL, one request per line) with the Cosmos 3 inference engine."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

import torch
import tyro
from cosmos_framework.inference.common.args import tyro_cli
from cosmos_framework.scripts.inference import inference

from spacetimer import request
from spacetimer.request import InferenceArgs
from spacetimer.weights import prepare, PRESETS


def _env_path(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--model",
        choices=sorted(PRESETS),
        required=True,
        help="nano: Spacetimer-Nano; super: Spacetimer",
    )
    parser.add_argument("-i", "--input", required=True, help="requests JSONL")
    parser.add_argument("-o", "--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0, help="seed for every request (overrides request seeds)")
    parser.add_argument(
        "--gpus", type=int, help="GPUs to use; each request runs on all of them (default: 1 for nano, 8 for super)"
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=_env_path("SPACETIMER_WEIGHTS_DIR"),
        help="local copy of the Spacetimer weights (or SPACETIMER_WEIGHTS_DIR)",
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=_env_path("SPACETIMER_BASE_DIR"),
        help="local copy of the Cosmos 3 repository at the pinned revision (or SPACETIMER_BASE_DIR)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=_env_path("SPACETIMER_CACHE_DIR") or Path("~/.cache/spacetimer").expanduser(),
        help="directory for assembled checkpoints (or SPACETIMER_CACHE_DIR)",
    )
    args, extra = parser.parse_known_args()
    if args.gpus is not None and args.gpus < 1:
        parser.error("--gpus must be >= 1")
    preset = PRESETS[args.model]

    gpus = args.gpus if args.gpus is not None else preset.gpus
    if gpus > 1 and "LOCAL_RANK" not in os.environ:
        sibling = Path(sys.executable).parent / "torchrun"
        torchrun = str(sibling) if sibling.is_file() else shutil.which("torchrun")
        if torchrun is None:
            raise SystemExit("torchrun not found: activate cosmos-framework/.venv before running multi-GPU inference")
        # --standalone picks a free port, so several runs can share a machine.
        launch = [
            torchrun,
            "--standalone",
            "--local-addr=127.0.0.1",
            f"--nproc-per-node={gpus}",
            "-m",
            "spacetimer.cli",
        ]
        os.execv(torchrun, [*launch, *sys.argv[1:]])

    request.SUPPORTED_FRAMES_FPS, request.SUPPORTED_SOURCE_FRAMES_FPS = preset.frames_fps, preset.source_frames_fps
    request.SUPPORTED_RESOLUTIONS, request.ASPECT_CHANGES = preset.resolutions, preset.aspect_changes
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # The sampler solves a small linear system; create the cuSOLVER handle before the model fills GPU memory.
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.linalg.solve(torch.eye(1, device=device), torch.ones(1, 1, device=device))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    checkpoint, config = prepare(args.model, args.cache_dir, args.weights_dir, args.base_dir)
    engine = [
        "-i", args.input,
        "-o", args.output_dir,
        "--checkpoint-path", str(checkpoint),
        "--config-file", str(config),
        "--parallelism-preset", "latency",  # one request at a time across all GPUs
        "--max-num-seqs", "1",
        "--seed", str(args.seed),
        "--no-use-torch-compile",
        "--video-save-quality", "8",
        "--no-guardrails",
        *extra,
    ]  # fmt: skip
    sys.argv = [sys.argv[0], *engine]
    inference(
        tyro_cli(
            InferenceArgs,
            description=__doc__,
            config=(tyro.conf.OmitArgPrefixes, tyro.conf.CascadeSubcommandArgs, tyro.conf.OmitSubcommandPrefixes),
        )
    )


if __name__ == "__main__":
    main()
