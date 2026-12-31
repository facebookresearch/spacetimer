# Copyright (c) Meta Platforms, Inc. and affiliates.

"""spacetimer-build-requests: geometry of a clip (VGGT-Omega + MapAnything), then Spacetimer requests for its shots."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from spacetimer.builder import requests
from spacetimer.builder.video import decode_video, replacing

# What install.sh --builder installs.
BUILDER_PACKAGES = ("vggt_omega", "mapanything", "uniception", "jaxtyping")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    geo = commands.add_parser("geometry", help="per-frame depth, intrinsics and cameras of a clip")
    geo.add_argument("--source", required=True)
    geo.add_argument("--out", required=True, help="npz")
    geo.add_argument("--metric-frames", type=int, default=9, help="frames MapAnything sees for the scale")
    geo.add_argument("--device", default="cuda")
    geo.add_argument("--vggt-omega-checkpoint", help="local vggt_omega_1b_512.pt (default: download)")
    geo.add_argument("--mapanything-dir", help="local MapAnything model directory (default: download)")
    geo.add_argument("--metric-scale", type=float, help="meters per VGGT-Omega unit (default: from MapAnything)")
    requests.add_arguments(commands.add_parser("requests", help="anchor videos, token positions and requests.jsonl"))
    args = parser.parse_args()
    if args.command == "requests":
        if args.tier != 480:
            parser.error("the released models are 480p models: use --tier 480 (spacetimer-demo resizes any video)")
        for row in requests.build(args):
            print(row["name"])
        return
    from spacetimer.builder.geometry import geometry, load_mapanything, load_vggt_omega

    frames = decode_video(args.source)
    try:
        geo_arrays = geometry(
            frames,
            load_vggt_omega(args.device, args.vggt_omega_checkpoint),
            None if args.metric_scale else load_mapanything(args.device, args.mapanything_dir),
            args.metric_frames,
            args.metric_scale,
        )
    except ModuleNotFoundError as exc:
        if (exc.name or "").split(".")[0] not in BUILDER_PACKAGES:
            raise
        raise SystemExit("the geometry step needs the --builder packages: run ./install.sh --builder") from None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with replacing(out_path) as partial, partial.open("wb") as f:
        np.savez_compressed(
            f,
            depth=geo_arrays["depth"],
            K=geo_arrays["K"],
            c2w=geo_arrays["c2w"],
            scale=geo_arrays["scale"],
        )
    print(f"{out_path}: {len(frames)} frames, scale {float(geo_arrays['scale']):.4f}")


if __name__ == "__main__":
    main()
