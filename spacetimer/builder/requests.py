# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build Spacetimer inference requests for a new clip.

A shot is ``tau`` (the source time shown at each output frame) and the target camera of each output frame, relative to
the source camera at ``tau(t)``. Each shot writes ``<out>/<name>/``:

* ``conditioning.mp4``: the anchor, the source frame at ``tau(t)``. A fractional ``tau`` takes frame ``round(4 tau)`` of
  ``--source-x4`` (a 4x frame-rate interpolation of the source); the identity time map copies the source.
* ``token_positions.npy`` and ``token_positions_unclipped.npy``: ``[2, T_lat, H, W]`` on the anchor's token grid, the
  target-view token coordinates (:mod:`spacetimer.builder.tokens`). Latent ``l`` projects the
  per-token depth of source frame ``round(tau(f_l))`` (``f_l`` = 0, then ``4l - 2``) into the target camera at the
  latent's center (0, then ``4l - 1.5``), as the training labels.

and one line of ``<out>/requests.jsonl`` (paths relative to it; ``<out>`` also receives ``source.mp4``).

``--geometry`` (npz, OpenCV): ``depth`` ``[T_src, H, W]`` at any resolution (reduced to per-token medians as the training
labels) or already on the tier's token grid, ``K`` (3x3, source pixels) and ``c2w`` ``[T_src, 4, 4]``.

``--shots`` (JSON list) items: ``name``, ``tau`` and one camera, all per output frame:

* ``relative_c2w`` ``[T, 4, 4]``;
* ``orbit``: yaw ``theta`` and elevation ``phi`` (degrees, + = camera up), ``dolly`` (fraction of the pivot distance,
  + = toward it) about ``pivot``, a source-camera point or a depth on the optical axis (default: the median depth of
  the central 20% of the first anchor frame); bullet time is an orbit at constant ``tau``;
* ``locked``: a world camera ``[4, 4]`` (or ``[T, 4, 4]``) in the geometry's frame.

An optional ``focal_scale`` (per output frame) zooms the target camera. ``--target-aspect`` (default: the source's)
sets the output canvas; another aspect shows the largest centered window of the target camera's frame at that aspect.

Usage: spacetimer-build-requests requests --source source.mp4 --geometry geometry.npz --shots shots.json \
  --caption 'A person performs parkour.' --out OUT
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spacetimer.builder.tokens import (
    CANVASES,
    closest_canvas,
    content_hw,
    depth_tokens,
    grid_hw,
    interp_pose,
    latent_frame_groups,
    nearest_wins,
    project_tokens,
    TokenGrid,
    unclipped_labels,
)
from spacetimer.builder.video import decode_video, encode_video, probe

FRAMES, FPS = 81, (24, 15)  # clips the released models take
SHIFT = {480: 5.0, 720: 10.0}
# The aspect ratio of each tier's CANVASES entry.
ASPECTS = ("1,1", "4,3", "3,4", "16,9", "9,16")


@dataclass(frozen=True)
class BuildConfig:
    """Configuration for :func:`build` (programmatic equivalent of the ``requests`` CLI flags)."""

    source: str | Path
    geometry: str | Path
    shots: str | Path
    caption: str
    out: str | Path
    source_x4: str | Path | None = None
    tier: int = 480
    fps: int = 24
    target_aspect: str | None = None
    seed: int = 0


def token_grid(hw: tuple[int, int], tier: int) -> TokenGrid:
    """The tier's token grid of an ``hw`` video (480: 1280x720 -> 15x26 at 0.65; 720: 23x40 at 1.0)."""
    content = content_hw(hw, tier)
    return TokenGrid(hw, content[1] / hw[1], *grid_hw(content))


def target_window(hw: tuple[int, int], aspect: str, tier: int) -> tuple[TokenGrid, float, float]:
    """Token grid and offset ``(x0, y0)`` of the largest centered ``aspect`` window of an ``hw`` frame on that canvas."""
    canvas_w, canvas_h = CANVASES[tier][ASPECTS.index(aspect)]
    w = min(hw[1], hw[0] * canvas_w / canvas_h)
    h = min(hw[0], hw[1] * canvas_h / canvas_w)
    grid = TokenGrid((round(h), round(w)), canvas_w / w, *grid_hw((canvas_h, canvas_w)))
    return grid, (hw[1] - w) / 2, (hw[0] - h) / 2


def orbit(theta: float, phi: float, dolly: float, pivot: np.ndarray) -> np.ndarray:
    """Yaw then elevation about ``pivot`` (which keeps its pixel), then a dolly toward it."""
    th, ph = math.radians(theta), math.radians(phi)
    ry = np.array([[math.cos(th), 0, math.sin(th)], [0, 1, 0], [-math.sin(th), 0, math.cos(th)]])
    rx = np.array([[1, 0, 0], [0, math.cos(ph), math.sin(ph)], [0, -math.sin(ph), math.cos(ph)]])
    r = ry @ rx
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = pivot - r @ pivot + r @ (dolly * pivot)
    return m


def per_frame(value: Any, n: int) -> list[Any]:
    if isinstance(value, list) and len(value) != n:
        raise ValueError(f"{len(value)} values for {n} frames")
    return value if isinstance(value, list) else [value] * n


def relative_cameras(shot: dict[str, Any], depth: np.ndarray, c2w: np.ndarray) -> list[np.ndarray]:
    """Target camera of each output frame relative to the source camera at ``tau(t)``."""
    tau, n = shot["tau"], len(shot["tau"])
    if "relative_c2w" in shot:
        return [np.asarray(m, np.float64) for m in per_frame(shot["relative_c2w"], n)]
    if "locked" in shot:
        world = np.asarray(shot["locked"], np.float64)
        world = world if world.ndim == 3 else np.stack([world] * n)
        return [np.linalg.inv(interp_pose(c2w, t)) @ w for t, w in zip(tau, world, strict=True)]
    o = shot["orbit"]
    pivot = o.get("pivot")
    if pivot is None:
        d = depth[round(tau[0])]
        h, w = d.shape
        pivot = float(np.nanmedian(d[int(0.4 * h) : int(0.6 * h), int(0.4 * w) : int(0.6 * w)]))
        if not 0 < pivot < math.inf:
            raise ValueError(f"central depth {pivot} is no pivot: give orbit.pivot")
    pivot = np.array([0.0, 0.0, pivot]) if np.isscalar(pivot) else np.asarray(pivot, np.float64)
    angles = zip(
        per_frame(o.get("theta", 0.0), n),
        per_frame(o.get("phi", 0.0), n),
        per_frame(o.get("dolly", 0.0), n),
        strict=True,
    )
    return [orbit(th, ph, d, pivot) for th, ph, d in angles]


def token_positions(
    shot: dict[str, Any],
    rel: list[np.ndarray],
    depth: np.ndarray,
    k: np.ndarray,
    grid: TokenGrid,
    target: tuple[TokenGrid, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clipped and unclipped labels ``[2, T_lat, rows, cols]`` of a shot, on the ``target`` window (default ``grid``)."""
    tau, n = shot["tau"], len(shot["tau"])
    zoom = np.asarray(shot.get("focal_scale", [1.0] * n), np.float64)
    fx, fy, cx, cy = float(k[0, 0]), float(k[1, 1]), float(k[0, 2]), float(k[1, 2])
    window, x0, y0 = target or (grid, 0.0, 0.0)
    clipped, unclipped = [], []
    poses = np.stack(rel)
    for group in latent_frame_groups(n):
        centre = sum(group) / len(group)
        frame = depth[round(tau[group[0]])]
        depth_tok = (
            frame if frame.shape == (grid.rows, grid.cols) else depth_tokens(torch.from_numpy(frame).float(), grid)
        )
        s = float(np.interp(centre, np.arange(n), zoom))
        proj = project_tokens(
            depth_tok,
            grid,
            (fx, fy, cx, cy),
            (fx * s, fy * s, cx - x0, cy - y0),
            np.linalg.inv(interp_pose(poses, centre)),
            window,
        )
        labels = nearest_wins(proj.hp, proj.wp, proj.z, proj.ok)
        clipped.append(labels)
        unclipped.append(unclipped_labels(labels, proj))
    return np.stack(clipped, 1), np.stack(unclipped, 1)


def anchor_frames(tau: list[float], source: np.ndarray, x4: np.ndarray | None) -> np.ndarray:
    frames = []
    for t in tau:
        if abs(t - round(t)) < 1e-6:
            frames.append(source[round(t)])
        elif x4 is None:
            raise ValueError(f"fractional tau {t} needs --source-x4")
        elif round(4 * t) >= len(x4):
            raise ValueError(f"tau {t} is past the {len(x4)}-frame --source-x4")
        else:
            frames.append(x4[round(4 * t)])
    return np.stack(frames)


def build(args: BuildConfig | argparse.Namespace) -> list[dict[str, Any]]:
    rate, rotation = probe(args.source)
    source = decode_video(args.source)
    if len(source) != FRAMES or args.fps not in FPS or abs(rate - args.fps) > 1e-6:
        raise ValueError(
            f"{args.source} has {len(source)} frames at {rate:g} fps, given fps {args.fps}: a request needs {FRAMES} frames "
            "at a matching --fps 24 or 15; spacetimer-demo prepares such a clip from any video"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if rotation:
        encode_video(source, out / "source.mp4", args.fps)
    else:
        shutil.copyfile(args.source, out / "source.mp4")
    x4 = decode_video(args.source_x4) if args.source_x4 else None
    geometry = np.load(args.geometry)
    depth, k, c2w = (
        geometry["depth"],
        np.asarray(geometry["K"], np.float64),
        geometry["c2w"],
    )
    hw = (source.shape[1], source.shape[2])
    grid = token_grid(hw, args.tier)
    if len(depth) != len(source) or len(c2w) != len(source):
        raise ValueError(f"geometry of {len(depth)} frames for a {len(source)}-frame source")
    if depth.shape[1:] != (grid.rows, grid.cols) and not math.isclose(
        depth.shape[1] * hw[1], depth.shape[2] * hw[0], rel_tol=0.01
    ):
        raise ValueError(f"depth {depth.shape[1:]} has another aspect than the {hw} source")
    aspect = ASPECTS[CANVASES[args.tier].index(closest_canvas(hw, args.tier))]
    target_aspect = args.target_aspect or aspect
    target = None if target_aspect == aspect else target_window(hw, target_aspect, args.tier)
    default_prompt = json.dumps({"temporal_caption": args.caption, "fps": args.fps}, separators=(",", ":"))
    rows = []
    for shot in json.loads(Path(args.shots).read_text()):
        name, tau = shot["name"], shot["tau"]
        if len(tau) != FRAMES or not 0 <= min(tau) <= max(tau) <= len(source) - 1:
            raise ValueError(f"{name}: tau needs {FRAMES} values within the {len(source)}-frame source")
        rel = relative_cameras(shot, depth, c2w)
        clipped, unclipped = token_positions(shot, rel, depth, k, grid, target)
        item = out / name
        item.mkdir(exist_ok=True)
        np.save(item / "token_positions.npy", clipped)
        np.save(item / "token_positions_unclipped.npy", unclipped)
        if list(tau) == list(range(len(source))):
            shutil.copyfile(out / "source.mp4", item / "conditioning.mp4")
        else:
            encode_video(anchor_frames(tau, source, x4), item / "conditioning.mp4", args.fps)
        shot_caption = shot.get("caption")
        prompt = (
            json.dumps({"temporal_caption": shot_caption, "fps": args.fps}, separators=(",", ":"))
            if shot_caption
            else default_prompt
        )
        row = {
            "name": name,
            "num_frames": len(tau),
            "fps": args.fps,
            "image_size": args.tier,
            "resolution": str(args.tier),
            "aspect_ratio": target_aspect,
            "shift": SHIFT[args.tier],
            "guidance": 6.0,
            "num_steps": 30,
            "condition_frame_indexes_vision": [],
            "num_outputs": 1,
            "seed": args.seed,
            "prompt": prompt,
            "source_vision_path": "source.mp4",
            "anchor_vision_path": f"{name}/conditioning.mp4",
            "token_positions_path": f"{name}/token_positions.npy",
        }
        if len(source) != len(tau):
            row["source_num_frames"] = len(source)
        rows.append(row)
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", required=True, help="source clip: 81 frames at 24 or 15 fps")
    parser.add_argument("--source-x4", help="4x frame-rate copy of the source, for fractional tau")
    parser.add_argument("--geometry", required=True, help="npz with depth [T, H, W], K [3, 3], c2w [T, 4, 4]")
    parser.add_argument("--shots", required=True, help="JSON list of shots")
    parser.add_argument("--caption", required=True, help="one sentence describing the source, no camera words")
    parser.add_argument("--out", required=True)
    parser.add_argument("--tier", type=int, choices=sorted(SHIFT), default=480)
    parser.add_argument("--fps", type=int, default=24, help="frame rate of the source: 24 or 15")
    parser.add_argument("--target-aspect", choices=ASPECTS, help="output canvas (default: the source's)")
    parser.add_argument("--seed", type=int, default=0)
