# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Target-view token positions: for every anchor token, the (row, col) token coordinate of the same scene point in
the target view, ``-1000`` when it falls outside the target view or is occluded.

Latent ``l`` of a ``T``-frame clip is frame 0 for ``l = 0``, else the center of frames ``4l - 2`` and ``4l - 1``.
Tokens are 32 x 32 pixels of the tier canvas the clip is resized into (16x latents, patchified 2x2).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

NO_CORRESPONDENCE = -1000.0
LATENT_PIXELS = 16
TOKEN_PIXELS = 32
CENTRE = (TOKEN_PIXELS - 1) / 2

# Canvases (W, H) per tier: the 480 / 720 rows of Cosmos ``VIDEO_RES_SIZE_INFO``.
CANVASES: dict[int, tuple[tuple[int, int], ...]] = {
    480: ((640, 640), (736, 544), (544, 736), (832, 480), (480, 832)),
    720: ((960, 960), (1104, 832), (832, 1104), (1280, 720), (720, 1280)),
}


def closest_canvas(hw: tuple[int, int], tier: int) -> tuple[int, int]:
    """``(W, H)`` of the tier canvas whose aspect is closest to ``hw`` (Cosmos ``find_closest_target_size``)."""
    return min(CANVASES[tier], key=lambda wh: abs(hw[0] / hw[1] - wh[1] / wh[0]))


def content_hw(hw: tuple[int, int], tier: int) -> tuple[int, int]:
    """Loader content size of an ``hw`` video at ``tier``: closest canvas, no upscaling, ``int(r * x + 0.5)``."""
    canvas_w, canvas_h = closest_canvas(hw, tier)
    r = min(canvas_w / hw[1], canvas_h / hw[0], 1.0)
    return int(r * hw[0] + 0.5), int(r * hw[1] + 0.5)


def grid_hw(content: tuple[int, int]) -> tuple[int, int]:
    """Token grid of a content size: 16x latents patchified 2x2."""
    return -(-(content[0] // LATENT_PIXELS) // 2), -(-(content[1] // LATENT_PIXELS) // 2)


def latent_count(num_frames: int) -> int:
    return (num_frames - 1) // 4 + 1


def latent_frame_groups(num_frames: int) -> list[list[int]]:
    """Clip frames of each latent: ``[0]``, then ``[4l - 2, 4l - 1]``."""
    return [[0]] + [[4 * k - 2, 4 * k - 1] for k in range(1, latent_count(num_frames))]


@dataclass(frozen=True)
class TokenGrid:
    """A fixed token grid over an original ``hw`` frame: resized by ``scale``, top ``rows`` x ``cols`` tokens.

    The 480p canvas of a 1280x720 video is ``TokenGrid((720, 1280), 0.65, 15, 26)`` (832x468, top 464 rows).
    ``x0`` places the grid's window at that column of a wider original frame (centers and ``to_token`` of columns).
    """

    hw: tuple[int, int]
    scale: float
    rows: int
    cols: int
    x0: float = 0.0

    def centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Original-pixel ``(u, v)`` (column, row) of every token center, ``[rows, cols]`` each."""
        jj, ii = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        return self.to_original(TOKEN_PIXELS * jj + CENTRE) + self.x0, self.to_original(TOKEN_PIXELS * ii + CENTRE)

    def to_original(self, pixel: np.ndarray) -> np.ndarray:
        """Resized pixel -> original pixel."""
        return (pixel + 0.5) / self.scale - 0.5

    def to_token(self, pixel: np.ndarray, offset: float = 0.0) -> np.ndarray:
        return ((pixel - offset + 0.5) * self.scale - 0.5 - CENTRE) / TOKEN_PIXELS

    def reduce(self, x: torch.Tensor, reduce: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """``[N, C, H, W]`` original-resolution maps -> per-token reduction ``[N, C, rows, cols]`` (NaN-padded)."""
        resized_h = round(self.hw[0] * self.scale)
        resized_w = round(self.hw[1] * self.scale)
        full_h, full_w = self.rows * TOKEN_PIXELS, self.cols * TOKEN_PIXELS
        content_rows = min(resized_h // LATENT_PIXELS * LATENT_PIXELS, full_h)
        content_cols = min(resized_w // LATENT_PIXELS * LATENT_PIXELS, full_w)
        x = F.interpolate(x, size=(resized_h, resized_w), mode="bilinear", align_corners=False)[
            :, :, :content_rows, :content_cols
        ]
        x = F.pad(x, (0, full_w - content_cols, 0, full_h - content_rows), value=float("nan"))
        n, c = x.shape[:2]
        x = (
            x.reshape(n, c, self.rows, TOKEN_PIXELS, self.cols, TOKEN_PIXELS)
            .permute(0, 1, 2, 4, 3, 5)
            .reshape(n, c, self.rows, self.cols, TOKEN_PIXELS * TOKEN_PIXELS)
        )
        return reduce(x)


def interp_pose(poses: np.ndarray, t: float) -> np.ndarray:
    """c2w at fractional frame ``t``: rotations blended then orthonormalized (SVD, det +1), translations linear."""
    lo = int(math.floor(t))
    hi = min(len(poses) - 1, lo + 1)
    f = t - lo
    a, b = np.asarray(poses[lo]), np.asarray(poses[hi])
    if f == 0 or lo == hi:
        return a
    u, _, vt = np.linalg.svd((1 - f) * a[:3, :3] + f * b[:3, :3])
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    out = np.eye(4)
    out[:3, :3] = u @ vt
    out[:3, 3] = (1 - f) * a[:3, 3] + f * b[:3, 3]
    return out


@dataclass(frozen=True)
class Projection:
    """Token centers projected into the target view (float64 ``[rows, cols]``)."""

    hp: np.ndarray
    wp: np.ndarray
    z: np.ndarray
    front: np.ndarray
    ok: np.ndarray


def project_points(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    k_src: tuple[float, float, float, float] | np.ndarray,
    k_tgt: tuple[float, float, float, float] | np.ndarray,
    src_to_tgt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Source pixels ``(x, y)`` at depth ``z`` -> target pixels ``(u, v)`` and depth; ``k`` = ``(fx, fy, cx, cy)``."""
    fx, fy, cx, cy = k_src
    points = np.stack([(x - cx) / fx * z, (y - cy) / fy * z, z, np.ones_like(z)], -1)
    cam = points @ src_to_tgt.T
    zc = cam[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = k_tgt[0] * cam[..., 0] / zc + k_tgt[2]
        v = k_tgt[1] * cam[..., 1] / zc + k_tgt[3]
    return u, v, zc


def project_tokens(
    depth_tok: np.ndarray,
    grid: TokenGrid,
    k_src: tuple[float, float, float, float] | np.ndarray,
    k_tgt: tuple[float, float, float, float] | np.ndarray,
    src_to_tgt: np.ndarray,
    target: TokenGrid | None = None,
) -> Projection:
    """Project every token center at its depth into the target camera.

    ``k`` = ``(fx, fy, cx, cy)``; ``src_to_tgt`` = ``inv(target_c2w) @ source_c2w``; ``target`` = the target grid
    (default ``grid``). ``front``: valid depth in front of the target camera; ``ok``: ``front`` and inside the target
    grid.
    """
    target = target or grid
    u, v = grid.centres()
    valid = np.isfinite(depth_tok) & (depth_tok > 1e-3)
    z = np.where(valid, depth_tok, 1.0)
    pu, pv, zc = project_points(u, v, z, k_src, k_tgt, src_to_tgt)
    hp, wp = target.to_token(pv), target.to_token(pu, target.x0)
    front = valid & (zc > 1e-3)
    ok = front & (wp >= -0.5) & (wp < target.cols - 0.5) & (hp >= -0.5) & (hp < target.rows - 0.5)
    return Projection(hp, wp, zc, front, ok)


def nearest_wins(
    hp: np.ndarray,
    wp: np.ndarray,
    z: np.ndarray,
    ok: np.ndarray,
    decimals: int | None = None,
) -> np.ndarray:
    """``[2, rows, cols]`` labels: each target cell keeps its nearest token (ties: first in row-major order).

    ``decimals`` rounds the kept coordinates (Python ``round``), as the training labels are stored.
    """
    labels = np.full((2, *hp.shape), NO_CORRESPONDENCE, np.float32)
    ii, jj = np.nonzero(ok)
    seen = set()
    for k in np.argsort(z[ii, jj], kind="stable"):
        i, j = ii[k], jj[k]
        cell = (int(round(hp[i, j])), int(round(wp[i, j])))
        if cell in seen:
            continue
        seen.add(cell)
        if decimals is None:
            labels[:, i, j] = hp[i, j], wp[i, j]
        else:
            labels[:, i, j] = (
                round(float(hp[i, j]), decimals),
                round(float(wp[i, j]), decimals),
            )
    return labels


def unclipped_labels(labels: np.ndarray, proj: Projection, limit: float | None = None) -> np.ndarray:
    """``labels`` plus the off-grid coordinates of tokens in front of the target camera (optionally within ``limit``)."""
    out = labels.copy()
    outside = proj.front & ~proj.ok
    if limit is not None:
        outside &= (np.abs(proj.hp) <= limit) & (np.abs(proj.wp) <= limit)
    out[0][outside], out[1][outside] = proj.hp[outside], proj.wp[outside]
    return out


def depth_tokens(depth: torch.Tensor, grid: TokenGrid) -> np.ndarray:
    """Per-token median ``[rows, cols]`` of a depth map resized bilinearly to the grid's frame size."""
    d = F.interpolate(depth[None, None], size=grid.hw, mode="bilinear", align_corners=False)[0, 0]
    d = torch.where(d > 1e-3, d, torch.full_like(d, math.nan)).cpu()
    return grid.reduce(d[None, None].float(), lambda x: torch.nanmedian(x, dim=-1).values)[0, 0].numpy()
