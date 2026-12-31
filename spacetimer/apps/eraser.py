# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Video eraser: the object in a mask is blacked out of the input, its tokens get no correspondence and the
camera arcs away from the input view, so Spacetimer fills the hole. Works on some clips; often leaves artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from spacetimer.apps import opt, shot
from spacetimer.apps.scene import ramp, smooth
from spacetimer.builder import requests
from spacetimer.builder.tokens import TOKEN_PIXELS
from spacetimer.builder.video import decode_video, encode_video


def eraser(s, o):
    tau = s.normal()
    return [shot("eraser", tau, s.orbit(tau, ramp(0.0, opt(o, "angle", 20.0), smooth), elev=ramp(0.0, 3.0, smooth)))]


def erase(out: Path, mask: np.ndarray, dilate: int) -> np.ndarray:
    """Blacks the masked region out of the prepared source; returns the dilated mask at source size."""
    import torch
    import torch.nn.functional as F

    m = torch.from_numpy(mask).float()[:, None]
    m = F.max_pool2d(m, 2 * dilate + 1, 1, dilate)[:, 0].numpy() > 0
    src = decode_video(out / "source.mp4")
    src[m[: len(src)]] = 0
    encode_video(src, out / "source_erased.mp4", float(json.loads((out / "clip.json").read_text())["fps"]))
    return m


def drop_tokens(item: Path, mask: np.ndarray, tau: list[float], hw: tuple[int, int], tier: int) -> None:
    """Sets the token positions of anchor tokens that touch the mask to -1000 (no correspondence)."""
    from PIL import Image

    grid = requests.token_grid(hw, tier)
    rh, rw = round(hw[0] * grid.scale), round(hw[1] * grid.scale)
    for name in ("token_positions.npy", "token_positions_unclipped.npy"):
        tp = np.load(item / name)
        for lat in range(tp.shape[1]):
            frames = [0] if lat == 0 else [4 * lat - 2, 4 * lat - 1]
            m = np.zeros((grid.rows * TOKEN_PIXELS, grid.cols * TOKEN_PIXELS), bool)
            for f in frames:
                small = np.asarray(Image.fromarray(mask[round(tau[f])]).resize((rw, rh), Image.Resampling.NEAREST))
                m[: min(rh, m.shape[0]), : min(rw, m.shape[1])] |= small[: m.shape[0], : m.shape[1]]
            hit = m.reshape(grid.rows, TOKEN_PIXELS, grid.cols, TOKEN_PIXELS).any((1, 3))
            tp[:, lat][:, hit] = -1000.0
        np.save(item / name, tp)
