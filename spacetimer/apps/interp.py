# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Optional 4x frame-rate source for slow motion (fractional time maps). Off by default.

Spacetimer never creates frames between source frames itself: the anchor of a fractional source time ``tau`` is frame
``round(4 tau)`` of a 4x-frame-rate copy of the source. Supply that copy with ``--x4 FILE`` (from any interpolator), or let
the demo build it:

* ``--interpolate rife --rife-dir DIR``: Practical-RIFE (MIT license), installed by you: DIR holds its ``train_log/``
  (model code ``RIFE_HDv3.py`` and weights ``flownet.pkl``). Frames at 1/4, 1/2 and 3/4 between each source pair.
* ``--interpolate ffmpeg``: ffmpeg's ``minterpolate`` motion-compensated filter; no extra install, lower quality.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from spacetimer.builder.video import decode_video, encode_video, ffmpeg_exe, replacing, X264_SLOW


def ffmpeg_x4(source: Path, out: Path, fps: float) -> None:
    # minterpolate drops the last source frame (x4 frame 4k = source frame k): repeat it once.
    subprocess.run(
        [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(source),
         "-vf", f"tpad=stop_mode=clone:stop=1,minterpolate=fps={4 * fps:g}:mi_mode=mci:mc_mode=aobmc:vsbmc=1", *X264_SLOW, str(out)],
        check=True,
    )  # fmt: skip


def rife_x4(source: Path, out: Path, fps: float, rife_dir: Path) -> None:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, str(rife_dir))
    from train_log.RIFE_HDv3 import Model

    model = Model()
    model.load_model(str(rife_dir / "train_log"), -1)  # as Practical-RIFE's own inference scripts load it
    model.eval()
    model.device()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frames = decode_video(source)
    h, w = frames.shape[1:3]
    ph, pw = (-h) % 128, (-w) % 128

    def tensor(f: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(np.ascontiguousarray(f)).permute(2, 0, 1)[None].float().div(255).to(device)
        return F.pad(x, (0, pw, 0, ph), mode="replicate")

    x4 = []
    with torch.no_grad():
        for a, b in zip(frames[:-1], frames[1:], strict=True):
            x4.append(a)
            ta, tb = tensor(a), tensor(b)
            for step in (0.25, 0.5, 0.75):
                mid = model.inference(ta, tb, timestep=step)[0, :, :h, :w]
                x4.append((mid.clamp(0, 1).permute(1, 2, 0) * 255 + 0.5).byte().cpu().numpy())
    x4.append(frames[-1])
    encode_video(np.stack(x4), out, 4 * fps)


def make_x4(how: str, source: Path, out: Path, fps: float, rife_dir: str | None) -> None:
    if how == "ffmpeg":
        with replacing(out) as partial:
            ffmpeg_x4(source, partial, fps)
    elif how == "rife":
        if not rife_dir:
            raise SystemExit("--interpolate rife needs --rife-dir (a Practical-RIFE checkout with train_log/)")
        with replacing(out) as partial:
            rife_x4(source, partial, fps, Path(rife_dir))
    else:
        raise SystemExit(f"unknown --interpolate {how} (rife, ffmpeg)")
