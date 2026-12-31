# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Build the verification requests from a synthetic clip with exact depth: no download, no VGGT-Omega or MapAnything.

usage: python make_inputs.py <out dir>

Three textured planes at 3, 5 and 8 m seen by a static camera, with a textured box moving across at 2 m; 81 frames at
832x464. Two shots: a bullet time (freeze at frame 40, 20 degree arc) and an orbit while time runs (20 degrees). The same
scene at 1280x720 gives one 720p orbit request (``720/requests``).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from spacetimer.builder.requests import add_arguments, build
from spacetimer.builder.video import encode_video

T, H, W = 81, 464, 832
CAPTION = "Colourful patterned panels stand at different distances while a striped box slides from left to right."


def texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    low = rng.integers(0, 256, (h // 16 + 1, w // 16 + 1, 3), dtype=np.uint8)
    return np.kron(low, np.ones((16, 16, 1), np.uint8))[:h, :w]


def clip(h: int = H, w: int = W) -> tuple[np.ndarray, np.ndarray]:
    def px(*v: int) -> list[int]:
        return [round(x * w / W) for x in v]

    rng = np.random.default_rng(0)
    rgb = np.empty((T, h, w, 3), np.uint8)
    depth = np.empty((T, h, w), np.float32)
    layers = [(8.0, (0, h, 0, w)), (5.0, px(60, 300, 40, 360)), (3.0, px(200, 440, 520, 800))]
    tex = [texture(rng, h, w) for _ in layers]
    (bh, bw), (by,), (stripe,) = px(120, 160), px(170), px(12)
    box = (np.indices((bh, bw)).sum(0) // stripe % 2)[..., None] * np.array([230, 60, 30], np.uint8) + 20
    for t in range(T):
        for (d, (y0, y1, x0, x1)), tx in zip(layers, tex, strict=True):
            rgb[t, y0:y1, x0:x1], depth[t, y0:y1, x0:x1] = tx[y0:y1, x0:x1], d
        (x,) = px(60 + 8 * t)
        rgb[t, by : by + bh, x : x + bw], depth[t, by : by + bh, x : x + bw] = box[:, : w - x], 2.0
    return rgb, depth


def write(out: Path, h: int, w: int, shots: list[dict], tier: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rgb, depth = clip(h, w)
    encode_video(rgb, out / "synthetic.mp4", 24)
    f = 0.9 * w
    np.savez(
        out / "geometry.npz",
        depth=depth.astype(np.float16),
        K=np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]),
        c2w=np.stack([np.eye(4)] * T),
        scale=np.array(1.0),
    )
    (out / "shots.json").write_text(json.dumps(shots))
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    build(
        parser.parse_args(
            [
                "--source",
                str(out / "synthetic.mp4"),
                "--geometry",
                str(out / "geometry.npz"),
                "--shots",
                str(out / "shots.json"),
                "--caption",
                CAPTION,
                "--out",
                str(out / "requests"),
                "--tier",
                str(tier),
            ]
        )
    )


def main() -> None:
    out = Path(sys.argv[1])
    arc = np.linspace(0.0, 20.0, T).round(4).tolist()
    bullet_time = {"name": "bullet_time", "tau": [40] * T, "orbit": {"theta": arc, "pivot": 5.0}}
    orbit = {"name": "orbit", "tau": list(range(T)), "orbit": {"theta": arc, "pivot": 5.0}}
    write(out, H, W, [bullet_time, orbit], 480)
    write(out / "720", 720, 1280, [{**orbit, "name": "orbit720"}], 720)


if __name__ == "__main__":
    main()
