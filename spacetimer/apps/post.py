# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Post-processing: turns the generations of an app into its final videos (all 1:1 frame copies, no interpolation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from spacetimer.builder.tokens import content_hw, LATENT_PIXELS
from spacetimer.builder.video import decode_video, encode_video

ASPECTS = {"9:16": 9 / 16, "1:1": 1.0, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9}


def resize(frames: np.ndarray, w: int, h: int) -> np.ndarray:
    return np.stack([np.asarray(Image.fromarray(f).resize((w, h), Image.Resampling.BICUBIC)) for f in frames])


def generation(out: Path, name: str, content: tuple[int, int]) -> np.ndarray:
    """A generation without canvas padding: Cosmos keeps whole latents of the ``content`` (height, width), from the top
    left."""
    h, w = (n // LATENT_PIXELS * LATENT_PIXELS for n in content)
    return decode_video(out / "gen" / name / "vision.mp4")[:, :h, :w]


def input_like(out: Path, like: np.ndarray, content: tuple[int, int]) -> np.ndarray:
    """The input as the model saw it: resized to ``content`` (height, width), then cropped to the generation's size."""
    frames = resize(decode_video(out / "source.mp4")[: len(like)], content[1], content[0])
    return frames[:, : like.shape[1], : like.shape[2]]


def crop(frames: np.ndarray, aspect: float) -> np.ndarray:
    """Largest centered window of ``aspect`` (even size)."""
    h, w = frames.shape[1:3]
    cw, ch = (2 * round(h * aspect / 2), h) if w / h > aspect else (w, 2 * round(w / aspect / 2))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return frames[:, y0 : y0 + ch, x0 : x0 + cw]


def even(frames: np.ndarray) -> np.ndarray:
    return frames[:, : frames.shape[1] // 2 * 2, : frames.shape[2] // 2 * 2]


def aspect_compare(
    gen: np.ndarray, src: np.ndarray, content: tuple[int, int], zoom: float, aspect: float
) -> np.ndarray:
    """Left: a plain ``aspect`` crop of the input at its true scale inside our crop's frame (rest of the input dimmed,
    checkerboard where the input has no pixels, yellow outline); right: our crop. The lens zooms about the center of the
    ``content`` (height, width), of which ``gen`` and ``src`` are the top left."""
    ours = crop(gen, aspect)
    h, w = gen.shape[1:3]
    ch, cw = ours.shape[1:3]
    sh, sw = 2 * round(h * zoom / 2), 2 * round(w * zoom / 2)  # the input inside our frame
    yy, xx = np.mgrid[0:ch, 0:cw]
    panel = np.where((((yy // 24) + (xx // 24)) % 2)[None, ..., None] == 0, 30, 45).astype(np.uint8).repeat(3, -1)
    panel = np.broadcast_to(panel, (len(gen), ch, cw, 3)).copy()
    small = resize(src, sw, sh)
    # Input top-left in panel coordinates (may be negative).
    oy = round(content[0] * (1 - zoom) / 2) - (h - ch) // 2
    ox = round(content[1] * (1 - zoom) / 2) - (w - cw) // 2
    y0, y1, x0, x1 = max(0, oy), min(ch, oy + sh), max(0, ox), min(cw, ox + sw)
    panel[:, y0:y1, x0:x1] = (small[:, y0 - oy : y1 - oy, x0 - ox : x1 - ox] * 0.38).astype(np.uint8)
    plain = crop(small, aspect)
    ph, pw = plain.shape[1:3]
    py, px = min(oy + (sh - ph) // 2, ch - ph), min(ox + (sw - pw) // 2, cw - pw)
    panel[:, py : py + ph, px : px + pw] = plain
    yellow = np.array([239, 199, 51], np.uint8)
    panel[:, max(0, py - 2) : py, px : px + pw] = yellow
    panel[:, py + ph : py + ph + 2, px : px + pw] = yellow
    panel[:, py : py + ph, max(0, px - 2) : px] = yellow
    panel[:, py : py + ph, px + pw : px + pw + 2] = yellow
    return np.concatenate([panel, np.full((len(gen), ch, 8, 3), 0, np.uint8), ours], 2)


def run(kind: str, out: Path, shots: list[dict], src_hw: tuple[int, int], fps: float, o) -> list[Path]:
    """Writes ``out/final*.mp4`` for the app's post-processing ``kind``; returns the paths, main video first."""
    names = [s["name"] for s in shots]
    content = content_hw(src_hw, o.tier)
    gens = {n: generation(out, n, content) for n in names}
    first = gens[names[0]]
    files: dict[str, np.ndarray] = {}
    if kind == "single":
        files["final"] = first
    elif kind == "compare":
        files["final"] = first
        files["final_compare"] = np.concatenate([input_like(out, first, content), first], 2)
    elif kind == "flip":
        files["final"] = np.concatenate([gens[n] for n in names])
        for n in names:
            files[f"final_{n}"] = gens[n]
    elif kind == "cuts":  # same timeline: input, then each camera for a quarter of the clip; a replay is appended
        cams = [n for n in names if n != "replay"]
        clip = input_like(out, first, content)
        parts = [clip] + [gens[n] for n in cams]
        edges = np.linspace(0, len(first), len(parts) + 1).round().astype(int)
        cut = np.concatenate([p[a:b] for p, a, b in zip(parts, edges[:-1], edges[1:], strict=True)])
        files["final"] = np.concatenate([cut, gens["replay"]]) if "replay" in gens else cut
        for n in names:
            files[f"final_{n}"] = gens[n]
    elif kind == "stack":
        a, b = (resize(gens[n], first.shape[2] // 2 // 2 * 2, first.shape[1] // 2 // 2 * 2) for n in names[:2])
        top = resize(input_like(out, first, content), a.shape[2], a.shape[1])
        pad = np.zeros_like(top[:, :, : a.shape[2] // 2])
        files["final"] = np.concatenate([np.concatenate([pad, top, pad], 2), np.concatenate([a, b], 2)], 1)
    elif kind == "stereo":
        left = input_like(out, first, content)
        files["final"] = np.concatenate([left, first], 2)
        ana = first.copy()
        ana[..., 0] = left[..., 0]
        files["final_anaglyph"] = ana
        files["final_wiggle"] = np.stack([left[t] if (t // 3) % 2 == 0 else first[t] for t in range(len(first))])
    elif kind == "aspect":
        src = input_like(out, first, content)
        zoom = float(shots[0]["focal_scale"][0])
        for to in o.to or ["9:16", "1:1"]:
            tag = to.replace(":", "x")
            files[f"final_{tag}"] = crop(first, ASPECTS[to])
            files[f"compare_{tag}"] = aspect_compare(first, src, content, zoom, ASPECTS[to])
        files["final"] = first
    else:
        raise ValueError(kind)
    paths = []
    for name, frames in files.items():
        path = out / f"{name}.mp4"
        encode_video(even(frames), path, fps)
        paths.append(path)
    return paths


def contact_sheet(video: Path, path: Path, n: int = 6, width: int = 1600) -> None:
    frames = decode_video(video)
    idx = np.linspace(0, len(frames) - 1, n).round().astype(int)
    row = np.concatenate([frames[i] for i in idx], 1)
    h = round(row.shape[0] * width / row.shape[1])
    Image.fromarray(row).resize((width, h), Image.Resampling.BICUBIC).save(path, quality=90)
