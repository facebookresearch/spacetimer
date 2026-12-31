# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Video decode (PyAV) and encode (ffmpeg, libx264)."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Generator, Iterable, Iterator, Sequence
from contextlib import contextmanager, suppress
from itertools import chain, islice
from pathlib import Path
from typing import Any

import av
import numpy as np

X264_SLOW = ("-c:v", "libx264", "-crf", "12", "-preset", "slow", "-pix_fmt", "yuv420p")


def ffmpeg_exe() -> str:
    """Return system ``ffmpeg`` on ``PATH``, or fall back to ``imageio-ffmpeg``'s bundled binary."""
    if exe := shutil.which("ffmpeg"):
        return exe
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise FileNotFoundError(
            "ffmpeg not found on PATH and imageio-ffmpeg is not installed; install ffmpeg or imageio-ffmpeg"
        ) from exc
    return str(imageio_ffmpeg.get_ffmpeg_exe())


def probe(path: str | Path) -> tuple[float, int]:
    """Frame rate (0 if unknown) and display rotation in degrees counterclockwise (phones record it as metadata)."""
    with av.open(str(path), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        return float(stream.average_rate or 0), next(container.decode(stream)).rotation


def _decode(path: str | Path) -> Iterator[Any]:
    """PyAV frames in presentation order, one at a time."""
    with av.open(str(path), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        yield from container.decode(stream)


def _rgb(frame: Any) -> np.ndarray:
    """Upright (display rotation applied) ``[H, W, 3]`` uint8 RGB."""
    return np.rot90(frame.to_ndarray(format="rgb24"), round(frame.rotation / 90) % 4)


def decode_video(path: str | Path) -> np.ndarray:
    """All frames in presentation order, upright, ``[N, H, W, 3]`` uint8 RGB."""
    return np.stack([_rgb(f) for f in _decode(path)])


def count_frames(path: str | Path, limit: int | None = None) -> int:
    """Number of frames; decoding stops at ``limit``."""
    return sum(1 for _ in islice(_decode(path), limit))


def select_frames(path: str | Path, indices: Sequence[int]) -> Iterator[np.ndarray]:
    """The frames at the non-decreasing ``indices`` (past the end: the last frame), holding one in memory at a time."""
    position, frame = -1, None
    frames = _decode(path)
    for i in indices:
        while position < i and (following := next(frames, None)) is not None:
            position, frame = position + 1, following
        if frame is None:
            raise ValueError(f"{path} has no video frames")
        yield _rgb(frame)


def encode_video(frames: Iterable[np.ndarray], path: str | Path, fps: float) -> None:
    """Encodes ``[H, W, 3]`` uint8 RGB frames (an array or a stream of them)."""
    frames = iter(frames)
    first = next(frames)
    h, w = first.shape[:2]
    command = [
        ffmpeg_exe(), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", f"{fps:g}", "-i", "-",
        *X264_SLOW, "-movflags", "+faststart", str(path),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    with suppress(BrokenPipeError), process:  # a broken pipe: ffmpeg failed, reported below
        for frame in chain([first], frames):
            process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


@contextmanager
def replacing(path: Path) -> Generator[Path, None, None]:
    """A temporary sibling to write to; it becomes ``path`` on success and is removed on an error or interrupt."""
    partial = path.with_name(f".{path.stem}.{os.getpid()}{path.suffix}")
    try:
        yield partial
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
