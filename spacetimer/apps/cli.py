# Copyright (c) Meta Platforms, Inc. and affiliates.

"""spacetimer-demo: run a Spacetimer application on your own video, end to end.

    spacetimer-demo list
    spacetimer-demo bullet-time --video clip.mp4 --caption "A man jumps on a trampoline." --model nano -o out/

Steps (each is skipped when its output already exists in ``-o``, so a run can be resumed):
1. ``source.mp4``: 81 frames at --fps from --start (or the whole clip subsampled, --span all), at most 1280 px wide;
2. ``geometry.npz``: ``spacetimer-build-requests geometry`` (or --geometry);
3. ``shots.json`` + ``requests/``: the app's shots through the request builder;
4. ``gen/``: ``spacetimer-infer`` (skipped with --stop-after requests, e.g. to generate on another machine);
5. ``final*.mp4`` and ``contact_sheet.jpg``: the app's post-processing.
"""

from __future__ import annotations

import argparse
import json
import math
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from spacetimer.apps import APPS, eraser, FAMILIES, post as post_mod
from spacetimer.apps.interp import make_x4
from spacetimer.apps.scene import Scene, T
from spacetimer.builder import requests
from spacetimer.builder.video import count_frames, decode_video, encode_video, probe, select_frames


def parser(apps) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spacetimer-demo",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    p.add_argument("app", choices=["list", *apps])
    p.add_argument("--video", help="input video (any length, fps and size)")
    p.add_argument(
        "--caption",
        action="append",
        help="one sentence describing the video's content, never the camera (teleport: one per place, repeat the flag)",
    )
    p.add_argument("-o", "--output", help="output directory")
    p.add_argument(
        "--model", choices=["super", "nano"], default="super", help="super: Spacetimer; nano: Spacetimer-Nano"
    )
    p.add_argument(
        "--gpus",
        type=int,
        help="GPUs for spacetimer-infer; each request runs on all of them (default 1 for nano, 8 for super)",
    )
    p.add_argument("--seed", type=int, default=0)
    g = p.add_argument_group("clip")
    g.add_argument("--start", type=float, default=0.0, help="start of the 81-frame window, seconds")
    g.add_argument(
        "--span", choices=["window", "all"], default="window", help="all: the whole clip subsampled to 81 frames"
    )
    g.add_argument("--fps", type=int, choices=[24, 15], default=24, help="frame rate of the 81-frame window")
    g.add_argument(
        "--frame",
        type=int,
        help="key frame (0-80) of the prepared clip: the frozen instant, the slow-motion center (default 40)",
    )
    g.add_argument("--at", type=float, help="key frame as seconds into the prepared clip")
    g.add_argument("--point", help="subject x,y in 0-1 image coordinates of the key frame (default 0.5,0.5)")
    g.add_argument("--pivot", help="subject X,Y,Z in meters in the key frame's camera (overrides --point)")
    g.add_argument("--mask", help="subject mask video (white = subject), same timing as --video")
    g.add_argument("--geometry", help="existing geometry npz for the prepared clip (skips step 2)")
    g.add_argument("--metric-scale", type=float, help="passed to the geometry step: meters per geometry unit")
    g = p.add_argument_group("app options (defaults per app: see `spacetimer-demo list`)")
    for name, kind, text in [
        ("--angle", float, "degrees around the subject"),
        ("--elevation", float, "degrees above the subject"),
        ("--height", float, "meters"),
        ("--zoom", float, "focal-length factor (<1 = wider)"),
        ("--speed", float, "time factor"),
        ("--push", float, "dolly-in, fraction of the subject distance"),
        ("--pull-back", float, "fraction of the subject distance"),
        ("--baseline", float, "stereo baseline, meters"),
        ("--sigma", float, "calm-cam smoothing, seconds"),
        ("--hold", int, "freeze length, frames"),
        ("--dilate", int, "eraser mask dilation, pixels (default 16)"),
    ]:
        g.add_argument(name, type=kind, help=text)
    g.add_argument(
        "--time",
        help="time map for lift-off (freeze|normal|slow) and zoom-out/teleport (normal|freeze|freeze-play|slow|freeze-resume|reverse)",
    )
    g.add_argument("--mode", help="stabilize: lock|calm|horizon")
    g.add_argument("--curve", help="zoom-out: exp|ease|constant; bullet-time, orbit: linear|ease")
    g.add_argument("--to", action="append", help="any-aspect output aspect (9:16, 1:1, 3:4, 4:3, 16:9); repeatable")
    g = p.add_argument_group("slow motion (fractional time maps; off by default)")
    g.add_argument("--x4", help="your own 4x-frame-rate copy of the prepared source.mp4")
    g.add_argument(
        "--interpolate", choices=["rife", "ffmpeg"], help="build the 4x copy with Practical-RIFE or ffmpeg minterpolate"
    )
    g.add_argument("--rife-dir", help="Practical-RIFE checkout (with train_log/)")
    g = p.add_argument_group("run")
    g.add_argument(
        "--weights-dir",
        type=Path,
        help="local copy of the Spacetimer weights (or SPACETIMER_WEIGHTS_DIR)",
    )
    g.add_argument(
        "--base-dir",
        type=Path,
        help="local copy of the Cosmos 3 repository at the pinned revision (or SPACETIMER_BASE_DIR)",
    )
    g.add_argument(
        "--cache-dir",
        type=Path,
        help="directory for assembled checkpoints (or SPACETIMER_CACHE_DIR)",
    )
    g.add_argument("--stop-after", choices=["requests"], help="stop before generating")
    g.add_argument(
        "--force",
        action="store_true",
        help="redo every step even when outputs exist in -o (also after a change of clip, model or seed)",
    )
    g.add_argument("--tier", type=int, default=480, help=argparse.SUPPRESS)
    g.add_argument("--markdown", action="store_true", help="list: print the README table")
    return p


def list_apps(markdown: bool) -> None:
    if markdown:  # the README table
        print("| What you can do | Applications |\n|---|---|")
        for family, apps in FAMILIES.items():
            print(f"| {family} | " + " · ".join(f"[{a.name}](docs/APPLICATIONS.md#{a.name})" for a in apps) + " |")
        return
    for family, apps in FAMILIES.items():
        print(f"\n{family}")
        for a in apps:
            print(f"  {a.name:16s} {a.summary}")


def _parse_point(raw: str) -> tuple[float, float]:
    try:
        parts = [float(x) for x in raw.split(",")]
    except ValueError as exc:
        raise SystemExit(f"--point expects x,y (2 numbers), got {raw!r}") from exc
    if len(parts) != 2:
        raise SystemExit(f"--point expects x,y (2 numbers), got {raw!r}")
    return (parts[0], parts[1])


def _parse_pivot(raw: str) -> list[float]:
    try:
        parts = [float(x) for x in raw.split(",")]
    except ValueError as exc:
        raise SystemExit(f"--pivot expects X,Y,Z (3 numbers), got {raw!r}") from exc
    if len(parts) != 3:
        raise SystemExit(f"--pivot expects X,Y,Z (3 numbers), got {raw!r}")
    return parts


_TIME_CHOICES: dict[str, tuple[str, ...]] = {
    "lift-off": ("freeze", "normal", "slow"),
    "zoom-out": ("normal", "freeze", "freeze-play", "slow", "freeze-resume", "reverse"),
    "teleport": ("normal", "freeze", "freeze-play", "slow", "freeze-resume", "reverse"),
}
_CURVE_CHOICES: dict[str, tuple[str, ...]] = {
    "zoom-out": ("exp", "ease", "constant"),
    "bullet-time": ("linear", "ease"),
    "orbit": ("linear", "ease"),
}
_MODE_CHOICES: dict[str, tuple[str, ...]] = {
    "stabilize": ("lock", "calm", "horizon"),
}


def _validate_options(app_name: str, o: argparse.Namespace) -> tuple[tuple[float, float], list[float] | None]:
    point = _parse_point(o.point) if o.point else (0.5, 0.5)
    pivot = _parse_pivot(o.pivot) if o.pivot else None
    if o.gpus is not None and o.gpus < 1:
        raise SystemExit("--gpus must be >= 1")
    if o.dilate is not None and o.dilate < 0:
        raise SystemExit("--dilate must be >= 0")
    if not 0 <= o.start < math.inf:
        raise SystemExit("--start must be >= 0")
    if not all(c.strip() for c in o.caption):
        raise SystemExit("--caption must be non-empty")
    if o.zoom is not None and not 0 < o.zoom < math.inf:
        raise SystemExit("--zoom must be > 0")
    if app_name == "any-aspect" and o.zoom is not None and o.zoom > 1:
        raise SystemExit("--zoom must be <= 1 for any-aspect")
    if o.to:
        for aspect in o.to:
            if aspect not in post_mod.ASPECTS:
                raise SystemExit(f"unknown --to {aspect!r} ({', '.join(post_mod.ASPECTS)})")
    if o.time is not None and app_name in _TIME_CHOICES and o.time not in _TIME_CHOICES[app_name]:
        raise SystemExit(f"unknown --time {o.time!r} for {app_name} ({', '.join(_TIME_CHOICES[app_name])})")
    if o.curve is not None and app_name in _CURVE_CHOICES and o.curve not in _CURVE_CHOICES[app_name]:
        raise SystemExit(f"unknown --curve {o.curve!r} for {app_name} ({', '.join(_CURVE_CHOICES[app_name])})")
    if o.mode is not None and app_name in _MODE_CHOICES and o.mode not in _MODE_CHOICES[app_name]:
        raise SystemExit(f"unknown --mode {o.mode!r} for {app_name} ({', '.join(_MODE_CHOICES[app_name])})")
    return point, pivot


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    code = subprocess.run(cmd).returncode
    if code < 0:
        raise SystemExit(f"killed by signal {-code}")
    if code:  # the command has printed its error
        raise SystemExit(code)


def _resume_command() -> str:
    """This command without --force and --stop-after."""
    args, keep = iter(sys.argv[1:]), []
    for arg in args:
        if arg == "--stop-after":
            next(args)
        elif arg != "--force" and not arg.startswith("--stop-after="):
            keep.append(arg)
    return shlex.join(["spacetimer-demo", *keep])


def _file_id(path: str | None) -> list[str | int] | None:
    return [Path(path).name, Path(path).stat().st_size] if path else None


def _fit(frame: np.ndarray) -> np.ndarray:
    """At most 1280 pixels wide, even size."""
    h, w = frame.shape[:2]
    frames = post_mod.resize(frame[None], 1280, 2 * round(1280 * h / w / 2)) if w > 1280 else frame[None]
    return post_mod.even(frames)[0]


def _write_mask(path: str, idx: Sequence[int], out: Path, fps: float) -> None:
    """``mask.mp4``, white where any channel of the mask is set; masks may hold 0/255 or 0/1."""
    mask = np.stack([_fit(f).max(-1) for f in select_frames(path, idx)])
    mask = mask > (127 if mask.max() > 1 else 0)
    if not mask.any():
        raise SystemExit("--mask has no foreground pixels (white = subject) in the chosen clip")
    encode_video((np.repeat(m[..., None], 3, -1) * np.uint8(255) for m in mask), out / "mask.mp4", fps)


def prepare(o, out: Path) -> dict:
    """``source.mp4`` (+ ``mask.mp4``) of 81 frames; returns the clip facts written to ``clip.json``."""
    meta_path = out / "clip.json"
    if meta_path.exists() and (out / "source.mp4").exists():
        meta = json.loads(meta_path.read_text())
        if o.mask and not (out / "mask.mp4").exists():
            _write_mask(o.mask, meta["source_frames"], out, meta["fps"])
        return meta
    rate, rotation = probe(o.video)
    rate = rate or o.fps
    if o.span == "all":
        count = count_frames(o.video)
        idx = np.linspace(0, count - 1, T).round().astype(int)
        display_fps = T / (count / rate)
    else:
        idx = (round(o.start * rate) + np.arange(T) * (rate / o.fps)).round().astype(int)
        # One frame more than needed tells an 81-frame video from a longer one.
        count = count_frames(o.video, int(idx[-1]) + 2)
        idx = idx[idx < count]
        display_fps = o.fps
    real = len(idx)
    if real == 0:
        raise SystemExit(f"--start {o.start} is past the end of {o.video} ({count} frames at {rate:g} fps)")
    idx = np.concatenate([idx, np.full(T - real, idx[-1])]).astype(int)
    height, width = next(select_frames(o.video, [0])).shape[:2]
    meta = {"fps": o.fps, "display_fps": display_fps, "real_frames": real, "source_frames": idx.tolist()}
    as_is = (
        o.span == "window"
        and o.start == 0
        and count == T
        and abs(rate - o.fps) < 1e-6
        and width <= 1280
        and height % 2 == 0
        and width % 2 == 0
        and not rotation
    )

    if as_is:
        (out / "source.mp4").write_bytes(Path(o.video).read_bytes())
    else:
        encode_video(map(_fit, select_frames(o.video, meta["source_frames"])), out / "source.mp4", o.fps)
    if o.mask:
        _write_mask(o.mask, meta["source_frames"], out, o.fps)
    meta_path.write_text(json.dumps(meta))
    return meta


def main() -> None:
    o = parser(APPS).parse_args()
    if o.app == "list":
        return list_apps(o.markdown)
    spec = APPS[o.app]
    if not (o.video and o.caption and o.output):
        raise SystemExit("--video, --caption and -o are required")
    if "mask" in spec.needs and not o.mask:
        raise SystemExit(f"{spec.name} needs --mask")
    point, pivot = _validate_options(spec.name, o)
    out = Path(o.output)
    inputs = [Path(p) for p in (o.video, o.mask, o.geometry, o.x4) if p]
    for path in inputs:
        if not path.is_file():
            raise SystemExit(f"{path} not found")
    written = {(out / name).resolve() for name in ("source.mp4", "mask.mp4", "source_erased.mp4", "final.mp4")}
    for path in (Path(p) for p in (o.video, o.mask) if p):
        if path.resolve() in written:
            raise SystemExit(f"{path} would be overwritten: use another -o directory")
    out.mkdir(parents=True, exist_ok=True)

    video, mask_path = Path(o.video), Path(o.mask) if o.mask else None
    settings = {
        "app": spec.name,
        "clip": {
            "video": video.name,
            "bytes": video.stat().st_size,
            "start": o.start,
            "span": o.span,
            "fps": o.fps,
            "mask": mask_path.name if mask_path else None,
            "mask_bytes": mask_path.stat().st_size if mask_path else None,
        },
        "model": o.model,
        "seed": o.seed,
        "metric_scale": o.metric_scale,
        "geometry": _file_id(o.geometry),
        "interpolate": o.interpolate,
        "x4": _file_id(o.x4),
        "dilate": o.dilate,
    }
    run_path = out / "run.json"
    if run_path.exists() and not o.force:
        previous = json.loads(run_path.read_text())
        changed = [k for k in settings if settings[k] != previous.get(k)]
        if not (out / "requests").exists():  # not used yet, e.g. --interpolate after the message asking for it
            unused = {"geometry", "x4", "dilate"}
            unused |= {"metric_scale"} if not (out / "geometry.npz").exists() else set()
            unused |= {"interpolate"} if not (out / "source_x4.mp4").exists() else set()
            changed = [k for k in changed if k not in unused]
        if changed:
            raise SystemExit(f"{out} holds a run with another {', '.join(changed)}: use a new -o directory or --force")
    if o.stop_after is None and (o.force or not any(out.glob("gen/*/vision.mp4"))):
        need, have = o.gpus or (1 if o.model == "nano" else 8), torch.cuda.device_count()
        if need > have:
            asked = f"--gpus {need}" if o.gpus else f"--model {o.model} defaults to {need} GPU(s)"
            raise SystemExit(
                f"{asked}, found {have}: pass --gpus 1, 2, 4 or 8 as README.md#hardware-and-runtime gives for your GPUs, "
                "or --stop-after requests to generate on another machine"
            )
    if o.force:
        if o.stop_after is None:  # else generations copied back from another machine
            shutil.rmtree(out / "gen", ignore_errors=True)
        shutil.rmtree(out / "requests", ignore_errors=True)
        given = {path.resolve() for path in inputs}
        for name in (
            "run.json",
            "clip.json",
            "source.mp4",
            "mask.mp4",
            "geometry.npz",
            "source_x4.mp4",
            "shots.json",
        ):
            if (out / name).resolve() not in given:
                (out / name).unlink(missing_ok=True)

    clip = prepare(o, out)
    run_path.write_text(json.dumps(settings))
    o.fps = clip["fps"]
    height, width = next(select_frames(out / "source.mp4", [0])).shape[:2]
    hw = (height, width)
    geometry = Path(o.geometry) if o.geometry else out / "geometry.npz"
    if not geometry.exists():
        run(
            [
                sys.executable,
                "-m",
                "spacetimer.builder.cli",
                "geometry",
                "--source",
                str(out / "source.mp4"),
                "--out",
                str(geometry),
                *(["--metric-scale", str(o.metric_scale)] if o.metric_scale is not None else []),
            ]
        )

    key = o.frame if o.frame is not None else (round(o.at * o.fps) if o.at is not None else T // 2)
    mask = decode_video(out / "mask.mp4")[..., 0] > 127 if o.mask else None
    if mask is not None and mask.shape[1:] != hw:  # nearest neighbor
        rows, cols = (((np.arange(n) + 0.5) * m / n).astype(int) for n, m in zip(hw, mask.shape[1:], strict=True))
        mask = mask[:, rows][:, :, cols]
    scene = Scene(
        dict(np.load(geometry)), hw, clip["real_frames"], key,
        point=point,
        pivot=pivot,
        mask=mask if mask is not None and spec.name != "eraser" else None,
    )  # fmt: skip
    shots = spec.build(scene, o)
    shots_path = out / "shots.json"
    shots_text = json.dumps(shots)
    req = out / "requests"
    if (req / "requests.jsonl").exists() and not o.force:
        stale_shots = shots_path.exists() and shots_path.read_text() != shots_text
        stale_caption = False
        if not stale_shots:
            existing_rows = [
                json.loads(line) for line in (req / "requests.jsonl").read_text().splitlines() if line.strip()
            ]
            expected_captions = [s.get("caption", o.caption[0]) for s in shots]
            existing_captions = [json.loads(r["prompt"]).get("temporal_caption") for r in existing_rows]
            stale_caption = existing_captions != expected_captions
        if stale_shots or stale_caption:
            raise SystemExit(
                f"existing requests in {req} were built with different shot options or captions: "
                "pass --force to rebuild or use a new -o directory"
            )
    shots_path.write_text(shots_text)

    x4 = o.x4
    if any(abs(t - round(t)) > 1e-6 for s in shots for t in s["tau"]) and not x4:
        if not o.interpolate:
            raise SystemExit(
                f"{spec.name} uses fractional source times (slow motion): give --x4 FILE or --interpolate rife|ffmpeg"
            )
        x4 = str(out / "source_x4.mp4")
        if not Path(x4).exists():
            make_x4(o.interpolate, out / "source.mp4", Path(x4), o.fps, o.rife_dir)

    if o.force or not (req / "requests.jsonl").exists():
        source = out / "source.mp4"
        dropped: np.ndarray | None = None
        if spec.name == "eraser":
            assert mask is not None
            dropped = eraser.erase(out, mask, 16 if o.dilate is None else o.dilate)
            source = out / "source_erased.mp4"
        requests.build(
            requests.BuildConfig(
                source=source,
                source_x4=x4,
                geometry=geometry,
                shots=shots_path,
                caption=o.caption[0],
                out=req,
                tier=o.tier,
                fps=o.fps,
                target_aspect=None,
                seed=o.seed,
            )
        )
        if dropped is not None:
            for s in shots:
                eraser.drop_tokens(req / s["name"], dropped, s["tau"], hw, o.tier)

    gen = out / "gen"
    if o.force or not all((gen / s["name"] / "vision.mp4").exists() for s in shots):
        infer = [
            "--model",
            o.model,
            "-i",
            str(req / "requests.jsonl"),
            "-o",
            str(gen),
            "--seed",
            str(o.seed),
            *(["--gpus", str(o.gpus)] if o.gpus else []),
            *(["--weights-dir", str(o.weights_dir)] if o.weights_dir else []),
            *(["--base-dir", str(o.base_dir)] if o.base_dir else []),
            *(["--cache-dir", str(o.cache_dir)] if o.cache_dir else []),
        ]
        if o.stop_after == "requests":
            stale = f" (replacing the earlier generations in {gen})" if gen.exists() else ""
            print(
                f"requests ready; generate with{stale}:\n  "
                + shlex.join(["spacetimer-infer", *infer])
                + "\nthen post-process with:\n  "
                + _resume_command()
            )
            return
        run([sys.executable, "-m", "spacetimer.cli", *infer])

    finals = post_mod.run(spec.post, out, shots, hw, clip["display_fps"], o)
    post_mod.contact_sheet(finals[0], out / "contact_sheet.jpg")
    for f in finals:
        print(f)


if __name__ == "__main__":
    main()
