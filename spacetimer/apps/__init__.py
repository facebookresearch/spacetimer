# Copyright (c) Meta Platforms, Inc. and affiliates.

"""The registry of every spacetimer-demo application: name, family module, one-line description.

``spacetimer-demo list`` prints this table; README.md and docs/APPLICATIONS.md follow it. Each app is the function of the
same name (dashes as underscores) in ``spacetimer/apps/<module>.py``: it turns the prepared clip
(:class:`~spacetimer.apps.scene.Scene`) and the command-line options into shots for the request builder (``name``,
``tau``, ``relative_c2w``, optional ``focal_scale`` and ``caption``). ``post`` names its step in
:mod:`spacetimer.apps.post`.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class App:
    name: str
    module: str
    summary: str
    post: str = "single"
    needs: tuple[str, ...] = ()

    @property
    def build(self) -> Callable[..., list[dict[str, Any]]]:
        return getattr(importlib.import_module(f"spacetimer.apps.{self.module}"), self.name.replace("-", "_"))


_ = App
FAMILIES: dict[str, list[App]] = {
    "Freeze or re-time while the camera moves": [
        _("bullet-time", "camera_time", "Freeze one instant (--frame) while the camera arcs around the subject (--angle, default 45; --elevation, default 4)."),
        _("orbit", "camera_time", "Time runs normally while the camera arcs around the moving subject (--angle, default 30)."),
        _("freeze-resume", "camera_time", "Time stops at --frame for --hold frames (default 20), then resumes, while the camera arcs (--angle, default 45)."),
        _("ping-pong-orbit", "camera_time", "Time plays 40 frames forward and back around --frame while the camera arcs (--angle, default 45)."),
        _("reverse-orbit", "camera_time", "Time runs backward while the camera swings round (--angle, default 60) or cranes up (--elevation)."),
        _("slow-motion", "camera_time", "Slow motion (--speed, default 0.5) around --frame; locked camera, or an arc with --angle. Needs --x4 or --interpolate."),
        _("ramp-orbit", "camera_time", "Speed ramp x2 -> x0.25 into a freeze at --frame, then the camera swings round (--angle, default 60). Needs --x4 or --interpolate."),
        _("ramp-crane", "camera_time", "Speed ramp into a freeze at --frame, then the camera cranes up (--elevation, default 60). Needs --x4 or --interpolate."),
    ],
    "Fly the camera around a frozen moment": [
        _("vertical-arc", "camera_time", "Frozen at --frame, the camera arcs from eye level up to --elevation (default 60); --pull-back widens the distance."),
        _("diagonal-arc", "camera_time", "Frozen at --frame, the camera arcs sideways (--angle, default 45) while rising to --elevation (default 30)."),
        _("spiral", "camera_time", "Frozen at --frame, the camera spirals round (--angle, default 60) while pushing in (--push, default 0.4) and rising 6°."),
        _("rise", "camera_time", "Frozen at --frame, the camera rises to --height meters (default 0.85x the subject distance) and tilts down."),
        _("lift-off", "camera_time", "Drone lift-off: the camera climbs --height meters (default 2.5x the subject distance, 10-50 m), looking at the subject; --time freeze|normal|slow."),
        _("dolly-zoom", "camera_time", "Vertigo on a freeze at --frame: the camera pulls back to --zoom x the subject distance (default 3.6) while zooming in, then time resumes."),
    ],
    "Change the lens or frame": [
        _("zoom-out", "lens", "The lens widens to --zoom (default 0.25 = 4x the field of view); outside the input view is generated. --time freeze-play, --curve constant."),
        _("breathing-lens", "lens", "The focal length swings 1 -> --zoom (default 0.55) -> 1 twice over the clip, camera fixed."),
        _("step-zoom", "lens", "Three quick optical zoom-outs with holds: focal 1 -> 0.63 -> 0.4 -> 0.25."),
        _("teleport", "lens", "Zoom out 4x and the caption decides the revealed world: one --caption per place or season. --time freeze|slow|freeze-resume|reverse.", post="flip"),
        _("any-aspect", "lens", "Landscape to portrait or square: the field of view widens (--zoom 0.5625), then centered --to crops (default 9:16 and 1:1).", post="aspect"),
    ],
    "Fix or convert a video": [
        _("stereo", "video_tools", "Mono to stereo: Spacetimer renders the right eye --baseline meters to the right (default 0.065); side by side, anaglyph, wiggle.", post="stereo"),
        _("stabilize", "video_tools", "Stabilization, whole frame kept: --mode lock (tripod), calm (smoothed path, --sigma 0.67 s) or horizon (roll leveled).", post="compare"),
        _("subject-lock", "video_tools", "The camera turns (rotation only) to keep the subject where it is in --frame: --mask follows a moving subject, --point locks a static point.", post="compare"),
        _("eraser", "eraser", "Removes the object in --mask while the camera arcs away (--angle, default 20); caption without the object.",
          post="compare", needs=("mask",)),
    ],
    "New camera angles and edits": [
        _("side-view", "cinematic", "A second operator --angle degrees round the subject (default 30), following it for the whole clip."),
        _("high-view", "cinematic", "A raised camera --elevation degrees above the subject (default 30, slightly wider lens), following it."),
        _("close-up", "cinematic", "Push in: the camera dollies 50% toward the subject and zooms 1.5x with a 10° arc, centering it."),
        _("dolly-out", "cinematic", "The camera travels straight back 2.5x the subject distance, rising slightly, looking the same way."),
        _("drone-pullback", "cinematic", "Dronie: the camera rises 3x and backs off 1x the subject distance, looking at it, lens 1 -> 0.5."),
        _("multi-angle", "cinematic", "A camera crew from one take: wide, side and high cameras cut together on one timeline; + a x0.25 replay with --x4/--interpolate.", post="cuts"),
        _("split-screen", "cinematic", "Two new angles of the same moment (side and high), stacked under the input.", post="stack"),
        _("hype-cam", "cinematic", "One take of holds and fast whips between six viewpoints."),
        _("look-behind", "cinematic", "The camera pans 180° in place; what is behind the filmer comes from the caption."),
    ],
}  # fmt: skip
APP_LIST = [a for apps in FAMILIES.values() for a in apps]
APPS = {a.name: a for a in APP_LIST}


def shot(
    name: str, tau: list[float], rel: list[np.ndarray], focal: list[float] | None = None, caption: str | None = None
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "tau": [float(x) for x in tau],
        "relative_c2w": [np.asarray(m).tolist() for m in rel],
    }
    if focal is not None:
        out["focal_scale"] = [float(x) for x in focal]
    if caption is not None:
        out["caption"] = caption
    return out


def opt(o: Any, key: str, default: Any) -> Any:
    value = getattr(o, key, None)
    return default if value is None else value
