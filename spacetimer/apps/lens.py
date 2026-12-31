# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Lens control through the target intrinsics: zoom-outs, breathing lens, step zoom, teleport, any aspect ratio."""

from __future__ import annotations

import math

import numpy as np

from spacetimer.apps import opt, shot
from spacetimer.apps.scene import ease, T

IDENTITY = [np.eye(4)] * T


def _time(s, mode: str) -> list[float]:
    """Time maps shared by the lens apps: normal, freeze (at --frame), freeze-then-play, slow (x0.25), freeze-resume, reverse."""
    if mode == "freeze-play":
        f = min(s.key, s.n - 1)
        return [float(f) if t <= 40 else f + (s.n - 1 - f) * (t - 40) / 40 for t in range(T)]
    return {
        "normal": s.normal,
        "freeze": s.freeze,
        "slow": lambda: s.slow(0.25),
        "freeze-resume": lambda: s.freeze_resume(40),
        "reverse": s.reverse,
    }[mode]()


def zoom_out(s, o):
    z = opt(o, "zoom", 0.25)
    curve = opt(o, "curve", "exp")
    focal = {
        "exp": [z ** (t / (T - 1)) for t in range(T)],
        "ease": [1 + (z - 1) * ease(t / (T - 1)) for t in range(T)],
        "constant": [z] * T,
    }[curve]
    return [shot("zoom_out", _time(s, opt(o, "time", "normal")), IDENTITY, focal)]


def breathing_lens(s, o):
    z = opt(o, "zoom", 0.55)
    focal = [1 - (1 - z) * (1 - math.cos(4 * math.pi * t / (T - 1))) / 2 for t in range(T)]
    return [shot("breathing_lens", s.normal(), IDENTITY, focal)]


def step_zoom(s, o):
    steps = [(10, 20, 0.63), (34, 42, 0.4), (58, 68, 0.25)]
    focal = []
    for t in range(T):
        z = 1.0
        for a, b, target in steps:
            if t >= b:
                z = target
            elif t >= a:
                z = z * (target / z) ** ease((t - a) / (b - a))
                break
            else:
                break
        focal.append(z)
    return [shot("step_zoom", s.normal(), IDENTITY, focal)]


def teleport(s, o):
    z = opt(o, "zoom", 0.25)
    tau = _time(s, opt(o, "time", "normal"))
    focal = [z ** (t / (T - 1)) for t in range(T)]
    return [shot(f"teleport_{i}", tau, IDENTITY, focal, caption=c) for i, c in enumerate(o.caption)]


def any_aspect(s, o):
    return [shot("any_aspect", s.normal(), IDENTITY, [opt(o, "zoom", 0.5625)] * T)]
