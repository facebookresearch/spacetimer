# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Camera and time together: bullet time, freezes, slow motion, reversal, arcs, rises and lift-offs."""

from __future__ import annotations

import math

import numpy as np

from spacetimer.apps import opt, shot
from spacetimer.apps.scene import ease, look_at, ramp, smooth, T


def _curve(o):
    return ease if opt(o, "curve", "linear") == "ease" else (lambda x: x)


def bullet_time(s, o):
    a = opt(o, "angle", 45.0)
    tau = s.freeze()
    return [shot("bullet_time", tau, s.orbit(tau, ramp(-a, a, _curve(o)), elev=opt(o, "elevation", 4.0)))]


def orbit(s, o):
    a = opt(o, "angle", 30.0)
    tau = s.normal()
    return [shot("orbit", tau, s.orbit(tau, ramp(-a, a, _curve(o)), elev=4.0))]


def freeze_resume(s, o):
    a = opt(o, "angle", 45.0)
    tau = s.freeze_resume(opt(o, "hold", 20))
    return [shot("freeze_resume", tau, s.orbit(tau, ramp(-a, a), elev=4.0))]


def ping_pong_orbit(s, o):
    a = opt(o, "angle", 45.0)
    tau = s.ping_pong()
    return [shot("ping_pong_orbit", tau, s.orbit(tau, ramp(-a, a), elev=4.0))]


def reverse_orbit(s, o):
    tau = s.reverse()
    if o.elevation:
        return [shot("reverse_crane", tau, s.orbit(tau, [0.0] * T, elev=ramp(0.0, o.elevation, smooth)))]
    return [shot("reverse_orbit", tau, s.orbit(tau, ramp(0.0, opt(o, "angle", 60.0), smooth)))]


def slow_motion(s, o):
    tau = s.slow(opt(o, "speed", 0.5))
    a = opt(o, "angle", 0.0)
    if a:
        return [shot("slow_motion_orbit", tau, s.orbit(tau, ramp(-a, a), elev=4.0))]
    return [shot("slow_motion", tau, s.world_locked(tau, [s.c2w[s.key]] * T))]


def ramp_orbit(s, o):
    tau, tb = s.ramp_freeze()
    a = opt(o, "angle", 60.0)
    e = [smooth((t - tb) / (T - 1 - tb)) if t > tb else 0.0 for t in range(T)]
    return [shot("ramp_orbit", tau, s.orbit(tau, [-a * x for x in e], elev=[4.0 * x for x in e]))]


def ramp_crane(s, o):
    tau, tb = s.ramp_freeze()
    el = opt(o, "elevation", 60.0)
    e = [smooth((t - tb) / (T - 1 - tb)) if t > tb else 0.0 for t in range(T)]
    return [shot("ramp_crane", tau, s.orbit(tau, [0.0] * T, elev=[el * x for x in e]))]


def vertical_arc(s, o):
    el = opt(o, "elevation", 60.0)
    pb = opt(o, "pull_back", 0.0)
    tau = s.freeze()
    return [shot("vertical_arc", tau, s.orbit(tau, [0.0] * T, elev=ramp(0.0, el), dolly=ramp(0.0, -pb, smooth)))]


def diagonal_arc(s, o):
    a, el = opt(o, "angle", 45.0), opt(o, "elevation", 30.0)
    tau = s.freeze()
    return [shot("diagonal_arc", tau, s.orbit(tau, ramp(-a, a), elev=ramp(0.0, el)))]


def spiral(s, o):
    a, push = opt(o, "angle", 60.0), opt(o, "push", 0.4)
    tau = s.freeze()
    return [
        shot(
            "spiral",
            tau,
            s.orbit(tau, ramp(0.0, -a, smooth), elev=ramp(0.0, 6.0, smooth), dolly=ramp(0.0, push, smooth)),
        )
    ]


def _rise_path(p: np.ndarray, h: float) -> np.ndarray:
    """Camera raised by h and pulled back 0.35 h, looking at p, tilting down at most 40°."""
    m = look_at(np.array([0.0, -h, -0.35 * h]), p)
    tilt = math.degrees(math.asin(min(1.0, m[1, 2])))
    if tilt > 40:
        f = math.tan(math.radians(40)) / math.tan(math.radians(tilt))
        m = look_at(np.array([0.0, -h * f, -0.35 * h]), p)
    return m


def rise(s, o):
    tau = s.freeze()
    p = s.subject(tau[0])
    h = opt(o, "height", 0.85 * float(p[2]))
    rel = [_rise_path(p, min(h * smooth(t / (T - 1)), 0.85 * float(p[2]))) for t in range(T)]
    return [shot("rise", tau, rel)]


def lift_off(s, o):
    mode = opt(o, "time", "freeze")
    tau = {"freeze": s.freeze, "normal": s.normal, "slow": lambda: s.slow(0.5)}[mode]()
    z = float(s.subject(s.key)[2])
    h = opt(o, "height", min(50.0, max(10.0, 2.5 * z)))
    rel, focal = [], []
    for t in range(T):
        e = smooth(min(1.0, t / (0.8 * (T - 1))))
        p = s.subject(tau[t])
        rel.append(look_at(np.array([0.0, -h * e, -0.65 * float(p[2]) * e]), p))
        focal.append(1 - 0.3 * e)
    return [shot(f"lift_off_{mode}", tau, rel, focal)]


def dolly_zoom(s, o):
    m = opt(o, "zoom", 3.6)
    f = s.key
    length = min(40, s.n - 1 - f)
    if length < 12:
        raise SystemExit("dolly-zoom needs at least 12 real frames after --frame")
    tf = T - 1 - length
    tau = [float(f) if t <= tf else float(f + t - tf) for t in range(T)]
    z = float(s.subject(f)[2])
    rel, focal = [], []
    for t in range(T):
        b = (m - 1) * z * smooth(min(t, tf) / tf)
        mm = np.eye(4)
        mm[2, 3] = -b
        rel.append(mm)
        focal.append((z + b) / z)
    return [shot("dolly_zoom", tau, rel, focal)]
