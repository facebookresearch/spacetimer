# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Cinematic shots from one take: second operators, close-ups, drone moves, multi-angle edits, split screens."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from spacetimer.apps import opt, shot
from spacetimer.apps.scene import ease, rotate_to, T
from spacetimer.builder.requests import orbit


def _aim(s, m: np.ndarray, tau: float, centre_weight: float) -> np.ndarray:
    """Rotates camera ``m`` about its center so the subject drifts from its input position toward the frame center."""
    p = s.subject(tau)
    fx, fy, cx, cy = s.K[0, 0], s.K[1, 1], s.K[0, 2], s.K[1, 2]
    u, v = fx * p[0] / p[2] + cx, fy * p[1] / p[2] + cy
    u, v = u + centre_weight * (s.size[0] / 2 - u), v + centre_weight * (s.size[1] / 2 - v)
    want = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
    out = m.copy()
    out[:3, :3] = m[:3, :3] @ rotate_to(want, m[:3, :3].T @ (p - m[:3, 3]))
    return out


def side(s, o, tau):
    a = opt(o, "angle", 30.0)
    return shot("side_view", tau, s.orbit(tau, [a] * T, elev=3.0))


def high(s, o, tau):
    el = opt(o, "elevation", 30.0)
    return shot("high_view", tau, s.orbit(tau, [0.0] * T, elev=el), [0.85] * T)


def side_view(s, o):
    return [side(s, o, s.normal())]


def high_view(s, o):
    return [high(s, o, s.normal())]


def close_up(s, o):
    tau = s.normal()
    rel, focal = [], []
    for t in range(T):
        a = ease(t / (T - 1))
        rel.append(_aim(s, orbit(10.0 * a, 3.0 * a, 0.5 * a, s.subject(tau[t])), tau[t], a))
        focal.append(1 + 0.5 * a)
    return [shot("close_up", tau, rel, focal)]


def dolly_out(s, o):
    z = float(s.subject(s.key)[2])
    rel = []
    for t in range(T):
        x = t / (T - 1)
        e = (x * x / 0.3 if x < 0.15 else x - 0.075) / 0.925
        m = np.eye(4)
        m[2, 3], m[1, 3] = -2.5 * z * e, -0.2 * z * e
        rel.append(m)
    return [shot("dolly_out", s.normal(), rel)]


def drone_pullback(s, o):
    tau = s.normal()
    z = float(np.linalg.norm(s.subject(0)))
    rel, focal = [], []
    for t in range(T):
        a = ease(t / (T - 1))
        m = np.eye(4)
        m[:3, 3] = [0.0, -3.0 * z * a, -1.0 * z * a]
        rel.append(_aim(s, m, tau[t], a))
        focal.append(1 - 0.5 * a)
    return [shot("drone_pullback", tau, rel, focal)]


def multi_angle(s, o):
    tau = s.normal()
    shots = [shot("wide", tau, [np.eye(4)] * T, [0.6] * T), side(s, o, tau), high(s, o, tau)]
    if o.x4 or o.interpolate:
        rep = s.slow(0.25)
        shots.append(shot("replay", rep, s.orbit(rep, [30.0 * t / (T - 1) for t in range(T)], elev=4.0)))
    return shots


def split_screen(s, o):
    tau = s.normal()
    return [side(s, o, tau), high(s, o, tau)]


def _lerp_pose(a: Mapping[str, float], b: Mapping[str, float], w: float, key: str, default: float = 0.0) -> float:
    return (1 - w) * a.get(key, default) + w * b.get(key, default)


def hype_cam(s, o):
    poses = [
        {},
        {"phi": 45, "zoom": 0.85},
        {"phi": -22, "d": 0.1, "zoom": 0.8},
        {"theta": -55, "phi": 3},
        {"theta": 55, "phi": 3},
        {"d": 0.5, "zoom": 1.1, "theta": 10},
    ]
    times = [(0, 8), (12, 23), (27, 37), (41, 52), (57, 66), (71, 80)]
    tau = s.normal()
    rel, focal = [], []
    for t in range(T):
        k = max(i for i, (a, _) in enumerate(times) if t >= a)
        k2, w = (
            (k, 0.0)
            if t <= times[k][1] or k + 1 == len(times)
            else (k + 1, ease((t - times[k][1]) / (times[k + 1][0] - times[k][1])))
        )
        pa, pb = poses[k], poses[k2]
        rel.append(
            orbit(
                _lerp_pose(pa, pb, w, "theta"),
                _lerp_pose(pa, pb, w, "phi"),
                _lerp_pose(pa, pb, w, "d"),
                s.subject(tau[t]),
            )
        )
        focal.append(_lerp_pose(pa, pb, w, "zoom", 1.0))
    return [shot("hype_cam", tau, rel, focal)]


def look_behind(s, o):
    return [shot("look_behind", s.normal(), [orbit(180.0 * t / (T - 1), 0.0, 0.0, np.zeros(3)) for t in range(T)])]
