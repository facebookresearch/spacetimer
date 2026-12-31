# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Video tools: stereo conversion, stabilization (locked tripod, calm cam, horizon lock), subject lock."""

from __future__ import annotations

import numpy as np

from spacetimer.apps import opt, shot
from spacetimer.apps.scene import rotate_to, T


def stereo(s, o):
    m = np.eye(4)
    m[0, 3] = opt(o, "baseline", 0.065)
    return [shot("right_eye", s.normal(), [m] * T)]


def _blend_rotations(rs: np.ndarray, w: np.ndarray) -> np.ndarray:
    u, _, vt = np.linalg.svd(np.tensordot(w, rs, 1))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    return u @ vt


def _cap(r_new: np.ndarray, r_old: np.ndarray, max_deg: float) -> np.ndarray:
    """Limits the correction r_old -> r_new to max_deg (blend toward r_old)."""
    for f in np.linspace(1.0, 0.0, 21):
        r = _blend_rotations(np.stack([r_new, r_old]), np.array([f, 1 - f]))
        if np.degrees(np.arccos(np.clip((np.trace(r_old.T @ r) - 1) / 2, -1, 1))) <= max_deg:
            return r
    return r_old


def stabilize(s, o):
    mode = opt(o, "mode", "lock")
    tau = s.normal()
    c = s.c2w[: s.n]
    world = []
    if mode == "lock":
        r = s.levelled(c[:, :3, 2].mean(0) / np.linalg.norm(c[:, :3, 2].mean(0)))
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = r, c[:, :3, 3].mean(0)
        world = [m] * T
    elif mode == "calm":
        sigma = opt(o, "sigma", 0.67) * o.fps
        for t in range(T):
            k = min(t, s.n - 1)
            w = np.exp(-0.5 * ((np.arange(s.n) - k) / sigma) ** 2)
            w /= w.sum()
            m = np.eye(4)
            m[:3, :3] = _cap(_blend_rotations(c[:, :3, :3], w), c[k, :3, :3], 10.0)
            m[:3, 3] = w @ c[:, :3, 3]
            world.append(m)
    elif mode == "horizon":
        for t in range(T):
            k = min(t, s.n - 1)
            m = c[k].copy()
            m[:3, :3] = _cap(s.levelled(c[k, :3, 2]), c[k, :3, :3], 20.0)
            world.append(m)
    else:
        raise SystemExit(f"unknown --mode {mode} (lock, calm, horizon)")
    return [shot(f"stabilize_{mode}", tau, s.world_locked(tau, world))]


def subject_lock(s, o):
    tau = s.normal()
    target = s.subject(s.key)
    rel = []
    for t in range(T):
        m = np.eye(4)
        m[:3, :3] = rotate_to(target, s.subject(tau[t]))
        rel.append(m)
    return [shot("subject_lock", tau, rel)]
