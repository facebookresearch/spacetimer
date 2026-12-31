# Copyright (c) Meta Platforms, Inc. and affiliates.

"""What the apps know about a clip: its geometry, the subject, time maps and camera paths.

Cameras are OpenCV c2w matrices relative to the source camera at ``tau(t)``, the form the request builder takes as
``relative_c2w``. Distances are in meters (the geometry's metric scale).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from spacetimer.builder.requests import orbit
from spacetimer.builder.tokens import interp_pose

T = 81  # output frames


def smooth(x: float) -> float:
    """Smoothstep on [0, 1]."""
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def ease(x: float) -> float:
    """Smootherstep on [0, 1]."""
    x = min(1.0, max(0.0, x))
    return 6 * x**5 - 15 * x**4 + 10 * x**3


def ramp(a: float, b: float, curve: Callable[[float], float] = lambda x: x) -> list[float]:
    """``a`` -> ``b`` over the output frames (linear by default)."""
    return [a + (b - a) * curve(t / (T - 1)) for t in range(T)]


def look_at(c: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Camera at ``c`` looking at ``p``, image up kept near -y."""
    z = (p - c) / np.linalg.norm(p - c)
    x = np.cross([0.0, 1.0, 0.0], z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    m = np.eye(4)
    m[:3, :3] = np.stack([x, np.cross(z, x), z], 1)
    m[:3, 3] = c
    return m


def rotate_to(d0: np.ndarray, d1: np.ndarray) -> np.ndarray:
    """Smallest rotation taking direction ``d0`` to ``d1``."""
    d0, d1 = d0 / np.linalg.norm(d0), d1 / np.linalg.norm(d1)
    v, c = np.cross(d0, d1), float(d0 @ d1)
    s = float(np.linalg.norm(v))
    if s < 1e-9:
        return np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]) / s
    return np.eye(3) + s * k + (1 - c) * k @ k


class Scene:
    """Geometry of the prepared 81-frame clip plus the subject.

    The subject is the mask's centroid at its median depth in every frame (``mask``: ``[T, H, W]`` bool), or one point
    fixed in the world: ``pivot`` (meters, source camera of frame ``key``) or the pixel ``point`` (0-1 coordinates) of
    frame ``key`` at its depth.
    """

    def __init__(
        self,
        geometry: dict[str, np.ndarray],
        hw: tuple[int, int],
        real_frames: int,
        key: int,
        point: tuple[float, float] = (0.5, 0.5),
        pivot: Sequence[float] | None = None,
        mask: np.ndarray | None = None,
    ):
        self.depth = geometry["depth"].astype(np.float32)
        self.K = np.asarray(geometry["K"], np.float64)
        self.c2w = np.asarray(geometry["c2w"], np.float64)
        self.n = min(real_frames, T)  # real source frames; later frames hold the last one
        self.key = max(0, min(key, self.n - 1))
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        self.size = (hw[1], hw[0])  # source width, height in pixels
        if mask is not None:
            self.subject_cam = np.stack([self._mask_point(mask, k) for k in range(T)])
        else:
            if pivot is None:
                u, v = point[0] * self.size[0], point[1] * self.size[1]
                z = self._depth_near(self.key, u, v)
                pivot = (z * (u - cx) / fx, z * (v - cy) / fy, z)
            fixed = np.asarray(pivot, np.float64)
            world = self.c2w[self.key] @ np.r_[fixed, 1.0]
            self.subject_cam = np.stack(
                [fixed if k == self.key else (np.linalg.inv(self.c2w[k]) @ world)[:3] for k in range(T)]
            )

    def _depth_near(self, k: int, u: float, v: float, box: float = 0.05) -> float:
        d = self.depth[k]
        h, w = d.shape
        i, j = int(v / self.size[1] * h), int(u / self.size[0] * w)
        r = max(1, int(box * h))
        patch = d[max(0, i - r) : i + r + 1, max(0, j - r) : j + r + 1]
        patch = patch[patch > 0]
        if not len(patch):
            raise ValueError("no depth at the subject point: pick another --point")
        return float(np.median(patch))

    def _mask_point(self, mask: np.ndarray, k: int) -> np.ndarray:
        m, near = mask[min(k, len(mask) - 1)], k
        if not m.any():  # the subject stays where the nearest masked frame saw it
            if not mask.any():
                raise ValueError("mask is empty in every frame")
            near = min(range(len(mask)), key=lambda j: abs(j - k) if mask[j].any() else 1 << 30)
            m = mask[near]
        ys, xs = np.nonzero(m)
        sy, sx = self.depth.shape[1] / m.shape[0], self.depth.shape[2] / m.shape[1]
        d = self.depth[near][(ys * sy).astype(int), (xs * sx).astype(int)]
        d = d[d > 0]
        if not len(d):
            raise ValueError("no depth in the masked subject region: check --mask")
        u, v = xs.mean() * self.size[0] / m.shape[1], ys.mean() * self.size[1] / m.shape[0]
        z = float(np.median(d))
        fx, fy, cx, cy = self.K[0, 0], self.K[1, 1], self.K[0, 2], self.K[1, 2]
        point = np.array([z * (u - cx) / fx, z * (v - cy) / fy, z])
        return point if near == k else (np.linalg.inv(self.c2w[k]) @ self.c2w[near] @ np.r_[point, 1.0])[:3]

    # ------------------------------------------------------------------ time maps (source frame per output frame)
    def clamp(self, x: float) -> float:
        return float(min(max(x, 0.0), self.n - 1))

    def normal(self) -> list[float]:
        return [self.clamp(t) for t in range(T)]

    def freeze(self, at: int | None = None) -> list[float]:
        return [float(self.key if at is None else at)] * T

    def slow(self, factor: float) -> list[float]:
        """``factor`` x speed centered on the key frame."""
        a = min(max(self.key - factor * (T - 1) / 2, 0.0), max(0.0, self.n - 1 - factor * (T - 1)))
        return [self.clamp(a + factor * t) for t in range(T)]

    def reverse(self) -> list[float]:
        return [(self.n - 1) * (1 - t / (T - 1)) for t in range(T)]

    def ping_pong(self) -> list[float]:
        a = min(max(self.key - 20, 0), max(0, self.n - 41))
        return [self.clamp(a + min(t, T - 1 - t)) for t in range(T)]

    def freeze_resume(self, hold: int = 20) -> list[float]:
        f, d = self.key, max(hold, (T - 1) - (self.n - 1))
        return [self.clamp(t if t <= f else (f if t <= f + d else t - d)) for t in range(T)]

    def ramp_freeze(self) -> tuple[list[float], int]:
        """x2 up to 8 frames before the key frame, x0.25 into it, then frozen; returns (tau, first frozen output frame)."""
        f = max(self.key, 8)
        a = f - 8
        ta = a // 2
        tb = ta + 4 * (f - a)
        return [2.0 * t if t <= ta else (a + 0.25 * (t - ta) if t <= tb else float(f)) for t in range(T)], tb

    # ------------------------------------------------------------------ subject and cameras
    def subject(self, tau: float) -> np.ndarray:
        """Subject point in the source camera at ``tau``."""
        a = int(math.floor(tau))
        w = tau - a
        return (1 - w) * self.subject_cam[a] + w * self.subject_cam[min(T - 1, a + 1)]

    def source_cam(self, tau: float) -> np.ndarray:
        return interp_pose(self.c2w, tau)

    def orbit(
        self, tau: list[float], yaw: list[float], elev: float | list[float] = 0.0, dolly: float | list[float] = 0.0
    ) -> list[np.ndarray]:
        """Yaw, then elevation about the subject at ``tau(t)``, then a dolly toward it (fraction of its distance)."""
        el = elev if isinstance(elev, list) else [elev] * T
        do = dolly if isinstance(dolly, list) else [dolly] * T
        return [orbit(yaw[t], el[t], do[t], self.subject(tau[t])) for t in range(T)]

    def world_locked(self, tau: list[float], world: list[np.ndarray]) -> list[np.ndarray]:
        """Given world cameras, relative to the source camera at ``tau(t)``."""
        return [np.linalg.inv(self.source_cam(tau[t])) @ world[t] for t in range(T)]

    def gravity(self) -> np.ndarray:
        """World 'down' from the cameras' right axes (they stay roughly horizontal), sign from the mean camera down."""
        r = self.c2w[: self.n, :3, :3]
        up = r[:, :, 1].mean(0)
        up /= np.linalg.norm(up)
        x = r[:, :, 0]
        g = np.linalg.eigh((x[:, :, None] * x[:, None, :]).mean(0) + 0.05 * (np.eye(3) - np.outer(up, up)))[1][:, 0]
        return g * np.sign(g @ up)

    def levelled(self, forward: np.ndarray) -> np.ndarray:
        """Rotation looking along ``forward`` with no roll."""
        g = self.gravity()
        x = np.cross(g, forward)
        x /= np.linalg.norm(x)
        return np.stack([x, np.cross(forward, x), forward], 1)
