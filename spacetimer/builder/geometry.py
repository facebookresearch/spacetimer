# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Per-frame geometry of a clip: one VGGT-Omega reconstruction gives depth, cameras and intrinsics; MapAnything metric
depth of a few frames (given those intrinsics) sets only the scale, the median ratio to VGGT-Omega's depth.

Writes an npz with ``depth`` float16 ``[T, H, W]`` (meters, 0 = invalid), ``K`` 3x3 (median intrinsics, source pixels),
``c2w`` ``[T, 4, 4]`` (OpenCV, frame 0 = identity) and ``scale``. Needs a GPU (81 frames peak at about 17 GiB).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from PIL import Image

VGGT_OMEGA = ("facebook/VGGT-Omega", "1041e80fc0e911235d3426b0a3d9a81075111a53", "vggt_omega_1b_512.pt")
MAPANYTHING = ("facebook/map-anything-apache", "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a")


def _download_vggt_omega() -> str:
    try:
        return hf_hub_download(VGGT_OMEGA[0], VGGT_OMEGA[2], revision=VGGT_OMEGA[1])
    except HfHubHTTPError as exc:
        refused = exc.__cause__ if isinstance(exc, LocalEntryNotFoundError) else exc
        if getattr(getattr(refused, "response", None), "status_code", None) not in (401, 403):
            raise
        raise SystemExit(
            f"{VGGT_OMEGA[0]} is a gated model. Request access at https://huggingface.co/{VGGT_OMEGA[0]}\n"
            "(manual approval) and run: hf auth login"
        ) from None


def load_vggt_omega(device: str, checkpoint: str | None = None) -> torch.nn.Module:
    from vggt_omega.models import VGGTOmega

    # TF32 matmuls, as MapAnything enables at import: identical cameras with or without --metric-scale.
    torch.backends.cuda.matmul.allow_tf32 = True
    model = VGGTOmega(enable_depth=True, enable_alignment=False)
    state = torch.load(checkpoint or _download_vggt_omega(), map_location="cpu")
    model.load_state_dict(state.get("model", state), strict=True)
    return model.to(device).eval()


def load_mapanything(device: str, path: str | None = None) -> torch.nn.Module:
    from mapanything.models import MapAnything

    model = (
        MapAnything.from_pretrained(path)
        if path
        else MapAnything.from_pretrained(MAPANYTHING[0], revision=MAPANYTHING[1])
    )
    return model.to(device).eval()


def vggt_omega_video(model: torch.nn.Module, frames: np.ndarray) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Joint reconstruction of ``[V, H, W, 3]`` uint8 frames: depth ``[V, H, W]``, c2w ``[V, 4, 4]`` (frame 0 =
    identity) and intrinsics ``[V, 4]`` (fx, fy, cx, cy), in model pixels and units."""
    from vggt_omega.utils.geometry import closed_form_inverse_se3
    from vggt_omega.utils.pose_enc import encoding_to_camera

    v, h, w = frames.shape[:3]
    device = next(model.parameters()).device
    x = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).float() / 255
    with torch.inference_mode():
        pred = model(x)
    extrinsics, intrinsics = encoding_to_camera(pred["pose_enc"], (h, w))
    c2w = closed_form_inverse_se3(extrinsics.reshape(v, 3, 4).float())
    k = intrinsics.reshape(v, 3, 3)
    fx_fy_cx_cy = torch.stack([k[:, 0, 0], k[:, 1, 1], k[:, 0, 2], k[:, 1, 2]], 1)
    return pred["depth"].reshape(v, h, w).float(), c2w.double().cpu().numpy(), fx_fy_cx_cy.double().cpu().numpy()


def mapanything_depth(model: Any, frames: Sequence[np.ndarray], intrinsics: Sequence[Sequence[float]]) -> torch.Tensor:
    """Metric z-depth ``[N, H, W]`` of independent ``[H, W, 3]`` views, bilinear to the frame size."""
    from mapanything.utils.image import preprocess_inputs

    views = preprocess_inputs(
        [
            {
                "img": Image.fromarray(f),
                "intrinsics": np.array([[k[0], 0, k[2]], [0, k[1], k[3]], [0, 0, 1]], np.float32),
            }
            for f, k in zip(frames, intrinsics, strict=True)
        ],
        resize_mode="fixed_mapping",
        norm_type="dinov2",
        patch_size=14,
        resolution_set=518,
        verbose=False,
    )
    img = torch.cat([v["img"] for v in views]).half().float()
    view = {
        "img": img,
        "intrinsics": torch.cat([v["intrinsics"] for v in views]).float(),
        "data_norm_type": views[0]["data_norm_type"],
        "true_shape": np.asarray([[img.shape[-1], img.shape[-2]]] * len(frames), np.int32),
        "idx": list(range(len(frames))),
        "instance": [str(i) for i in range(len(frames))],
    }
    with torch.no_grad():
        pred = model.infer([view], memory_efficient_inference=False, use_amp=True, amp_dtype="bf16", mask_edges=False)[
            0
        ]
        depth = pred["depth_z"].float()[..., 0][:, None]
        return F.interpolate(depth, size=frames[0].shape[:2], mode="bilinear", align_corners=False)[:, 0]


def geometry(
    frames: np.ndarray,
    vggt: torch.nn.Module,
    mapanything: torch.nn.Module | None,
    metric_frames: int = 9,
    metric_scale: float | None = None,
) -> dict[str, np.ndarray]:
    """Depth, ``K``, c2w and scale of ``[T, H, W, 3]`` uint8 frames. The metric scale is the median MapAnything /
    VGGT-Omega depth ratio over ``metric_frames`` frames, or ``metric_scale`` when given."""
    from vggt_omega.utils.load_fn import _balanced_target_shape

    t, h, w = frames.shape[:3]
    th, tw = _balanced_target_shape(h / w, 512, 16)
    small = np.stack([np.asarray(Image.fromarray(f).resize((tw, th), Image.Resampling.BICUBIC)) for f in frames])
    depth, c2w, k = vggt_omega_video(vggt, small)
    depth = F.interpolate(depth[:, None], size=(h, w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
    depth = np.where(np.isfinite(depth) & (depth > 1e-4), depth, 0.0)
    k = k * [w / tw, h / th, w / tw, h / th]
    scale = metric_scale
    if scale is None:
        if mapanything is None:
            raise ValueError("mapanything model is required when metric_scale is None")
        picks = np.linspace(0, t - 1, min(metric_frames, t)).round().astype(int)
        metric = mapanything_depth(mapanything, [frames[i] for i in picks], [tuple(k[i]) for i in picks]).cpu().numpy()
        ok = (metric > 1e-3) & (depth[picks] > 0)
        if not ok.any():
            raise ValueError("no pixel has both VGGT-Omega and MapAnything depth")
        scale = float(np.median(metric[ok] / depth[picks][ok]))
    c2w[:, :3, 3] *= scale
    fx, fy, cx, cy = np.median(k, 0)
    return {
        "depth": (depth * scale).astype(np.float16),
        "K": np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]),
        "c2w": c2w,
        "scale": np.array(scale),
    }
