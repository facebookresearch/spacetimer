# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Spacetimer requests on top of the Cosmos 3 inference CLI.

A request names an anchor video (the source content intended at each output frame), the source video and the
anchor tokens' target-view positions (``token_positions.npy``). See README.md for the format.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from cosmos_framework.data.generator.action.json_formatter import ActionPromptJsonFormatter
from cosmos_framework.data.generator.action.transforms import find_closest_target_size, VideoResize
from cosmos_framework.data.generator.sequence_packing import SequencePlan
from cosmos_framework.inference.args import OmniSampleArgs, OmniSampleOverrides, OmniSetupArgs, OmniSetupOverrides
from cosmos_framework.inference.common.args import (
    download_file,
    ResolvedFilePath,
    ResolvedFilePathOrUrl,
    SampleArgs,
    SampleOverrides,
)
from cosmos_framework.inference.structured_caption import caption_json_to_prompt
from cosmos_framework.inference.vision import read_media_frames
from cosmos_framework.scripts.inference import InferenceArgs as CosmosInferenceArgs
from typing_extensions import override

from spacetimer.builder.requests import ASPECTS
from spacetimer.builder.tokens import CANVASES

# What the loaded model was trained on; spacetimer-infer sets these from the model preset.
SUPPORTED_FRAMES_FPS: tuple[tuple[int, int], ...] = ((81, 24), (81, 15))
SUPPORTED_SOURCE_FRAMES_FPS: tuple[tuple[int, int], ...] = ((81, 24), (81, 15))
SUPPORTED_RESOLUTIONS: tuple[str, ...] = ("480",)
ASPECT_CHANGES: tuple[tuple[str, str], ...] = ()  # source -> output aspect


def _parse_prompt(prompt: str) -> dict[str, Any]:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        keys = [key for key, _ in pairs]
        if len(keys) != len(set(keys)):
            raise ValueError("prompt JSON has duplicate keys")
        return dict(pairs)

    def no_constants(name: str) -> None:
        raise ValueError(f"prompt JSON has the non-standard constant {name}")

    caption = json.loads(prompt, object_pairs_hook=no_duplicates, parse_constant=no_constants)
    if not isinstance(caption, dict) or not str(caption.get("temporal_caption", "")).strip():
        raise ValueError('prompt must be a JSON object with a non-empty "temporal_caption"')
    return caption


class _CaptionFormatter(ActionPromptJsonFormatter):
    """Writes the target's resolution and aspect ratio into the structured caption."""

    def __call__(self, data_dict: dict) -> dict:
        caption = _parse_prompt(data_dict[self.caption_key])
        height, width = self._get_resolution(data_dict)
        caption["resolution"] = {"H": height, "W": width}
        caption["aspect_ratio"] = self._get_aspect_ratio(width, height)
        data_dict[self.caption_key] = caption_json_to_prompt(caption)
        return data_dict


def _resize(video: torch.Tensor, resolution: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Each item keeps its own aspect: the tier's closest canvas, as in training."""
    item: dict[str, Any] = {"video": video}
    VideoResize(pad_keys=["video"], keep_aspect_ratio=True)(item, resolution)
    return item["video"], item["image_size"]


def load_sample_data(
    *,
    anchor_path: Path,
    source_path: Path,
    token_positions_path: Path,
    prompt: str,
    num_frames: int,
    source_num_frames: int,
    fps: int,
    resolution: str,
    target_size: tuple[int, int],
    device: str | int,
) -> dict[str, Any]:
    """Batch of ``[anchor, source, target]`` with the anchor's target-view token positions."""
    anchor, anchor_fps = read_media_frames(anchor_path, num_frames)
    source, source_fps = read_media_frames(source_path, source_num_frames)
    for name, video, observed, n in (
        ("anchor", anchor, anchor_fps, num_frames),
        ("source", source, source_fps, source_num_frames),
    ):
        if not math.isclose(observed, fps, abs_tol=1e-6) or video.shape[1] != n:
            raise ValueError(f"{name} must have {n} frames at {fps} fps, got {video.shape[1]} at {observed:g}")
    if anchor.shape[-2:] != source.shape[-2:]:
        raise ValueError(f"anchor {tuple(anchor.shape)} and source {tuple(source.shape)} must share a frame size")
    height, width = anchor.shape[-2:]
    target = torch.zeros_like(anchor)
    canvas = find_closest_target_size(height, width, resolution)
    aspects = dict(zip(CANVASES[int(resolution)], ASPECTS, strict=True))
    if canvas != target_size and (aspects[canvas], aspects[tuple(target_size)]) not in ASPECT_CHANGES:
        raise ValueError(
            f"this model is not trained to change the aspect from {aspects[canvas]} to {aspects[tuple(target_size)]}"
        )
    if canvas != target_size:
        target = anchor.new_zeros(3, num_frames, target_size[1], target_size[0])
    videos, image_sizes = zip(*(_resize(video, resolution) for video in (anchor, source, target)), strict=True)
    caption = _CaptionFormatter(caption_key="ai_caption")(
        {"ai_caption": prompt, "video": videos[-1], "image_size": image_sizes[-1]}
    )["ai_caption"]
    positions = torch.from_numpy(np.load(token_positions_path, allow_pickle=False)).float()
    return {
        # Normalized on the device exactly as Cosmos normalizes uint8 video; Cosmos's multi-item path takes float items.
        "video": [[video.to(device=device, dtype=torch.float32) / 127.5 - 1.0 for video in videos]],
        "mode": ["image2video"],
        "prompt": [caption],
        "ai_caption": [caption],
        "conditioning_fps": [torch.tensor(fps, dtype=torch.long)],
        "image_size": [size.unsqueeze(0).to(device=device) for size in image_sizes],
        "sequence_plan": [
            SequencePlan(
                has_text=True, has_vision=True, condition_frame_indexes_vision=[], reset_vision_mrope_per_item=True
            )
        ],
        "token_positions": [positions.unsqueeze(0)],
    }


class SpacetimerSampleArgs(OmniSampleArgs):
    anchor_vision_path: ResolvedFilePath
    source_vision_path: ResolvedFilePath
    token_positions_path: ResolvedFilePath
    source_num_frames: int

    @override
    def get_data(self, *, device: str | int = "cpu") -> dict[str, Any]:
        return load_sample_data(
            anchor_path=self.anchor_vision_path,
            source_path=self.source_vision_path,
            token_positions_path=self.token_positions_path,
            prompt=self.prompt,
            num_frames=self.num_frames,
            source_num_frames=self.source_num_frames,
            fps=self.fps,
            resolution=str(self.resolution),
            target_size=self.vision_size,
            device=device,
        )


class SpacetimerSampleOverrides(OmniSampleOverrides):
    anchor_vision_path: ResolvedFilePathOrUrl | None = None
    source_vision_path: ResolvedFilePathOrUrl | None = None
    token_positions_path: ResolvedFilePathOrUrl | None = None
    source_num_frames: int | None = None  # default: num_frames

    @override
    def download(self, output_dir: Path) -> None:
        super().download(output_dir)
        for field in ("anchor_vision_path", "source_vision_path", "token_positions_path"):
            if getattr(self, field) is not None:
                setattr(self, field, download_file(getattr(self, field), output_dir, field.removesuffix("_path")))

    @override
    def build_sample(self, *, model_config: Any) -> SpacetimerSampleArgs:
        if None in (self.anchor_vision_path, self.source_vision_path, self.token_positions_path):
            raise ValueError("a request needs anchor_vision_path, source_vision_path and token_positions_path")
        sample = super().build_sample(model_config=model_config)
        if (sample.num_frames, sample.fps) not in SUPPORTED_FRAMES_FPS:
            raise ValueError(f"(num_frames, fps)=({sample.num_frames}, {sample.fps}) not in {SUPPORTED_FRAMES_FPS}")
        source_num_frames = self.source_num_frames or sample.num_frames
        if (source_num_frames, sample.fps) not in SUPPORTED_SOURCE_FRAMES_FPS:
            raise ValueError(
                f"(source_num_frames, fps)=({source_num_frames}, {sample.fps}) not in {SUPPORTED_SOURCE_FRAMES_FPS}"
            )
        if str(sample.resolution) not in SUPPORTED_RESOLUTIONS:
            raise ValueError(f"resolution {sample.resolution} not in {SUPPORTED_RESOLUTIONS}")
        if sample.condition_frame_indexes_vision or sample.num_outputs != 1:
            raise ValueError("Spacetimer generates one whole video per request")
        return SpacetimerSampleArgs.model_validate(
            sample.model_dump()
            | {
                "anchor_vision_path": self.anchor_vision_path,
                "source_vision_path": self.source_vision_path,
                "token_positions_path": self.token_positions_path,
                "source_num_frames": source_num_frames,
            }
        )


class SpacetimerSetupArgs(OmniSetupArgs):
    # pyrefly: ignore[bad-override]
    sample_overrides: SpacetimerSampleOverrides

    @override
    @classmethod
    def get_sample_overrides_cls(cls) -> type[SampleOverrides]:
        return SpacetimerSampleOverrides

    @override
    @classmethod
    def get_sample_args_cls(cls) -> type[SampleArgs]:
        return SpacetimerSampleArgs


class SpacetimerSetupOverrides(OmniSetupOverrides):
    # pyrefly: ignore[bad-override]
    sample_overrides: SpacetimerSampleOverrides = SpacetimerSampleOverrides()

    @override
    def build_setup(
        self, world_size: int | None = None, local_world_size: int | None = None, device_memory_bytes: int | None = None
    ) -> SpacetimerSetupArgs:
        # OmniSetupOverrides.build_setup with the Spacetimer setup class.
        self._build_setup()
        self._build_checkpoint(checkpoints=self.CHECKPOINTS)
        self._build_parallelism(
            world_size=world_size, local_world_size=local_world_size, device_memory_bytes=device_memory_bytes
        )
        return self._build(SpacetimerSetupArgs)


class InferenceArgs(CosmosInferenceArgs):
    # pyrefly: ignore[bad-override]
    setup: SpacetimerSetupOverrides = SpacetimerSetupOverrides.model_construct()
