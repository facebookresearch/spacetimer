# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Assemble a loadable checkpoint: the public Cosmos 3 base at a pinned revision plus the Spacetimer weights.

The Spacetimer weights hold only the tensors fine-tuning added or changed. The assembled directory is a
diffusers-style Cosmos 3 checkpoint (symlinks into the Hugging Face cache) whose index points those tensors
at the Spacetimer files, so the stock Cosmos 3 loader reads it.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

import yaml
from cosmos_framework.inference.model import _diffusers_to_net_key
from huggingface_hub import hf_hub_download, snapshot_download


@dataclass(frozen=True)
class Preset:
    base: tuple[str, str]  # Cosmos 3 repository, pinned revision
    tokenizer: tuple[str, str]  # Qwen3-VL repository the text tokenizer comes from, pinned revision
    weights: tuple[str, str | None]  # Spacetimer repository, revision (None: latest)
    gpus: int
    config: str  # spacetimer/configs/<config>.yaml
    # What the model was trained on: output and source (num_frames, fps), resolution tiers, source -> output aspects.
    frames_fps: tuple[tuple[int, int], ...] = ((81, 24), (81, 15))
    source_frames_fps: tuple[tuple[int, int], ...] = ((81, 24), (81, 15))
    resolutions: tuple[str, ...] = ("480",)
    aspect_changes: tuple[tuple[str, str], ...] = ()
    timestep_modulation: bool = True  # False: trained without it (plain Cosmos 3 network)


ASPECTS = ("1,1", "4,3", "3,4", "16,9", "9,16")
VAE = ("Wan-AI/Wan2.2-TI2V-5B", "921dbaf3f1674a56f47e83fb80a34bac8a8f203e", "Wan2.2_VAE.pth")
NANO = Preset(
    base=("nvidia/Cosmos3-Nano", "45666784803b3a7ad577e0def405f9afcc3bddb2"),
    tokenizer=("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"),
    weights=("", None),
    gpus=1,
    config="nano",
)
SUPER = Preset(
    base=("nvidia/Cosmos3-Super", "73d5746645961a0ec9607123a003bd9c1f8a0282"),
    tokenizer=("Qwen/Qwen3-VL-32B-Instruct", "0cfaf48183f594c314753d30a4c4974bc75f3ccb"),
    weights=("", None),
    gpus=8,
    config="super",
)
ANY = dict(  # trained on every frame count, both tiers and every aspect change
    frames_fps=((41, 15), (41, 24), (81, 15), (81, 24), (121, 24), (161, 24)),
    source_frames_fps=((41, 15), (41, 24), (81, 15), (81, 24), (121, 24), (161, 24)),
    resolutions=("480", "720"),
    aspect_changes=tuple((a, b) for a in ASPECTS for b in ASPECTS if a != b),
)
# --model name -> released model and its Hugging Face repository.
PRESETS = {
    "nano": replace(
        NANO,
        weights=("facebook/spacetimer-nano", None),
        timestep_modulation=False,
        aspect_changes=ANY["aspect_changes"],
    ),
    "super": replace(
        SUPER, weights=("facebook/spacetimer", None), timestep_modulation=False, aspect_changes=ANY["aspect_changes"]
    ),
}
TOKENIZER_FILES = ["*.json", "merges.txt", "vocab.json"]


def _index(path: Path) -> dict[str, str]:
    return json.loads(path.read_text())["weight_map"]


def prepare(
    model: str, cache_dir: Path, weights_dir: Path | None = None, base_dir: Path | None = None
) -> tuple[Path, Path]:
    """Return ``(checkpoint_dir, config_file)`` for ``model`` ("nano" or "super").

    ``weights_dir`` / ``base_dir``: local copies of the Spacetimer weights / the pinned Cosmos 3 repository.
    """
    preset = PRESETS[model]
    if base_dir is None:
        base_dir = Path(
            snapshot_download(preset.base[0], revision=preset.base[1], allow_patterns=["transformer/*", "*.json"])
        )
    base = base_dir.resolve()
    if weights_dir is None:
        weights_dir = Path(snapshot_download(preset.weights[0], revision=preset.weights[1]))
    weights_dir = weights_dir.resolve()
    tokenizer = snapshot_download(preset.tokenizer[0], revision=preset.tokenizer[1], allow_patterns=TOKENIZER_FILES)
    vae = hf_hub_download(VAE[0], VAE[2], revision=VAE[1])

    overlay = _index(weights_dir / "model.safetensors.index.json")
    weight_map = {
        key: path
        for key, path in _index(base / "model.safetensors.index.json").items()
        if path.startswith("transformer/") and _diffusers_to_net_key(key, path) not in overlay
    }
    weight_map |= {key: f"transformer/spacetimer-{path}" for key, path in overlay.items()}
    links = {path: base / path for path in weight_map.values() if not path.startswith("transformer/spacetimer-")}
    links["config.json"] = base / "config.json"  # marks a Hugging Face checkpoint; the model config is config.yaml
    links |= {f"transformer/spacetimer-{path}": weights_dir / path for path in set(overlay.values())}

    config = yaml.safe_load((Path(__file__).parent / "configs" / f"{preset.config}.yaml").read_text())
    if not preset.timestep_modulation:
        config["model"]["_target_"] = "spacetimer.model.SpacetimerPositionsModel"
    model_config = config["model"]["config"]
    model_config["tokenizer"]["vae_path"] = vae
    model_config["tokenizer"]["encode_exact_durations"] = sorted(
        {n for n, _ in preset.frames_fps + preset.source_frames_fps}
    )
    model_config["vlm_config"]["tokenizer"]["pretrained_model_name"] = tokenizer

    key = hashlib.sha256(json.dumps([weight_map, sorted(map(str, links.values())), config]).encode()).hexdigest()[:16]
    out = cache_dir / f"spacetimer-{model}-{key}"
    if not out.exists():
        with tempfile.TemporaryDirectory(dir=cache_dir, prefix=f".tmp_{key}_") as tmp:
            build = Path(tmp) / out.name
            (build / "transformer").mkdir(parents=True)
            for name, target in links.items():
                (build / name).symlink_to(target.resolve())
            (build / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}, indent=1))
            (build / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
            try:
                os.replace(build, out)
            except OSError:
                if not out.exists():  # else another rank assembled the same directory first
                    raise
    return out, out / "config.yaml"
