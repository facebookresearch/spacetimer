# Third-party components

These components are not part of this repository, except for the portions of cosmos-framework in
`patches/cosmos-framework.patch`: the patch modifies six files of cosmos-framework and carries modified portions of them
under OpenMDW-1.1 (`LICENSES/OpenMDW-1.1.txt`, with NVIDIA's notices in `LICENSES/cosmos-framework-NOTICE.txt`).
`install.sh`, `spacetimer-infer` and `spacetimer-build-requests` download the components from the sources below, at the
listed versions. Each license is quoted from the component's own LICENSE file, package metadata or Hugging Face model
card.

## Inference

| Component | Version / revision | Source | License (as stated by the component) |
|---|---|---|---|
| NVIDIA cosmos-framework (code) | commit `692c410583a2e1271cdc355ffe2ffe574c2ae625` | https://github.com/NVIDIA/cosmos-framework | LICENSE: "Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved." / "OpenMDW License Agreement, version 1.1 (OpenMDW-1.1)" |
| NVIDIA Cosmos3-Nano (base weights) | `nvidia/Cosmos3-Nano` @ `45666784803b3a7ad577e0def405f9afcc3bddb2` | https://huggingface.co/nvidia/Cosmos3-Nano | model card: `license: other`, `license_name: openmdw1.1-license`, "This model is released under the [OpenMDW1.1](https://openmdw.ai/license/1-1/)" |
| NVIDIA Cosmos3-Super (base weights) | `nvidia/Cosmos3-Super` @ `73d5746645961a0ec9607123a003bd9c1f8a0282` | https://huggingface.co/nvidia/Cosmos3-Super | model card: `license: other`, `license_name: openmdw1.1-license`, "This model is released under the [OpenMDW1.1](https://openmdw.ai/license/1-1/)" |
| Qwen3-VL-8B-Instruct (tokenizer files, Nano) | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct | model card: `license: apache-2.0` |
| Qwen3-VL-32B-Instruct (tokenizer files, Super) | `Qwen/Qwen3-VL-32B-Instruct` @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb` | https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct | model card: `license: apache-2.0` |
| Wan2.2 VAE (`Wan2.2_VAE.pth`) | `Wan-AI/Wan2.2-TI2V-5B` @ `921dbaf3f1674a56f47e83fb80a34bac8a8f203e` | https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B | model card: `license: apache-2.0` |
| PyTorch | 2.10.0+cu130 | https://download.pytorch.org/whl/cu130 | package metadata: `License: BSD-3-Clause` |
| torchvision | 0.25.0+cu130 | https://download.pytorch.org/whl/cu130 | package metadata: `License: BSD` |
| torchcodec | 0.10.0+cu130 | https://download.pytorch.org/whl/cu130 | package metadata: `License: BSD 3-Clause License` |
| Triton | 3.6.0 | https://download.pytorch.org/whl | package metadata: `Classifier: License :: OSI Approved :: MIT License` |
| FlashAttention 2 (`flash-attn`) | 2.7.4.post1+cu130.torch210 | https://github.com/nvidia-cosmos/cosmos-dependencies/releases/tag/v1.5.0 | package metadata: `Classifier: License :: OSI Approved :: BSD License` |
| FlashAttention 3 (`flash-attn-3-nv`) | 1.0.3+cu130.torch210 | https://github.com/nvidia-cosmos/cosmos-dependencies/releases/tag/v1.5.0 | package metadata: `Classifier: License :: OSI Approved :: Apache Software License` |
| NATTEN | 0.21.6.dev6+cu130.torch210.gb300 | https://github.com/nvidia-cosmos/cosmos-dependencies/releases/tag/v1.5.0 | LICENSE: "MIT License" / "Copyright (c) 2022 - 2026 Ali Hassani." |
| imageio-ffmpeg (bundles an FFmpeg binary, used when no `ffmpeg` is on your `PATH`) | 0.6.0 | https://github.com/imageio/imageio-ffmpeg | package metadata: `License: BSD-2-Clause`; the bundled FFmpeg is a separate program, built under GPL-3.0-or-later (its `-L` output) |

The PyTorch, torchvision, torchcodec, FlashAttention, and NATTEN wheel tags above correspond to the default `cu130`
install group; `install.sh --cuda cu128` installs the corresponding `cu128` wheels from cosmos-framework's lock file
(`uv.lock`), along with the remaining Python dependencies from PyPI.

## Request builder (`install.sh --builder`)

| Component | Version / revision | Source | License (as stated by the component) |
|---|---|---|---|
| VGGT-Omega (code) | commit `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6` | https://github.com/facebookresearch/vggt-omega | LICENSE: "FAIR Noncommercial Research License" / "v1 Last Updated: October 16, 2024" |
| VGGT-Omega (weights, `vggt_omega_1b_512.pt`; gated) | `facebook/VGGT-Omega` @ `1041e80fc0e911235d3426b0a3d9a81075111a53` | https://huggingface.co/facebook/VGGT-Omega | model card: `license: other`, `license_name: fair-noncommercial-research-license`, `license_link: https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt` |
| MapAnything (code) | commit `3d10cf7a3016fc0f9bb13a071ee66c47b10be0d9` | https://github.com/facebookresearch/map-anything | LICENSE: "Apache License" / "Version 2.0, January 2004" |
| MapAnything (weights) | `facebook/map-anything-apache` @ `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a` | https://huggingface.co/facebook/map-anything-apache | model card: `license: apache-2.0` |
| DINOv2 (code, which MapAnything loads through `torch.hub`) | default branch at first use (not pinned) | https://github.com/facebookresearch/dinov2 | LICENSE: "Apache License" / "Version 2.0, January 2004" |
| UniCeption | 0.1.7 | https://pypi.org/project/uniception/ | package metadata: `License: BSD 3-Clause` |
| jaxtyping | latest on PyPI | https://pypi.org/project/jaxtyping/ | package metadata: `License: MIT License` |

## Optional frame interpolation for `spacetimer-demo` (off by default)

Used only when you pass `--interpolate rife` or `--interpolate ffmpeg`. You install Practical-RIFE yourself; `ffmpeg` is
the one on your `PATH`, else the binary bundled with `imageio-ffmpeg` (above).

| Component | Version / revision | Source | License (as stated by the component) |
|---|---|---|---|
| Practical-RIFE (code and model, `--interpolate rife --rife-dir DIR`) | the checkout and v4.x model you install | https://github.com/hzwer/Practical-RIFE | LICENSE: "MIT License" |
| FFmpeg `minterpolate` filter (`--interpolate ffmpeg`) | your `ffmpeg`, else `imageio-ffmpeg`'s | https://ffmpeg.org | depends on your FFmpeg build (LGPL-2.1-or-later or GPL-2.0-or-later) |

