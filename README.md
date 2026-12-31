# Spacetimer

Spacetimer re-renders a video along a new camera path **and** a new time map: bullet time, freeze-then-resume,
slow motion, reversal, or any of these combined with a camera move. It is a fine-tune of
[NVIDIA Cosmos 3](https://github.com/NVIDIA/cosmos-framework) and runs on the public Cosmos 3 inference engine with a
small patch. Project page: https://facebookresearch.github.io/spacetimer/ · Paper: https://arxiv.org/abs/2612.47338

| Model | Base model | Weights | GPUs |
|---|---|---|---|
| **Spacetimer** | Cosmos3-Super | [`facebook/spacetimer`](https://huggingface.co/facebook/spacetimer) | 1 × 180 GB, 2 × 80 GB, or 8 × 40 GB ([Hardware](#hardware-and-runtime)) |
| **Spacetimer-Nano** | Cosmos3-Nano | [`facebook/spacetimer-nano`](https://huggingface.co/facebook/spacetimer-nano) | 1 × 40 GB ([Hardware](#hardware-and-runtime)) |

This repository holds inference code only:
- a patch to Cosmos 3 (`patches/cosmos-framework.patch`, 6 files);
- the `spacetimer` package (model, request loading, CLI, weight loader);
- a request builder that turns your own clip into requests.

The released weights contain only the tensors that fine-tuning added or changed. The Cosmos 3 base weights are
downloaded from NVIDIA's Hugging Face repositories at a pinned revision and combined with them at load time.

## Install

You need Linux x86-64 with an NVIDIA driver for CUDA 13.0 (or 12.8), plus `git` and
[`uv`](https://docs.astral.sh/uv/) ≥ 0.11.3 (system `ffmpeg` is optional; Spacetimer falls back to `imageio-ffmpeg`
from the environment). uv installs Python 3.13 itself.

```bash
git clone https://github.com/facebookresearch/spacetimer.git
cd spacetimer
./install.sh                  # CUDA 13.0; add --cuda cu128 for CUDA 12.8, --builder for the request builder
source cosmos-framework/.venv/bin/activate
hf auth login                 # with --builder: for the gated facebook/VGGT-Omega (see below)
```

`install.sh` does four things:
1. clones `NVIDIA/cosmos-framework` at commit `692c410` ("Release 2026-07-14");
2. applies `patches/cosmos-framework.patch`;
3. runs Cosmos's own setup from Cosmos's lock file (`uv sync`, with the dependencies inference needs);
4. installs this package.

With `--builder` it also installs [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) (FAIR Noncommercial
Research License) and [MapAnything](https://github.com/facebookresearch/map-anything) (Apache 2.0) at pinned
commits (see `THIRD_PARTY_NOTICES.md`). [`facebook/VGGT-Omega`](https://huggingface.co/facebook/VGGT-Omega) is a gated
model with manual approval: request access on Hugging Face and wait for the approval before your first run. The `hf`
command comes with the environment, so activate it before `hf auth login`.

## Quickstart

`spacetimer-demo` runs a complete application on any input video: it prepares an 81-frame clip, reconstructs its
geometry, builds the requests, generates and post-processes them into `final*.mp4`. It needs `./install.sh --builder` and
access to the gated `facebook/VGGT-Omega` ([Install](#install)).

```bash
curl -LO https://facebookresearch.github.io/spacetimer/media/inputs/cows.mp4   # or your own video
spacetimer-demo bullet-time --video cows.mp4 --caption "A cow walks along a fence in a field." --model nano -o out/bullet-time-nano
spacetimer-demo bullet-time --video cows.mp4 --caption "A cow walks along a fence in a field." --model super --gpus 2 -o out/bullet-time-super
```

Use one `-o` directory per run: re-running the same command resumes it, and `--force` starts it over. Outputs have no
audio.

`--model super` is the default, and `--gpus N` runs one video across `N` GPUs (default 1 for Nano, 8 for Super; see
[Hardware](#hardware-and-runtime)). The first run downloads and caches the following under `~/.cache/huggingface` and
`~/.cache/spacetimer`:
- the Cosmos 3 base transformer (Nano ≈ 30 GB, Super ≈ 128 GB);
- the Spacetimer weights (Nano 13.9 GB, Super 62.5 GB);
- the Qwen3-VL tokenizer and the Wan2.2 VAE.

## Applications

`spacetimer-demo list` shows every application and option. The caption is one sentence about the video's content,
never the camera. Applications that slow time down need a 4× frame-rate copy of the clip: pass your own with `--x4`, or
choose `--interpolate rife` (Practical-RIFE, installed by you) or `--interpolate ffmpeg`.

| What you can do | Applications |
|---|---|
| Freeze or re-time while the camera moves | [bullet-time](docs/APPLICATIONS.md#bullet-time) · [orbit](docs/APPLICATIONS.md#orbit) · [freeze-resume](docs/APPLICATIONS.md#freeze-resume) · [ping-pong-orbit](docs/APPLICATIONS.md#ping-pong-orbit) · [reverse-orbit](docs/APPLICATIONS.md#reverse-orbit) · [slow-motion](docs/APPLICATIONS.md#slow-motion) · [ramp-orbit](docs/APPLICATIONS.md#ramp-orbit) · [ramp-crane](docs/APPLICATIONS.md#ramp-crane) |
| Fly the camera around a frozen moment | [vertical-arc](docs/APPLICATIONS.md#vertical-arc) · [diagonal-arc](docs/APPLICATIONS.md#diagonal-arc) · [spiral](docs/APPLICATIONS.md#spiral) · [rise](docs/APPLICATIONS.md#rise) · [lift-off](docs/APPLICATIONS.md#lift-off) · [dolly-zoom](docs/APPLICATIONS.md#dolly-zoom) |
| Change the lens or frame | [zoom-out](docs/APPLICATIONS.md#zoom-out) · [breathing-lens](docs/APPLICATIONS.md#breathing-lens) · [step-zoom](docs/APPLICATIONS.md#step-zoom) · [teleport](docs/APPLICATIONS.md#teleport) · [any-aspect](docs/APPLICATIONS.md#any-aspect) |
| Fix or convert a video | [stereo](docs/APPLICATIONS.md#stereo) · [stabilize](docs/APPLICATIONS.md#stabilize) · [subject-lock](docs/APPLICATIONS.md#subject-lock) · [eraser](docs/APPLICATIONS.md#eraser) |
| New camera angles and edits | [side-view](docs/APPLICATIONS.md#side-view) · [high-view](docs/APPLICATIONS.md#high-view) · [close-up](docs/APPLICATIONS.md#close-up) · [dolly-out](docs/APPLICATIONS.md#dolly-out) · [drone-pullback](docs/APPLICATIONS.md#drone-pullback) · [multi-angle](docs/APPLICATIONS.md#multi-angle) · [split-screen](docs/APPLICATIONS.md#split-screen) · [hype-cam](docs/APPLICATIONS.md#hype-cam) · [look-behind](docs/APPLICATIONS.md#look-behind) |

Some features are less reliable; see the end of [docs/APPLICATIONS.md](docs/APPLICATIONS.md#less-reliable-features).

## Advanced

To build and run custom requests manually without `spacetimer-demo`, start from a clip that already has **81 frames at
24 or 15 fps** (for 15 fps, add `--fps 15` to `spacetimer-build-requests requests`):

```bash
# 1. Geometry of your 81-frame clip: one VGGT-Omega reconstruction + MapAnything metric scale.
spacetimer-build-requests geometry --source clip.mp4 --out geometry.npz
# 2. Requests: one per shot in examples/shots.json (bullet time, freeze-then-resume, reverse, ping-pong, camera move).
spacetimer-build-requests requests --source clip.mp4 --geometry geometry.npz --shots examples/shots.json \
    --caption "A person performs parkour." --out my_requests
# Optional slow-motion preset (fractional tau requires a 4× frame-rate copy of the clip):
spacetimer-build-requests requests --source clip.mp4 --source-x4 clip_x4.mp4 --geometry geometry.npz \
    --shots examples/slow_motion.json --caption "A person performs parkour." --out my_slow_motion
# 3. Generate (each request writes <output>/<name>/vision.mp4).
spacetimer-infer --model nano  -i my_requests/requests.jsonl -o outputs/nano
spacetimer-infer --model super -i my_requests/requests.jsonl -o outputs/super   # starts 8 processes with torchrun
```

`spacetimer-infer` options:

| Option | Effect |
|---|---|
| `--seed N` | one seed for every request (default 0) |
| `--gpus N` | GPUs on this machine; each request runs on all of them (default 1 for Nano, 8 for Super); see [Hardware](#hardware-and-runtime) |
| `--weights-dir`, `--base-dir` | local copies of the Spacetimer weights / the pinned Cosmos 3 repository (or `SPACETIMER_WEIGHTS_DIR`, `SPACETIMER_BASE_DIR`) |
| `--cache-dir` | where the assembled checkpoint links live (default `~/.cache/spacetimer`, or `SPACETIMER_CACHE_DIR`) |

## Request builder

`spacetimer-build-requests geometry` reconstructs the clip with one [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega)
pass, which gives depth, cameras and intrinsics. It sets the metric scale from
[MapAnything](https://huggingface.co/facebook/map-anything-apache) depth of 9 frames (or from `--metric-scale`, in meters
per VGGT-Omega unit). For 81 frames it needs one GPU with at least 24 GB (peak 16.7 GiB allocated).

- **VGGT-Omega is a gated model.** Request access on its Hugging Face page (manual approval) and, in the activated
  environment, run `hf auth login` before the first run.
- **MapAnything is pinned** to `facebook/map-anything-apache` revision `00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a`
  (Apache 2.0 checkpoint released on January 20, 2026).

`spacetimer-build-requests requests` writes one request per shot. A shot is a JSON object with:
- `name`;
- `tau`, the source frame shown at each of the 81 output frames (fractional values need `--source-x4`, a 4×
  frame-rate interpolation of the source);
- one camera, given per output frame:
  - `orbit`: yaw `theta` and elevation `phi` in degrees, `dolly` toward the pivot, optional `pivot`;
  - `relative_c2w`: `[T, 4, 4]` OpenCV camera relative to the source camera at `tau(t)`;
  - `locked`: a world camera in the geometry's frame.

Optional `focal_scale` zooms, and `--target-aspect` changes the output canvas (see `aspect_ratio` below). `examples/shots.json` holds five presets that work directly on any 81-frame clip, and
`examples/slow_motion.json` holds the slow-motion preset (used with `--source-x4`):

| Preset | File | `tau` | Camera |
|---|---|---|---|
| `bullet_time` | `examples/shots.json` | frame 40 held | orbit −30° → +30° |
| `freeze_then_resume` | `examples/shots.json` | 0…40, hold 20 frames, 41…60 | orbit 0° → 20° |
| `reverse` | `examples/shots.json` | 80…0 | orbit 0° → −20° |
| `ping_pong` | `examples/shots.json` | 0…40…0 | orbit 0° → 15° |
| `camera_move_only` | `examples/shots.json` | 0…80 | orbit 0° → 30°, elevation 0° → 5° |
| `slow_motion_0p5x` | `examples/slow_motion.json` | 0, 0.5, …, 40 (needs `--source-x4`) | orbit 0° → 20° |

## Request format

One JSON object per line. Relative paths resolve against the JSONL file's directory.

```json
{"name": "bullet_time", "num_frames": 81, "fps": 24, "resolution": "480", "aspect_ratio": "16,9",
 "guidance": 6.0, "num_steps": 30, "shift": 5.0, "seed": 0, "condition_frame_indexes_vision": [], "num_outputs": 1,
 "prompt": "{\"temporal_caption\": \"A person performs parkour.\", \"fps\": 24}",
 "source_vision_path": "source.mp4", "anchor_vision_path": "bullet_time/conditioning.mp4",
 "token_positions_path": "bullet_time/token_positions.npy"}
```

- **Source and anchor.** The source is the input video. The anchor holds, at output frame `t`, the source content
  intended at that time: bullet time repeats one frame, and slow motion uses an interpolated source. Both have
  `num_frames` frames, share one frame size and run at exactly `fps`, 24 or 15 (23.976 is rejected). All three paths are
  required, even when the anchor equals the source. The released models are trained at the 480p tier (`"480"`) on
  81-frame clips, in every canvas below. 720p and longer clips will come in a later update.
- **`token_positions.npy`** is float32 `[2, T_lat, h, w]` on the anchor's token grid (`h` × `w`, below), with
  `T_lat = (num_frames - 1) / 4 + 1` (21 for 81 frames). This is the only camera signal: Spacetimer takes no camera
  matrices.
  - Channel 0 is the row and channel 1 the column, in tokens, where the scene point at the token's center appears in the
    target view. Token centers are integers: a token that does not move holds its own `(row, col)`.
  - Valid values lie in `[-0.5, h - 0.5) × [-0.5, w - 0.5)`, with the output's `h` and `w` (the anchor's grid, or the
    canvas's when the aspect changes). A point outside, or hidden behind a nearer one, holds `-1000.0` in both channels.
  - Latent `0` is output frame `0`. Latent `l ≥ 1` is centered at frame `4*l - 1.5` (2.5, 6.5, …, 78.5): take the target
    camera there, and the scene (depth) of anchor frame `4*l - 2`.
- **`prompt`** is one structured-caption JSON object, serialized as a string. Its non-empty `temporal_caption`
  describes the source content, never the camera. Resolution and aspect ratio are filled in automatically.
- **Fixed fields:** `condition_frame_indexes_vision` is `[]` and `num_outputs` is 1.
- **Sampler:** `guidance` 6.0, `num_steps` 30, `shift` 5.0.
- **`aspect_ratio`** is the output canvas. Set it for every video that is not 16:9: the default is `16,9`, whatever the
  anchor's aspect (`spacetimer-build-requests` writes the source's). Both models can change the anchor's aspect to any
  of these:

| `aspect_ratio` | Canvas at 480p (W × H pixels) | Token grid (`h` × `w`) |
|---|---|---|
| `16,9` | 832 × 480 | 15 × 26 |
| `9,16` | 480 × 832 | 26 × 15 |
| `4,3` | 736 × 544 | 17 × 23 |
| `3,4` | 544 × 736 | 23 × 17 |
| `1,1` | 640 × 640 | 20 × 20 |

A video is resized to fit the canvas closest to its aspect, never enlarged, then cropped to multiples of 16 pixels; one
token covers 32 × 32 pixels. A 1280 × 720 video becomes 832 × 468, is generated at 832 × 464 and has the 15 × 26 grid. A
video smaller than its canvas, or of another aspect, has a smaller grid: `h = ceil(floor(H / 16) / 2)` for its resized
height `H`, and the same for `w`.

## Hardware and runtime

`--gpus N` runs each request on all N GPUs of one machine: Cosmos shards the weights across them and splits the work
of one video (classifier-free guidance on 2 GPUs, plus context parallelism on 4 and 8). Requests run one after another.
To run several jobs on one machine, give each its own GPUs with `CUDA_VISIBLE_DEVICES`.

### Several machines (e.g. GB200 NVL72)

To run each request across several machines of one NVLink domain, start this on every machine, with `--node-rank` 0 on
the first machine and 1, 2, … on the others:

```bash
torchrun --nnodes=2 --nproc-per-node=2 --node-rank=0 --rdzv-endpoint=<first machine>:29500 \
  -m spacetimer.cli --model super -i requests.jsonl -o out
```

**Spacetimer-Nano**: time per 81-frame 480p video · peak memory per GPU

| GPU | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|---|
| A100 40 GB | 4:06 · 37 GiB | 2:19 · 24 GiB | 1:38 · 16 GiB | 1:03 · 13 GiB |
| A100 80 GB | 4:06 · 37 GiB | 2:17 · 24 GiB | 1:36 · 16 GiB | 1:02 · 13 GiB |
| H100 80 GB | 1:21 · 37 GiB | 0:44 · 24 GiB | 0:27 · 16 GiB | 0:20 · 13 GiB |
| B200 180 GB | 0:57 · 37 GiB | 0:31 · 24 GiB | 0:20 · 16 GiB | **0:16 · 12 GiB** |
| GB200 186 GB | 0:44 · 37 GiB | 0:25 · 24 GiB | 0:18 · 16 GiB | — |

**Spacetimer**: time per 81-frame 480p video · peak memory per GPU

| GPU | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|---|
| A100 40 GB | OOM | OOM | OOM | 3:18 · 27 GiB |
| A100 80 GB | OOM | 7:54 · 74 GiB | 4:19 · 42 GiB | 3:11 · 27 GiB |
| H100 80 GB | OOM | 2:36 · 74 GiB | 1:29 · 42 GiB | 0:54 · 27 GiB |
| B200 180 GB | 3:25 · 128 GiB | 1:49 · 74 GiB | 1:02 · 42 GiB | **0:38 · 27 GiB** |
| GB200 186 GB | 2:29 · 128 GiB | 1:21 · 74 GiB | 0:46 · 42 GiB | — |

- Time: generation of one video once the model is loaded (30 steps, guidance 6.0, VAE decode and save); excludes the
  one-time model load. Memory: peak `torch.cuda.max_memory_allocated` per GPU.
- Loading the model from a local disk takes about 30 s to 1 min for Spacetimer-Nano and 1 to 1.5 min for Spacetimer,
  once per run (longer with more GPUs).

Attention: FlashAttention 3 on Hopper, FlashAttention 2 on Ampere, and NATTEN on Blackwell, all installed by
`install.sh` from the Cosmos wheel index. cuDNN attention is used only with `nvidia-cudnn-cu13` ≥ 9.22.

**Reproducibility.** Outputs are deterministic for a given GPU and library stack: the same request and seed give the
same video. They differ slightly across GPUs and library builds (attention kernels, PyTorch and CUDA versions); we
verified that quality against ground truth is unchanged across these differences.

**Troubleshooting.**
- If NCCL fails to initialize a network plugin on a single machine, set `NCCL_NET=Socket`.
- If you see CUDA library version conflicts (for example a `torch._C` import error in an NGC PyTorch container), run
  with `LD_LIBRARY_PATH` unset.
- If a Hugging Face download hangs behind a proxy or firewall, run `export HF_HUB_DISABLE_XET=1` and try again.

## Verify an install

`verify/verify_public_install.sh` installs from scratch, builds two synthetic requests with exact depth (no download),
runs them and compares the videos with the references stored with the weights (`verify/` in each Hugging Face
repository): MD5, else mean per-frame PSNR of at least 27.3 / 27.6 dB (bullet time / orbit) for Spacetimer-Nano and
23.7 / 21.6 dB for Spacetimer.

```bash
verify/verify_public_install.sh --repo . --model nano   # or: super, both
```

## License

> [!NOTE]
> This release is intended to support the open-source research community and fundamental research. Users are expected to
> leverage the artifacts for research purposes and make research findings arising from the artifacts publicly available
> for the benefit of the research community.

The majority of Spacetimer is licensed under The FAIR Non-Commercial Research license, however portions of the project
are available under separate license terms: NVIDIA Cosmos-Framework is licensed under the OpenMDW-1.1 license.

See `LICENSE` for the FAIR Noncommercial Research License (which also governs the Spacetimer and Spacetimer-Nano
weights) and `LICENSES/OpenMDW-1.1.txt` for OpenMDW-1.1 (`patches/cosmos-framework.patch` modifies six files of NVIDIA
cosmos-framework).

`LICENSES/cosmos-framework-NOTICE.txt` is the upstream cosmos-framework NOTICE (its third-party attributions).

Apart from the portions of cosmos-framework in that patch, this repository does not include the Cosmos code or the
Cosmos 3 base weights; `install.sh` and the loader download them from their official sources.

Third-party components and their licenses: `THIRD_PARTY_NOTICES.md`.

## Citation

```bibtex
@misc{rozumny2026spacetimer,
  title={Spacetimer: Space-Time Video Reshooting from Correspondence Alone},
  author={Rozumny, Denis and Richardt, Christian and Pr{\'e}vost, Romain and Dal Farra, Marco and Kontschieder, Peter},
  year={2026},
  eprint={2612.47338},
  archivePrefix={arXiv},
  howpublished={\url{https://github.com/facebookresearch/spacetimer}}
}
```
