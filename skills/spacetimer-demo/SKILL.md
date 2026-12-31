---
name: spacetimer-demo
description: Run a Spacetimer application (bullet time, slow motion, freeze-resume, orbits, lift-offs, dolly zoom, zoom-outs, teleport, any aspect ratio, stereo, stabilization, cinematic multi-angle edits, eraser) on a user's video with the spacetimer-demo command. Use when a user wants to reshoot, re-time or re-frame a video with Spacetimer, asks which applications exist, or needs help installing, running, checking or troubleshooting spacetimer-demo.
---

# Run a Spacetimer application

`spacetimer-demo <app>` prepares an 81-frame clip, reconstructs its geometry, builds the requests, generates and
post-processes them into `final*.mp4`. Work from the repository root.

## 1. Check the GPU

```bash
nvidia-smi --query-gpu=name,memory.total --format=csv
```

Pick `--model` (`super` or `nano`) and `--gpus N` from the tested table in
[README.md#hardware-and-runtime](../../README.md#hardware-and-runtime). The geometry step (VGGT-Omega) runs on one GPU.

## 2. Install (once)

```bash
./install.sh --builder                 # CUDA 13.0; add --cuda cu128 for CUDA 12.8
source cosmos-framework/.venv/bin/activate
spacetimer-demo list                   # checks the install
```

The user must request access to VGGT-Omega on its Hugging Face page (manual approval) and run `hf auth login`: the
geometry step downloads that gated model. The first generation downloads the base and Spacetimer weights (Nano ≈ 45 GB,
Super ≈ 190 GB) into `~/.cache`.

## 3. Pick the application

Run `spacetimer-demo list` and match the user's words to an app:

| The user says | App |
|---|---|
| "freeze and spin" | `bullet-time` |
| "slow down" | `slow-motion` |
| "drone shot" | `lift-off` or `drone-pullback` |
| "make it vertical" | `any-aspect` |
| "steady it" | `stabilize` |
| "3D / VR" | `stereo` |
| "put it in Paris" | `teleport` |
| "several angles" | `multi-angle` |
| "remove the person" | `eraser` |

`docs/APPLICATIONS.md` lists every option and output. A camera move no app covers: use the `spacetimer-custom-shot`
skill.
- **Less reliable features** (`eraser`, `look-behind`, `hype-cam`, arcs beyond about 70°): see the end of
  `docs/APPLICATIONS.md`, and tell the user what to expect.
- **Slow time** (`slow-motion`, `ramp-orbit`, `ramp-crane`, `lift-off --time slow`, `teleport --time slow`) needs a 4×
  frame-rate source. Ask the user which one they want, never pick one silently:
  - their own file via `--x4`;
  - `--interpolate rife --rife-dir <Practical-RIFE checkout>` (they install Practical-RIFE and its model);
  - `--interpolate ffmpeg` (no install, lower quality).

## 4. Prepare the inputs

- **Video:** any length. The demo takes 81 frames at `--fps` (24, or 15 for longer windows) from `--start` seconds.
  `--span all` subsamples the whole clip.
- **Caption:** one plain sentence about the content: subject, action, scene. Never describe the camera or the effect.
  - teleport: one caption per place, naming it ("A dog runs on a beach in front of the Sydney Opera House.");
  - eraser: describe the scene without the object;
  - lift-off: name the venue to fill the reveal ("…in a packed stadium.").
- **Key moment:** `--frame N` (0–80) or `--at SECONDS`: the frozen instant or the slow-motion center. Default 40.
- **Subject:** `--point x,y` (0–1 coordinates of the subject in the key frame) if it is not at the frame center;
  `--mask mask.mp4` (white = subject) to follow it, required for `eraser`.

## 5. Run

```bash
spacetimer-demo bullet-time --video in.mp4 --caption "A man jumps on a trampoline." --frame 36 --model nano -o out/bullet-time
```

Re-running the same command resumes from the last finished step; another application, clip, model or seed needs a new `-o`.
To generate on another machine:
1. add `--stop-after requests`;
2. copy `out/<app>/requests/` there and run the printed `spacetimer-infer` command;
3. copy `gen/` back and run the printed `spacetimer-demo` command (without `--stop-after` and `--force`).

## 6. Verify the output

```bash
ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=width,height,nb_read_frames -of csv=p=0 out/<app>/final.mp4
```

- **Frames:** 81. `teleport` adds 81 per extra caption; the `multi-angle` replay adds 81.
- **Size:** 832 × 464 for a 16:9 input at 480p (wider outputs for side-by-side and comparison videos).
- **Look:** open `out/<app>/contact_sheet.jpg` (six frames across the clip). The subject stays in view, a frozen instant
  stays frozen, and nothing obviously invented sits in the new areas.
- **Other files:** `final_compare.mp4` (stabilize, subject-lock, eraser), `final_anaglyph.mp4` (stereo),
  `final_9x16.mp4` (any-aspect).

## 7. Troubleshoot

| Message or symptom | Do |
|---|---|
| `uses fractional source times` | Ask the user for `--x4`, `--interpolate rife --rife-dir …` or `--interpolate ffmpeg`. |
| `no depth at the subject point` | Move `--point` onto the subject or give `--mask`. |
| Subject leaves the frame | Set `--point` on the subject; reduce `--angle`. |
| Invented objects, people or garbled text in new areas | Try `--seed 1` (with a new `-o`), a smaller angle or zoom, another `--frame`, or a caption that names the scene. |
| CUDA out of memory | Use `--model nano` or more `--gpus`, as the README Hardware table gives for your GPUs. |
| VGGT-Omega download refused (401/403) | The user requests access on Hugging Face (manual approval) and runs `hf auth login`. |
| `the geometry step needs the --builder packages` | Run `./install.sh --builder`. |
| `torchrun: command not found` | Activate `cosmos-framework/.venv`. |
| NCCL or CUDA library errors | See the Troubleshooting list in README.md#hardware-and-runtime. |
