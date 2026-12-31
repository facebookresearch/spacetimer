# Agent guide: running Spacetimer applications

This repository runs Spacetimer inference: a patch on NVIDIA cosmos-framework plus the `spacetimer` package. The
`spacetimer-demo` command runs a whole application (bullet time, slow motion, teleport, stereo, stabilization, …) on a
user's video. The skills live in `skills/` (`.claude/skills/` and `.agents/skills/` hold symlinks to them):
`skills/spacetimer-demo/SKILL.md` runs an application step by step; `skills/spacetimer-custom-shot/SKILL.md` builds a
custom camera and time request. Follow them when a user asks to run Spacetimer.

Short version:
1. Check the GPUs (`nvidia-smi --query-gpu=name,memory.total --format=csv`), then pick `--model` and `--gpus` from
   [README.md#hardware-and-runtime](README.md#hardware-and-runtime).
2. Install: `./install.sh --builder` (add `--cuda cu128` for CUDA 12.8), then
   `source cosmos-framework/.venv/bin/activate`. VGGT-Omega is gated: the user requests
   access on Hugging Face (manual approval) and runs `hf auth login`.
3. Pick the app: `spacetimer-demo list`. The registry is `spacetimer/apps/__init__.py`; details are in
   `docs/APPLICATIONS.md`.
4. Write the caption: one sentence about the content, never the camera.
5. Run: `spacetimer-demo <app> --video in.mp4 --caption "…" --model nano -o out/<app>`.
6. Verify: `out/<app>/final.mp4` has 81 frames (or the documented multiple); look at `out/<app>/contact_sheet.jpg`.

Rules for changes:
- Keep the Cosmos patch (`patches/`) and the model code unchanged. A new application is a function in
  `spacetimer/apps/<family>.py` plus one row in `FAMILIES` in `spacetimer/apps/__init__.py`, then regenerate the README table with
  `spacetimer-demo list --markdown`.
- Never interpolate frames unless the user chose `--x4` or `--interpolate`.
- Do not add media files to the repository.
