---
name: spacetimer-custom-shot
description: Build a custom Spacetimer shot (your own time map, camera path and lens) with spacetimer-build-requests when none of the spacetimer-demo applications fits, then generate it. Use when a user describes a specific camera move or retiming ("orbit 20 degrees left while time runs backward, then zoom out") or wants to edit a shot JSON.
---

# Build a custom Spacetimer shot

A shot is one JSON object; a shots file is a list of them. `spacetimer-build-requests requests` turns it into a
request, `spacetimer-infer` generates it. Install and GPU checks: see the `spacetimer-demo` skill.

## 1. Prepare the clip and its geometry

The clip must be 81 frames at 24 or 15 fps. The easiest route lets the demo prepare both and stop:

```bash
spacetimer-demo orbit --video in.mp4 --caption "…" --model nano -o out/base --stop-after requests
# out/base/source.mp4 = the 81-frame clip, out/base/geometry.npz = its geometry
```

## 2. Write the shot

All lists have one value per output frame (81):

| Field | Meaning |
|---|---|
| `name` | output folder name |
| `tau` | source frame shown at each output frame: `t` normal, a constant = frozen, `80 - t` reverse. Fractional values (slow motion) need `--source-x4`. |
| `orbit` | `theta` yaw and `phi` elevation in degrees about the pivot; `dolly` = fraction of the pivot distance toward it; optional `pivot` (a depth in meters on the optical axis, or a point `[x, y, z]` in the source camera). The default pivot is the central depth. |
| `relative_c2w` | instead of `orbit`: 81 OpenCV camera-to-camera 4×4 matrices, relative to the source camera at `tau(t)`, meters |
| `locked` | instead: one world camera (4×4) in the geometry's frame, for a tripod |
| `focal_scale` | optional lens factor per frame (< 1 = wider; new borders are generated) |

Example: time reversed while the camera swings 30° left and the lens widens 2×.

```python
import json
T = 81
shot = {"name": "reverse_swing_zoom", "tau": [80 - t for t in range(T)],
        "orbit": {"theta": [-30 * t / 80 for t in range(T)], "phi": [0.0] * T},
        "focal_scale": [0.5 ** (t / 80) for t in range(T)]}
json.dump([shot], open("my_shots.json", "w"))
```

Keep moves gentle: arcs up to ±60°, elevations up to 60–70°, zoom-outs to about 0.25. Larger moves leave most of the
frame to be generated.

## 3. Build and generate

```bash
spacetimer-build-requests requests --source out/base/source.mp4 --geometry out/base/geometry.npz \
    --shots my_shots.json --caption "One sentence about the content." --out my_requests
spacetimer-infer --model nano -i my_requests/requests.jsonl -o my_outputs
```

The result is `my_outputs/<name>/vision.mp4`: 81 frames at 480p.

## 4. Check

- `token_positions.npy` in `my_requests/<name>/` is `[2, 21, rows, cols]`. Values of `-1000` mark tokens the target
  camera does not see. If almost every token is `-1000` at some latent frame, the camera looks away from the input there
  and the frame is generated freely: reduce the move.
- Watch the video. If the subject drifts out of frame, set `orbit.pivot` to the subject's depth.
