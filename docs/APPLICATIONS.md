# Applications

`spacetimer-demo` turns one video into a finished application video: bullet time, slow motion, lens moves, teleports,
stereo, stabilization, cinematic multi-camera edits and more. Every application is one or a few Spacetimer
generations plus a light post-processing step (cropping, stacking, cutting). `spacetimer-demo list` prints the
registry in `spacetimer/apps/__init__.py`, which is the source of truth for the table in the README.

## How a run works

```bash
spacetimer-demo <app> --video in.mp4 --caption "One sentence about the content." --model super|nano [options] -o out/
```

| Step | Writes in `out/` | Notes |
|---|---|---|
| 1. Prepare the clip | `source.mp4`, `clip.json`, `run.json` (+ `mask.mp4`) | 81 upright frames at `--fps` (24 or 15) from `--start` seconds, at most 1280 px wide. `--span all` subsamples the whole video to 81 frames and plays the result back at real speed. A video that is already 81 frames at `--fps` is used as is. A shorter clip holds its last frame; time maps stay within its real frames. |
| 2. Geometry | `geometry.npz` | `spacetimer-build-requests geometry`: VGGT-Omega depth and cameras, MapAnything metric scale (one GPU). `--geometry FILE` reuses one; `--metric-scale S` sets the scale yourself. |
| 3. Shots and requests | `shots.json`, `requests/` | The application's time maps, cameras and lens, through `spacetimer-build-requests requests` (480p, the released tier). |
| 4. Generate | `gen/<shot>/vision.mp4` | `spacetimer-infer --model …`. `--stop-after requests` stops before this step, so you can generate on another machine, copy `gen/` back and run the printed command. |
| 5. Post-process | `final*.mp4`, `contact_sheet.jpg` | One frame of output per generated frame; no frame is invented in post. |

Each step is skipped when its output exists, so re-running the same command resumes. Delete a file to redo its step.
Another application, clip, model, seed or step option (`--metric-scale`, `--geometry`, `--x4`, `--interpolate`,
`--dilate`) needs a new `-o` directory, or `--force` to redo every step in the same one.

### The clip, the key frame and the subject

- **Key frame:** `--frame N` (0–80 of the prepared clip) or `--at SECONDS`; default 40. It is the frozen instant of
  freezes and bullet time and the center of slow motion.
- **Subject:** the point the camera orbits, aims at or measures distances from. Use one of:
  - `--point x,y`: 0–1 image coordinates in the key frame (default the frame center), at its depth;
  - `--pivot X,Y,Z`: meters in the key frame's camera;
  - `--mask mask.mp4`: white (or any bright color) = subject, same timing as `--video`. The subject is then followed frame by frame.
- **Metric scale:** heights, baselines and distances are in meters. The geometry step estimates the scale; give
  `--metric-scale` if you know it better.

### Captions

`--caption` is one plain sentence about the content of the video, e.g. "A goat walks on a hillside." Describe the
subject and the scene; never the camera or the effect. The demo wraps it into the structured caption the model
expects. Where the camera reveals what the input never showed (zoom-outs, lift-offs, wide arcs), the caption steers what
appears:
- **teleport:** name the place or season in each caption ("…in front of the Eiffel Tower in Paris.");
- **lift-off:** name the venue ("…in a packed stadium.");
- **eraser:** describe the scene without the object.

### Slow motion

Spacetimer never creates frames between source frames. A source time between two frames (`tau = 20.5`) takes frame
`round(4 tau)` of a 4× frame-rate copy of the clip. The applications that need one (`slow-motion`, `ramp-orbit`,
`ramp-crane`, `lift-off --time slow`, `teleport --time slow`, `zoom-out --time freeze-play` when `--frame` is not 40 or
on clips with fewer than 81 real frames, and `reverse-orbit` on clips with fewer than 81 real frames) stop with a
message unless you pick a source; `multi-angle` then only leaves out its replay:

1. `--x4 FILE`: your own 4× copy of `out/source.mp4` (any interpolator; frame `4k` must be source frame `k`).
2. `--interpolate rife --rife-dir DIR`: [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (MIT license), which
   you install yourself: clone it, download a v4.x model into its `train_log/` as its README describes, and pass the
   checkout. The demo calls its `Model.inference` at 1/4, 1/2 and 3/4 between each pair of frames.
3. `--interpolate ffmpeg`: ffmpeg's `minterpolate` filter. No extra install; it smears on fast motion.

### Models, hardware and time

All applications run on both released models at 480p, 81 frames, 24 or 15 fps, with the output at the input's aspect
ratio (landscape, portrait or square). 720p and longer clips will come in a later update.

GPUs (`--gpus`) and run times per model: [README.md#hardware-and-runtime](../README.md#hardware-and-runtime). The geometry
step runs on one GPU.

Most applications are one generation. `multi-angle` is three (four with the replay), `split-screen` two, and
`teleport` one per caption.

## Applications

Notation: `tau(t)` is the source frame shown at output frame `t` (0–80); "orbit" turns the camera about the subject;
"lens" scales the focal length (< 1 is wider). Everything outside what the input shows is generated.

### Camera and time (`spacetimer/apps/camera_time.py`)

| App | Time | Camera | Lens | Notes |
|---|---|---|---|---|
| <a id="bullet-time"></a>`bullet-time` | frozen at `--frame` | orbit −A → +A (`--angle`, default 45), 4° up; `--curve ease` eases in and out | — | |
| <a id="orbit"></a>`orbit` | normal | orbit −A → +A (default 30), 4° up | — | |
| <a id="freeze-resume"></a>`freeze-resume` | normal, frozen for `--hold` frames (20) at `--frame`, then on | orbit −A → +A (45) | — | |
| <a id="ping-pong-orbit"></a>`ping-pong-orbit` | 40 frames forward then back around `--frame` | orbit −A → +A (45) | — | |
| <a id="reverse-orbit"></a>`reverse-orbit` | backward over the clip | swing 0 → A (60), or crane 0 → `--elevation` | — | |
| <a id="slow-motion"></a>`slow-motion` | ×`--speed` (0.5) around `--frame` | locked at the input camera of `--frame`, or orbit ±`--angle` | — | needs a 4× source |
| <a id="ramp-orbit"></a>`ramp-orbit` | ×2, ×0.25 into `--frame`, then frozen | swings round A (60) once frozen | — | needs a 4× source |
| <a id="ramp-crane"></a>`ramp-crane` | as `ramp-orbit` | cranes up to `--elevation` (60) once frozen | — | needs a 4× source |
| <a id="vertical-arc"></a>`vertical-arc` | frozen | elevation 0 → `--elevation` (60); `--pull-back` | — | |
| <a id="diagonal-arc"></a>`diagonal-arc` | frozen | orbit −A → +A (45) while rising to `--elevation` (30) | — | |
| <a id="spiral"></a>`spiral` | frozen | swings A (60) while pushing in `--push` (0.4) and rising 6° | — | |
| <a id="rise"></a>`rise` | frozen | rises `--height` m (0.85× subject distance), pulls back, tilts down ≤ 40° | — | |
| <a id="lift-off"></a>`lift-off` | frozen / normal / slow (`--time`) | climbs `--height` m (2.5× subject distance, 10–50 m), pulls back, looks at the subject | 1 → 0.7 | name the venue in the caption |
| <a id="dolly-zoom"></a>`dolly-zoom` | frozen at `--frame`, then plays the last 40 frames | pulls back to `--zoom`× (3.6) the subject distance | zooms in to keep the subject's size | needs ≥ 12 real frames after `--frame` |

### Lens (`spacetimer/apps/lens.py`)

| App | Time | Lens | Outputs |
|---|---|---|---|
| <a id="zoom-out"></a>`zoom-out` | `--time normal` (default), `freeze-play` (frozen at `--frame` for the first half), `freeze`, `slow`, `freeze-resume`, `reverse` | 1 → `--zoom` (0.25 = 4× the field of view); `--curve exp` (default), `ease` or `constant` (one lens for the whole clip, e.g. `--zoom 0.6` or `--zoom 1.5`) | `final.mp4` |
| <a id="breathing-lens"></a>`breathing-lens` | normal | 1 → `--zoom` (0.55) → 1, twice | `final.mp4` |
| <a id="step-zoom"></a>`step-zoom` | normal | 1 → 0.63 → 0.4 → 0.25 in three quick steps with holds | `final.mp4` |
| <a id="teleport"></a>`teleport` | as `zoom-out` | 1 → 0.25 | `final.mp4` (all captions one after another) + `final_teleport_<i>.mp4` |
| <a id="any-aspect"></a>`any-aspect` | normal | constant `--zoom` (0.5625): the field of view grows so a portrait or square crop keeps the whole subject | `final_9x16.mp4`, `final_1x1.mp4` (`--to`), `compare_<aspect>.mp4` (a plain crop of the input at true scale beside ours), `final.mp4` (the full generation) |

At 480p a 9:16 crop of a 16:9 generation is 260 × 464 pixels (the generation is 832 × 464): the released models are 480p models.

### Video tools (`spacetimer/apps/video_tools.py`)

| App | What changes | Outputs |
|---|---|---|
| <a id="stereo"></a>`stereo` | the camera moves `--baseline` m (0.065) to the right: the right eye; the input is the left eye | `final.mp4` (side by side, left \| right), `final_anaglyph.mp4` (red-cyan), `final_wiggle.mp4` (eyes alternate) |
| <a id="stabilize"></a>`stabilize --mode lock` | locked tripod: the clip's mean viewing direction, horizon leveled, mean position | `final.mp4`, `final_compare.mp4` (input \| ours) |
| `stabilize --mode calm` | the camera path smoothed over `--sigma` s (0.67); corrections up to 10° | same |
| `stabilize --mode horizon` | roll leveled to the estimated vertical; corrections up to 20° | same |
| <a id="subject-lock"></a>`subject-lock` | the camera turns to keep the subject where it is in `--frame`; give `--mask` to follow a moving subject (`--point` locks a static point of the scene) | same |

Stabilized frames keep the whole frame: what moves into view is generated rather than cropped away. Fast hand shake is
reduced, not always removed.

### Cinematic (`spacetimer/apps/cinematic.py`)

| App | Camera | Outputs |
|---|---|---|
| <a id="side-view"></a>`side-view` | a second operator `--angle`° (30) round the subject, following it | `final.mp4` |
| <a id="high-view"></a>`high-view` | raised `--elevation`° (30) above the subject, lens 0.85 | `final.mp4` |
| <a id="close-up"></a>`close-up` | dolly-in 50% + zoom 1.5× with a 10° arc, subject centered | `final.mp4` |
| <a id="dolly-out"></a>`dolly-out` | straight back 2.5× the subject distance, rising 0.2× | `final.mp4` |
| <a id="drone-pullback"></a>`drone-pullback` | rises 3× and backs off 1× the subject distance, looking at it, lens 1 → 0.5 | `final.mp4` |
| <a id="multi-angle"></a>`multi-angle` | wide (lens 0.6), side, high; with a 4× source also a ×0.25 replay orbiting `--frame` | `final.mp4` (input, wide, side, high, each a quarter of the clip on one timeline, then the replay), `final_<camera>.mp4` |
| <a id="split-screen"></a>`split-screen` | side and high | `final.mp4` (input on top, the two angles below) |
| <a id="hype-cam"></a>`hype-cam` | holds and 4–5-frame whips between front, high 45°, low, two sides and a push-in | `final.mp4` |
| <a id="look-behind"></a>`look-behind` | pans 180° in place; after about 60° nothing of the input is in view, so the caption decides what is behind | `final.mp4` |

### Eraser (`spacetimer/apps/eraser.py`)

<a id="eraser"></a>

`eraser --mask mask.mp4 --caption "…without the object…"` blacks the masked object (dilated by
`--dilate` px, 16) out of the input, gives its tokens no correspondence and swings the camera `--angle`° (20) away from
the input view, so Spacetimer fills the hole. Include the object's shadow in the mask. Outputs `final.mp4` and
`final_compare.mp4`.

## Limits

- **Generated content.** Everything the input never showed is generated and can hold invented objects, people or
  garbled text, especially at wide angles (> 60°), large zoom-outs and high cranes. Try another `--seed`, a smaller
  angle or a different `--frame`.
- **Fast motion.** A frozen instant keeps the input's motion blur.
- **Camera following the subject.** When the input camera tracks the subject, the background behind it is never seen,
  so large orbits must generate more.
- **Resolution, length, aspect.** The applications generate 81 frames at 480p in the input's aspect ratio. Longer videos: use `--start` or `--span all`; other aspects: `any-aspect`.
- **Audio.** Outputs have no audio.

## Less reliable features

- `eraser` often leaves artifacts, such as a dark shape where the object was.
- `look-behind`: pans settle early, and what is behind the camera is invented.
- `hype-cam`: fast whips can smear.
- Very wide arcs (beyond about 70°) show more invented content.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `uses fractional source times` | Give `--x4 FILE` or `--interpolate rife --rife-dir DIR` / `--interpolate ffmpeg`. |
| `no depth at the subject point` | Move `--point` onto the subject, or give `--mask`. |
| The subject drifts out of frame during an orbit | Put `--point` (or `--mask`) on the subject; the default is the frame center. |
| `facebook/VGGT-Omega is a gated model` | Request access on Hugging Face (manual approval) and run `hf auth login` in the activated environment. |
| `the geometry step needs the --builder packages` | Run `./install.sh --builder`. |
| A Hugging Face download hangs | Run `export HF_HUB_DISABLE_XET=1` and try again. |
| Out of GPU memory | Use `--model nano` or more `--gpus`, as the README Hardware table gives for your GPUs. |
