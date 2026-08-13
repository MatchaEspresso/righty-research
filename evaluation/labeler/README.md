# Righty shot labeler

This is a local, blind ground-truth tool for the current Righty MVP. It does four things:

1. Uses Apple Vision 2D pose and the same wrist-phase rule as the iPhone app to propose basketball attempts.
2. Makes a separate, browser-compatible H.264 clip for every proposed attempt (2 seconds before the detected set point and 1 second after).
3. Lets a reviewer correct boundaries, remove false detections, and add missed attempts.
4. Writes the MVP ground truth to `evaluation/labels.csv` without showing model predictions.

## Run

From the repository root:

```sh
python3 evaluation/labeler/server.py
```

The browser opens at <http://127.0.0.1:8765>. Click **Import phone video** and choose the video in Finder. Detection can take roughly as long as the video on an Apple Silicon Mac; clip creation follows automatically.

On a Mac, you can instead double-click `Open Righty Labeler.command` in the project folder. Do not open `static/index.html` directly: that is only the page source and cannot process videos without the local helper. If you do open it, its import button now switches you back to the running local app.

You can also import a known path from the terminal:

```sh
python3 evaluation/labeler/server.py --video /absolute/path/to/todays-video.mov
```

Requirements: macOS with Apple Vision, Xcode command-line tools, `ffmpeg`, and `ffprobe`. No Python packages or cloud upload are required.

## Labels

- `usable`: whether a person can fairly judge the attempt from this clip.
- `head_shift`: for usable attempts only, whether the head shifted right relative to the torso between gather and set point.
- `failure_reason`: required for unusable attempts.
- `notes`: optional reviewer context.

**Download clips** creates a ZIP containing `01_no_right_shift` followed by `02_right_shift`, plus a CSV for the exported usable attempts. Unusable and unlabeled attempts are omitted and counted in the included README.

Shortcuts: `Space` plays/pauses, `←`/`→` navigate, `1` selects no shift, `2` selects shifted right, and `3` selects unusable.

The generated videos and manifests live under ignored `evaluation/captures/`. Deleting a false detection removes its generated chunk and any label for that candidate. The original phone video is never modified.
