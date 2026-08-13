# Righty Evaluation Lab

This is the local evaluation interface for the two Apple Vision pipelines already in the iOS app:

- `vision_2d`: image-plane head offset normalized by shoulder width.
- `vision_3d`: camera-relative 3D head offset normalized by shoulder width.

Both providers replay the same labeled review clips and use the same shot window, temporal filter, and confidence-gate rules. Their decision thresholds are provider-specific because the 2D and 3D score scales are not interchangeable. The dashboard runs four deterministic variants per provider: raw, filter only, gates only, and full.

## Run

From the repository root:

```sh
python3 evaluation/dashboard/server.py
```

Or double-click `Open Righty Evaluation.command` on macOS. The interface opens at <http://127.0.0.1:8766>.

Click **Run both pipelines** to compile the shared Swift evaluator, replay every labeled shot clip through Apple Vision 2D and 3D, and build the report. Generated traces and reports stay under the ignored `evaluation/runs/` directory.

The first complete replay can take several minutes because both Vision requests run on every sampled frame. Progress is shown per attempt and the job keeps running if the browser tab is refreshed.

## What the dashboard reports

- Balanced, selective, and end-to-end accuracy.
- Usable feedback coverage and usable abstention rate.
- Rejection coverage on manually labeled unreliable clips.
- Unsafe feedback counts and linked failure-case video.
- Vision 2D/3D p50 and p95 latency, provider availability, and replay throughput.
- Eight ablation rows: 2 providers × raw/filter-only/gates-only/full.
- Deterministic calibration summary from 2,000 randomized stratified splits.

Latency and throughput in this interface are macOS offline-replay measurements. For iPhone serving latency, live FPS, and dropped frames, import the app's DEBUG evaluation traces instead of treating Mac replay numbers as device measurements.

The configured 2D threshold is calibrated separately with `evaluation/optimize_thresholds.py`. See `docs/EVALUATION.md`; the final threshold uses all usable shots, while randomized train/test splits are reported only as a stability check.
