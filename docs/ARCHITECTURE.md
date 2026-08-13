# Righty architecture

Righty is one native iPhone application plus a local, deterministic evaluation system. The prototype question is narrow: **did the shooter's head shift right relative to the torso during the gather-to-set window, and is the estimate trustworthy enough to use?**

## Current system

```mermaid
flowchart LR
    Camera["Front-angle iPhone camera"] --> Runner["AppleVisionPoseRunner"]
    Runner --> V2["Vision 2D samples"]
    Runner --> V3["Vision 3D samples"]
    V2 --> Phase["2D wrist-phase shot detector"]
    Phase --> Window["Shared shot window"]
    V2 --> Eval2["2D median filter + gates"]
    V3 --> Eval3["3D median filter + gates"]
    Window --> Eval2
    Window --> Eval3
    Eval2 --> Threshold2["2D threshold: 0.043 SW"]
    Threshold2 --> Feedback["Live feedback authority"]
    Eval3 --> Shadow["Evaluation-only comparison"]
    Eval2 --> Capture["DEBUG evaluation capture"]
    Eval3 --> Capture
```

Both providers see the same sampled frames and share the same 2D wrist-defined event window. They do **not** share a calibrated decision boundary anymore: the coordinate systems have materially different score scales.

## Provider roles

| Provider | Runtime role | Feedback authority | Threshold |
|---|---|---:|---:|
| Apple Vision 2D | Configured feedback primary | Yes | `0.043` shoulder widths |
| Apple Vision 3D | Shadow/evaluation | No | No configured calibrated threshold |

`primaryProvider` remains `.vision2D`, so a 3D decision cannot create user-facing feedback. The legacy shared `0.08` setting remains decodable for old frozen traces; new configurations carry a 2D-specific calibrated threshold.

## Evaluation path

```mermaid
flowchart LR
    Video["Phone video"] --> Labeler["Blind shot labeler"]
    Labeler --> Clips["63 review clips"]
    Labeler --> Labels["Manual labels.csv"]
    Clips --> Batch["Paired Swift batch evaluator"]
    Batch --> Frozen["Frozen provider scores"]
    Labels --> Score["Metric and failure-case scorer"]
    Frozen --> Score
    Frozen --> Calibrate["Randomized threshold calibration"]
    Labels --> Calibrate
    Score --> Dashboard["Evaluation Lab"]
    Calibrate --> Dashboard
```

The local dashboard never substitutes a browser model for the native pipeline. It compiles and runs the same Swift pose extraction and decision code used by the iOS target.

## Recommended prototype boundary

Keep the current prototype architecture simple:

1. Ship Vision 2D as the only feedback authority.
2. Keep Vision 3D visible in evaluation results, but do not claim it improves decisions.
3. Keep calibration artifacts versioned and raw run outputs ignored.
4. Do not add more coaching outputs, cameras, LiDAR, YOLO, or clip-sharing scope.

The next performance change should be a release/evaluation feature flag that disables the 3D request outside evaluation sessions. That should reduce live latency and power use, but it is intentionally not enabled yet because the agreed MVP still compares two live providers.

## Known architecture gap

The current pose-confidence gates are not an attempt-validity model. A stable pose can still come from an incomplete basketball attempt or the wrong person. That is why threshold calibration can improve shifted/no-shift classification without fixing unsafe feedback on unreliable clips. A future rejection layer needs explicit attempt completeness and subject-consistency signals rather than progressively stricter pose thresholds alone.
