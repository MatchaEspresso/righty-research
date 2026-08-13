# Righty

**A native iOS research prototype for deciding when real-time basketball pose feedback can be trusted.**

Righty studies a deliberately narrow question: can an on-device pose pipeline detect a shooter's rightward head shift during the gather-to-set phase—and abstain when its evidence is unreliable?

The project pairs one live iPhone application with a deterministic evaluation system. Apple Vision 2D and Apple Vision 3D process the same front-angle frames, emit a common schema, share one shot window, and are evaluated against manual labels under four ablations. Vision 2D is currently the only provider allowed to produce feedback; the current Vision 3D feature pipeline remains a measured negative comparison.

> **Research status:** exploratory pilot from one session, one primary shooter, and one annotator—not a peer-reviewed result or a validated coaching, safety, or medical system. The current classifier improved after same-session calibration, but its rejection layer is not yet reliable enough for broad deployment.

## Anonymized example

![An anonymized side-by-side comparison of a stationary shot without head shift on the left and a stationary shot with head shift on the right](docs/assets/head-shift-comparison.gif)

The left panel is the first usable no-shift attempt and the right panel is the first usable head-shift attempt in the original label order. Both are stationary shots from the same front view. Faces are blurred, audio is removed, and no clip or shot identifier is embedded. The frozen Vision 2D scores are `0.041 SW` and `0.136 SW` against the configured `0.043 SW` boundary.

The selection and anonymization are reproducible with [`scripts/create-anonymized-comparison.py`](scripts/create-anonymized-comparison.py) when the private capture bundle, OpenCV, and FFmpeg are present.

## Thirty-second result

The pilot contains 63 manually reviewed candidate attempts from one front-angle recording session. Of these, 36 were usable for head-shift classification and 27 were marked unreliable.

| Finding | Result |
|---|---:|
| Vision 2D configured threshold | **0.043 shoulder widths** |
| Vision 2D balanced accuracy on all 36 usable attempts | **81.2%** |
| Vision 2D mean within-session test-fold balanced accuracy | **75.4%** |
| Legacy `0.08` mean within-session test-fold balanced accuracy | 67.0% |
| Vision 2D head-shift / no-shift recall | 92.3% / 70.0% |
| Current Vision 3D feature pipeline, mean test-fold balanced accuracy | 43.8% |
| Unreliable attempts explicitly rejected | **2 of 27** |
| Unreliable attempts that still received feedback | **23 of 27** |

The result supports using the filtered 2D signal as the prototype's feedback authority. It does **not** support deploying Vision 3D classification or claiming that pose-confidence gates alone make the feedback trustworthy.

## Research questions and outcomes

1. **Can a shared, provider-neutral decision layer compare Apple Vision 2D and 3D fairly?** Yes mechanically: both providers see the same sampled frames, use the same 2D-wrist-defined shot window, and emit the same `head_shift`, `no_shift`, or `abstain` outcome schema.

2. **Does temporal filtering improve the 2D decision?** In this pilot, yes. At the configured threshold, the filtered 2D variants reached 81.2% balanced accuracy, compared with 63.1% for unfiltered variants. With each variant separately recalibrated, the same-data optima were 81.2% and 78.1%, respectively. This needs confirmation on an independent session.

3. **Do the current confidence gates establish a useful trust boundary?** No. Gates rejected only 7.4% of unreliable attempts and did not change usable-shot classification. Stable pose geometry can still come from an incomplete attempt or the wrong person.

4. **Does the current Apple Vision 3D head-shift feature pipeline improve classification?** Not in this pilot. Its tuned within-session test-fold balanced accuracy was 43.8%, below the unchanged 50% all-no-shift baseline. The same-data optimum is retained only for reproducibility and is not configured for feedback.

## System architecture

The iPhone's rear wide-angle camera is physically placed in front of the shooter. “Front angle” describes the view; it does not mean the lower-quality selfie camera.

```mermaid
flowchart LR
    Camera["Front-angle iPhone video"] --> Runner["Paired Apple Vision runner"]
    Runner --> V2["Vision 2D sample"]
    Runner --> V3["Vision 3D sample"]
    V2 --> Schema["Common pose schema"]
    V3 --> Schema
    V2 --> Event["2D wrist-phase shot detector"]
    Event --> Window["Shared gather-to-set window"]
    Schema --> Eval2["2D filter + gates"]
    Schema --> Eval3["3D filter + gates"]
    Window --> Eval2
    Window --> Eval3
    Eval2 --> Decision2["2D configured threshold: 0.043 SW"]
    Eval3 --> Decision3["3D shadow decision"]
    Decision2 --> Feedback["Speech / haptic feedback"]
    Decision2 --> Capture["DEBUG trace + performance capture"]
    Decision3 --> Capture
    Capture --> Replay["Deterministic replay + ablations"]
    Labels["Manual blind labels"] --> Replay
    Replay --> Report["Metrics, calibration, failure cases"]
```

### Runtime contract

- One camera and one sampled frame stream.
- Independent Apple Vision 2D and 3D requests; one provider failing does not suppress the other.
- One common, shoulder-width-normalized head-offset representation.
- One shared shot event and identical frame indices for both provider decisions.
- Provider-specific decision thresholds because the 2D and 3D score distributions are not interchangeable.
- Vision 2D is the configured feedback authority; there is no automatic fallback to Vision 3D.
- An abstention is silent and can never generate a coaching cue.

For each provider, the decision statistic is:

```text
shiftSW = max(filtered head offset during motion) − median(filtered head offset during baseline)
```

Offsets are normalized by that provider's shoulder width. Both providers emit the same decision object; `provider` is `vision_2d` or `vision_3d`, and `verdict` is `head_shift`, `no_shift`, or `abstain`.

```json
{
  "provider": "vision_2d",
  "rawShiftSW": 0.061,
  "filteredShiftSW": 0.052,
  "verdict": "head_shift",
  "abstentionReasons": [],
  "validBaselineSamples": 4,
  "validMotionSamples": 6,
  "baselineCoverage": 1.0,
  "motionCoverage": 0.86
}
```

## Evaluation design

### Dataset

| Label group | Count |
|---|---:|
| Usable: head shift | 26 |
| Usable: no shift | 10 |
| Unreliable: incomplete attempt | 24 |
| Unreliable: multiple people | 3 |
| **Total** | **63** |

Shot styles changed during the recording: early shots were stationary, while later shots included right-dribble pull-ups and stationary three-pointers. A chronological split would therefore confound shot type with split membership. Validation uses 2,000 deterministic, class-stratified random 70/30 splits with seed `20260804`. Because the pilot is small, the final configured threshold is selected using all 36 usable attempts; randomized splitting is a stability check, not the final selector.

Shot type was not recorded in the current CSV, so the split cannot explicitly stratify by stationary, pull-up, and three-point categories. Future data collection will add that field.

### Threshold calibration

Labels are completed before predictions are inspected. For each provider and ablation variant, the optimizer then freezes model output, enumerates score midpoints, and selects by:

1. balanced accuracy;
2. ordinary accuracy;
3. proximity to the legacy `0.08` boundary.

It then runs 2,000 randomized validation splits and 2,000 class-stratified bootstrap samples. The exact 2D all-data optimum is `0.0426074983`; the app uses the rounded, versioned value `0.043`.

### Ablation matrix

Every provider is evaluated under the same four variants:

| Variant | Temporal median filter | Confidence gates |
|---|---:|---:|
| `raw` | Off | Off |
| `filter_only` | On | Off |
| `gates_only` | Off | On |
| `full` | On | On |

## Results

### Provider comparison

| Full pipeline | Balanced accuracy | Accuracy | Head-shift recall | No-shift recall | Usable coverage | Role |
|---|---:|---:|---:|---:|---:|---|
| Apple Vision 2D at `0.043` | **81.2%** | **86.1%** | **92.3%** | 70.0% | 100% | Configured feedback primary |
| Apple Vision 3D at legacy `0.08` | 50.0% | 27.8% | 0.0% | 100% | 100% | Evaluation only |

The current Vision 3D feature pipeline's descriptive same-data optimum was `0.0384` with 55.8% balanced accuracy. Tuning did not survive randomized validation, so that boundary is not configured for feedback.

### Vision 2D ablation

| Variant | Balanced accuracy | Selective accuracy | Unreliable rejection | Unsafe feedback on 27 unreliable attempts |
|---|---:|---:|---:|---:|
| `raw` | 63.1% | 77.8% | 0.0% | 25 |
| `filter_only` | **81.2%** | **86.1%** | 0.0% | 25 |
| `gates_only` | 63.1% | 77.8% | 7.4% | 23 |
| `full` | **81.2%** | **86.1%** | 7.4% | 23 |

Filtering is the useful component in the current classification pipeline. The existing gates marginally reduce unsafe feedback but fall far short of a defensible rejection system.

### Event detection and runtime observability

- Shared shot-event detector: 61/63 events found, 96.8% recall and 100% precision on the labeled candidate set.
- Offline replay throughput: 9.34 effective processed FPS with a 0% dropped-frame rate.
- Vision 2D latency: 6.6 ms p50 / 12.0 ms p95.
- Vision 3D latency: 92.3 ms p50 / 96.6 ms p95.
- Paired total analysis latency: 100.2 ms p50 / 107.3 ms p95.

Candidate windows originated from the same 2D wrist-phase proposal system, so event-detection metrics are not fully independent. The latency measurements come from deterministic macOS offline replay, not production iPhone serving. They are useful for pipeline comparison but should not be presented as on-device latency.

## Failure cases and trust boundary

The primary unresolved research problem is not skeleton extraction; it is attempt validity.

The current gates check pose availability, joint confidence, temporal coverage, minimum samples, and implausible offset jumps. They can reject missing or unstable geometry, but they cannot determine whether:

- the shooter completed a basketball attempt;
- the tracked pose still belongs to the intended shooter;
- another person has become the dominant pose;
- the camera angle or motion invalidates the learned boundary.

The next rejection layer should model attempt completeness, subject continuity, multi-person ambiguity, framing, and camera motion explicitly. New data should include occlusion, partial framing, abrupt turns, moving cameras, and wrong-angle examples—not only clean makes and misses.

## Reproducibility

Requirements: macOS, Xcode with the iOS 18 SDK, XcodeGen, Swift, and Python 3. The evaluation utilities otherwise use the Python standard library.

### Run the repository checks

```sh
./scripts/verify-mvp.sh
```

### Launch the blind labeling tool

```sh
python3 evaluation/labeler/server.py
```

### Run both native pipelines and inspect every case

```sh
python3 evaluation/dashboard/server.py
```

### Recompute the deterministic threshold artifact

```sh
python3 evaluation/optimize_thresholds.py \
  --labels evaluation/labels.csv \
  --run evaluation/runs/SESSION_ID/run.json \
  --output evaluation/config/calibration.json
```

The labeling and dashboard servers are local review interfaces; they do not replace the native model with a browser implementation. The batch evaluator compiles and runs the same Swift pose and decision code used by the iOS target.

Raw participant video and generated replay outputs are intentionally ignored for privacy and repository size. Versioned source, labels, configuration, tests, and the calibration summary document the experiment. Reproducing the exact pilot replay additionally requires the private capture bundle; new sessions can be collected through the DEBUG evaluation capture path.

### Privacy-safe frozen predictions

[`evaluation/results/pilot-001.predictions.json`](evaluation/results/pilot-001.predictions.json) contains all 63 anonymous labels and all eight provider/ablation outputs, plus aggregate calibration and anonymized runtime samples. It is sufficient to recompute the reported classification, coverage, rejection, event-detection, ablation, threshold, latency, and throughput metrics without participant media or source identifiers. See the [artifact documentation](evaluation/results/README.md) for its privacy contract.

## Repository map

| Path | Purpose |
|---|---|
| [`ios/RightyLive`](ios/RightyLive) | Native SwiftUI app, paired Vision runner, decision engine, feedback, and DEBUG capture |
| [`evaluation/labeler`](evaluation/labeler) | Blind review interface for boundaries, outcomes, and unusable reasons |
| [`evaluation/dashboard`](evaluation/dashboard) | Native batch replay, eight ablations, metrics, and clip-level failure review |
| [`evaluation/optimize_thresholds.py`](evaluation/optimize_thresholds.py) | Deterministic threshold search, randomized validation, and bootstrap analysis |
| [`evaluation/config/calibration.json`](evaluation/config/calibration.json) | Versioned calibration method and selected provider roles |
| [`evaluation/results`](evaluation/results) | Privacy-safe frozen predictions and runtime evidence |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Detailed runtime and evaluation architecture |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Metric definitions, calibration results, and interpretation limits |

## Scope

Righty intentionally excludes YOLO comparison, LiDAR/AVDepthData, multicamera reconstruction, knee or torso coaching, and user-facing clip sharing. The research contribution is the evaluation machinery around one narrow signal: common interfaces, deterministic replay, calibration, ablations, observability, coverage measurement, and explicit accounting for unsafe feedback.

## Research collaboration

This project is most relevant to work in on-device vision, human pose estimation, selective prediction, uncertainty and abstention, sports analytics, and human-centered feedback systems.

The highest-value next studies are:

1. a locked, multi-session test of the frozen `0.043` threshold;
2. participant, shot-style, distance, lighting, and device generalization;
3. an attempt-validity and subject-continuity rejection model;
4. physical-iPhone latency, thermal, power, and sustained-FPS measurement;
5. independent labeling and inter-rater agreement.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Evaluation and threshold calibration](docs/EVALUATION.md)
- [iOS implementation](ios/RightyLive/README.md)
- [Blind labeler](evaluation/labeler/README.md)
- [Evaluation Lab](evaluation/dashboard/README.md)

## License

The source code, documentation, and frozen public summary are available under the permissive [MIT License](LICENSE). Participant source media is not distributed.
