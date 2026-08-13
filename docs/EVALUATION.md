# Evaluation and calibration

## Dataset

The current calibration dataset contains one front-angle recording session:

- 63 labeled candidate attempts.
- 36 usable attempts: 26 head-shift and 10 no-shift.
- 27 unreliable attempts: 24 incomplete attempts and 3 multiple-person cases.

The shooter changed shot type during the recording. Because chronological order is not an independent task split, threshold validation uses repeated **stratified random** train/test splits. The final threshold still uses all usable shots, as intended for this small calibration dataset.

## Threshold procedure

Run:

```sh
python3 evaluation/optimize_thresholds.py \
  --labels evaluation/labels.csv \
  --run evaluation/runs/SESSION_ID/run.json \
  --output evaluation/config/calibration.json
```

The process is deterministic:

1. Freeze Vision outputs once; threshold search never reruns or changes pose inference.
2. For each provider and ablation variant, enumerate score midpoints as candidate thresholds.
3. Select the final threshold on all usable shots by balanced accuracy, then accuracy, then proximity to the legacy `0.08` boundary.
4. Run 2,000 stratified randomized 70/30 train/test splits as a stability check.
5. Run 2,000 class-stratified bootstrap samples to expose threshold uncertainty.

Seed: `20260804`.

## Result

### Vision 2D full pipeline

- Final configured threshold: **`0.043` shoulder widths**.
- Exact all-data midpoint: `0.0426074983`.
- All-data balanced accuracy: **81.2%**, up from 67.7% at `0.08`.
- All-data accuracy: **86.1%**.
- Head-shift recall: **92.3%**.
- No-shift recall: **70.0%**.
- Mean within-session randomized test-fold balanced accuracy: **75.4%**, versus 67.0% for `0.08`.
- The randomized tuned threshold beat `0.08` in **76.6%** of splits.
- Random-split selected threshold: median `0.0426`, p10 `0.0383`, p90 `0.0426`.

Filtering and gates share the same usable-shot scores as filter-only because no usable samples were rejected. With recalibration, the filtered/full score is better than the unfiltered optimum on this dataset.

### Vision 3D full pipeline

- Descriptive all-data optimum: `0.0384`.
- All-data balanced accuracy: 55.8%.
- Mean within-session randomized test-fold balanced accuracy after tuning: 43.8%.
- Unchanged all-no-shift baseline: 50.0%.

Vision 3D therefore remains evaluation-only. Its same-data optimum is reported for reproducibility but is **not configured for feedback**.

## Safety result is separate

Classification calibration does not improve rejection behavior. In the completed full-pipeline run, both providers rejected only 2 of 27 unreliable labels and produced feedback on 23 of them. Most unreliable labels are incomplete attempts, which can still contain a stable, high-confidence pose.

Do not present the current confidence gates as a solved safety system. The next rejection experiment needs features for attempt completeness, subject continuity, and multiple-person ambiguity, plus additional failure types such as occlusion, out-of-frame subjects, camera motion, and wrong angles.

## Privacy-safe public evidence

[`evaluation/results/pilot-001.predictions.json`](../evaluation/results/pilot-001.predictions.json) freezes all 63 anonymous labels and all eight provider/ablation outputs, including scores, verdicts, abstention reasons, coverage, calibration order, and anonymized runtime samples. It omits participant media, pose coordinates, source identifiers, paths, URLs, capture timestamps, dates, notes, and operating-system metadata. See the [artifact documentation](../evaluation/results/README.md) for the complete privacy contract.

## Interpretation limits

- One recording session and one primary shooter.
- One human annotator and no inter-rater agreement measurement.
- Shot types are not stored in the CSV, so randomization distributes order but cannot explicitly stratify by stationary/pull-up/three-point category.
- Candidate windows originated from the same 2D wrist-phase proposal system; shot-event recall is not fully independent unless missed attempts were manually added.
- Dashboard latency is macOS offline replay, not iPhone serving latency.

The next independent recording should be treated as a genuine locked test: do not change `0.043` after viewing its labels and predictions.
