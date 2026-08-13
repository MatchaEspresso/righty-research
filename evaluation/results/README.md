# Frozen public pilot artifact

[`pilot-001.predictions.json`](pilot-001.predictions.json) is the privacy-safe, machine-readable record behind the metrics reported in the repository README.

It contains:

- 63 stable anonymous attempt IDs in the original calibration order;
- manual usable, head-shift/no-shift, and failure-reason labels;
- event-detection state;
- all eight provider/ablation outputs;
- raw and filtered shoulder-width-normalized scores;
- verdicts, abstention reasons, coverage, and valid-sample counts;
- randomized calibration and bootstrap summaries;
- aggregate report rows;
- anonymized latency samples and runtime totals.

It does not contain participant media, pose coordinates, source clip or shot IDs, file paths, URLs, capture timestamps, dates, notes, location metadata, or an operating-system build string.

The artifact is sufficient to independently recompute classification, coverage, rejection, event-detection, ablation, threshold, latency, and throughput metrics. Exact native pose extraction still requires the private capture bundle, which is intentionally not distributed.

Maintainers with the private run can regenerate the frozen artifact with:

```sh
python3 evaluation/export_public_summary.py
```

The exporter fails if a source clip ID, shot ID, path, media extension, or other blocked identifier survives serialization.
