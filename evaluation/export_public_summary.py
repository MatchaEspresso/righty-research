#!/usr/bin/env python3
"""Export a frozen, privacy-safe pilot artifact without participant media or identifiers."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import evaluate


DATASET_ID = "pilot-001"
PUBLIC_VARIANTS = tuple(evaluate.VARIANTS)
PUBLIC_PROVIDERS = tuple(evaluate.PROVIDERS)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="evaluation/labels.csv")
    parser.add_argument("--run", help="Defaults to the labeled capture session's run.json")
    parser.add_argument("--report", help="Defaults to report.json beside the selected run")
    parser.add_argument("--calibration", default="evaluation/config/calibration.json")
    parser.add_argument("--output", default="evaluation/results/pilot-001.predictions.json")
    return parser.parse_args()


def public_decision(prediction: dict[str, Any] | None, provider: str, variant: str) -> dict[str, Any]:
    if prediction is None:
        return {
            "provider": provider,
            "variant": variant,
            "verdict": "missing",
            "raw_shift_sw": None,
            "filtered_shift_sw": None,
            "abstention_reasons": [],
            "valid_baseline_samples": 0,
            "valid_motion_samples": 0,
            "baseline_coverage": 0.0,
            "motion_coverage": 0.0,
        }
    decision = prediction["decision"]
    return {
        "provider": provider,
        "variant": variant,
        "verdict": decision["verdict"],
        "raw_shift_sw": decision.get("rawShiftSW"),
        "filtered_shift_sw": decision.get("filteredShiftSW"),
        "abstention_reasons": decision.get("abstentionReasons", []),
        "valid_baseline_samples": decision.get("validBaselineSamples", 0),
        "valid_motion_samples": decision.get("validMotionSamples", 0),
        "baseline_coverage": decision.get("baselineCoverage", 0.0),
        "motion_coverage": decision.get("motionCoverage", 0.0),
    }


def provider_matches(
    labels: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> tuple[dict[tuple[str, str], dict[str, Any] | None], int]:
    pairs, extras = evaluate.match(labels, predictions)
    return {
        (label["clip_id"], label["shot_id"]): prediction
        for label, prediction in pairs
    }, len(extras)


def public_runtime(run: dict[str, Any]) -> dict[str, Any]:
    frames = run.get("frames", [])
    runtime = run.get("runtime", {})
    return {
        "execution_kind": runtime.get("executionKind"),
        "analysis_interval_ms": runtime.get("analysisIntervalMs"),
        "processed_video_ms": runtime.get("processedVideoMs"),
        "wall_clock_ms": runtime.get("wallClockMs"),
        "frames_processed": runtime.get("framesProcessed", len(frames)),
        "availability_counts": {
            "vision_2d": sum(bool(frame.get("vision2D", {}).get("available")) for frame in frames),
            "vision_3d": sum(bool(frame.get("vision3D", {}).get("available")) for frame in frames),
        },
        "dropped_frames_max": max((frame.get("droppedFrames", 0) for frame in frames), default=0),
        "latency_ms": {
            "vision_2d": [frame["vision2DMs"] for frame in frames],
            "vision_3d": [frame["vision3DMs"] for frame in frames],
            "paired_total": [frame["totalAnalysisMs"] for frame in frames],
        },
    }


def sanitized_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    dataset = {
        key: value
        for key, value in calibration.get("dataset", {}).items()
        if key != "clip_ids"
    }
    return {
        "dataset": {"dataset_id": DATASET_ID, **dataset},
        "method": calibration.get("method", {}),
        "recommended": calibration.get("recommended", {}),
        "rows": calibration.get("rows", []),
    }


def build_summary(
    labels_path: Path,
    run_path: Path,
    report_path: Path,
    calibration_path: Path,
) -> dict[str, Any]:
    labels = evaluate.read_labels(labels_path)
    run = json.loads(run_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    predictions = run.get("predictions", [])

    matches: dict[tuple[str, str], dict[tuple[str, str], dict[str, Any] | None]] = {}
    unmatched_event_counts: dict[str, int] = {}
    for provider in PUBLIC_PROVIDERS:
        for variant in PUBLIC_VARIANTS:
            group = [
                prediction for prediction in predictions
                if prediction.get("provider") == provider and prediction.get("variant") == variant
            ]
            matched, extras = provider_matches(labels, group)
            matches[(provider, variant)] = matched
            unmatched_event_counts[f"{provider}:{variant}"] = extras

    attempts = []
    for order, label in enumerate(labels, start=1):
        key = (label["clip_id"], label["shot_id"])
        outputs = [
            public_decision(matches[(provider, variant)][key], provider, variant)
            for provider in PUBLIC_PROVIDERS
            for variant in PUBLIC_VARIANTS
        ]
        event_states = {output["verdict"] != "missing" for output in outputs}
        if len(event_states) != 1:
            raise ValueError(f"shared event state diverged for anonymized attempt {order}")
        attempts.append({
            "attempt_id": f"attempt-{order:03d}",
            "calibration_order": order,
            "label": {
                "usable": label["usable"],
                "target": (
                    "head_shift" if label["head_shift"] else "no_shift"
                ) if label["usable"] else None,
                "failure_reason": label.get("failure_reason") or None,
            },
            "event_detected": event_states.pop(),
            "outputs": outputs,
        })

    failure_reasons = Counter(
        label.get("failure_reason") for label in labels
        if not label["usable"] and label.get("failure_reason")
    )
    summary = {
        "schema_version": 1,
        "dataset_id": DATASET_ID,
        "frozen": True,
        "license": "MIT",
        "privacy": {
            "contains_participant_media": False,
            "contains_pose_coordinates": False,
            "contains_capture_timestamps": False,
            "omitted": [
                "participant identity",
                "source clip and shot identifiers",
                "media paths and URLs",
                "capture date and location metadata",
                "frame timestamps",
                "pose coordinates",
                "notes and operating-system build",
            ],
        },
        "dataset": {
            "attempts": len(labels),
            "usable": sum(label["usable"] for label in labels),
            "head_shift": sum(label["usable"] and label["head_shift"] for label in labels),
            "no_shift": sum(label["usable"] and not label["head_shift"] for label in labels),
            "unreliable": sum(not label["usable"] for label in labels),
            "failure_reasons": dict(sorted(failure_reasons.items())),
        },
        "selection_examples": {
            "first_no_shift": next(
                (
                    attempt["attempt_id"] for attempt in attempts
                    if attempt["label"]["target"] == "no_shift"
                ),
                None,
            ),
            "first_head_shift": next(
                (
                    attempt["attempt_id"] for attempt in attempts
                    if attempt["label"]["target"] == "head_shift"
                ),
                None,
            ),
        },
        "calibration": sanitized_calibration(calibration),
        "reported_metrics": report.get("rows", []),
        "unmatched_event_counts": unmatched_event_counts,
        "runtime": public_runtime(run),
        "attempts": attempts,
    }
    validate_privacy(summary, labels)
    return summary


def validate_privacy(summary: dict[str, Any], labels: list[dict[str, Any]]) -> None:
    serialized = json.dumps(summary, sort_keys=True).lower()
    forbidden = {
        "/users/",
        "timothy",
        ".mp4",
        ".mov",
        "video_url",
        "operatingsystem",
    }
    forbidden.update(label["clip_id"].lower() for label in labels)
    forbidden.update(label["shot_id"].lower() for label in labels)
    found = sorted(value for value in forbidden if value and value in serialized)
    if found:
        raise ValueError(f"public summary contains forbidden source identifiers: {found}")


def main() -> None:
    args = arguments()
    labels_path = Path(args.labels)
    labels = evaluate.read_labels(labels_path)
    clip_ids = sorted({label["clip_id"] for label in labels})
    if args.run:
        run_path = Path(args.run)
    elif len(clip_ids) == 1:
        run_path = Path("evaluation/runs") / clip_ids[0] / "run.json"
    else:
        raise ValueError("--run is required when labels contain multiple capture sessions")
    report_path = Path(args.report) if args.report else run_path.with_name("report.json")
    summary = build_summary(
        labels_path,
        run_path,
        report_path,
        Path(args.calibration),
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {len(summary['attempts'])} anonymized attempts to {output}")


if __name__ == "__main__":
    main()
