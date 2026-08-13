#!/usr/bin/env python3
"""Calibrate provider decision thresholds from frozen Righty predictions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from pathlib import Path

import evaluate


DEFAULT_SEED = 20260804
DEFAULT_TRIALS = 2_000
DEFAULT_BOOTSTRAPS = 2_000
DEFAULT_TEST_FRACTION = 0.30
BASELINE_THRESHOLD = 0.08


def read_usable_labels(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = []
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if row.get("usable", "").strip().lower() != "true":
                continue
            rows.append({
                **row,
                "start_ms": int(row["start_ms"]),
                "end_ms": int(row["end_ms"]),
                "head_shift": row["head_shift"].strip().lower() == "true",
            })
    return sorted(rows, key=lambda item: (item["clip_id"], item["start_ms"], item["shot_id"]))


def read_run(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def calibration_examples(labels: list[dict], run: dict, provider: str, variant: str) -> list[dict]:
    predictions = [
        item for item in run.get("predictions", [])
        if item["provider"] == provider and item["variant"] == variant
    ]
    pairs, _extras = evaluate.match(labels, predictions)
    examples = []
    for label, prediction in pairs:
        if prediction is None or prediction["decision"]["verdict"] == "abstain":
            continue
        score = prediction["decision"].get("filteredShiftSW")
        if score is None or not math.isfinite(score):
            continue
        examples.append({
            "clip_id": label["clip_id"],
            "shot_id": label["shot_id"],
            "start_ms": label["start_ms"],
            "score": float(score),
            "head_shift": bool(label["head_shift"]),
        })
    return examples


def threshold_candidates(examples: list[dict]) -> list[float]:
    scores = sorted({item["score"] for item in examples})
    if not scores:
        return []
    return [scores[0] - 1e-9, *[(left + right) / 2 for left, right in zip(scores, scores[1:])], scores[-1] + 1e-9]


def threshold_metrics(examples: list[dict], threshold: float) -> dict:
    positives = [item for item in examples if item["head_shift"]]
    negatives = [item for item in examples if not item["head_shift"]]
    true_positive = sum(item["score"] >= threshold for item in positives)
    true_negative = sum(item["score"] < threshold for item in negatives)
    predicted_positive = sum(item["score"] >= threshold for item in examples)
    positive_recall = true_positive / len(positives) if positives else None
    negative_recall = true_negative / len(negatives) if negatives else None
    balanced_accuracy = (
        (positive_recall + negative_recall) / 2
        if positive_recall is not None and negative_recall is not None else None
    )
    correct = true_positive + true_negative
    return {
        "threshold": threshold,
        "count": len(examples),
        "positive_count": len(positives),
        "negative_count": len(negatives),
        "balanced_accuracy": balanced_accuracy,
        "accuracy": correct / len(examples) if examples else None,
        "head_shift_recall": positive_recall,
        "no_shift_recall": negative_recall,
        "head_shift_precision": true_positive / predicted_positive if predicted_positive else None,
        "predicted_positive_rate": predicted_positive / len(examples) if examples else None,
    }


def select_threshold(examples: list[dict], anchor: float = BASELINE_THRESHOLD) -> dict:
    candidates = threshold_candidates(examples)
    if not candidates:
        raise ValueError("no finite, non-abstained calibration scores")
    rows = [threshold_metrics(examples, threshold) for threshold in candidates]
    return max(rows, key=lambda row: (
        row["balanced_accuracy"],
        row["accuracy"],
        -abs(row["threshold"] - anchor),
        -row["threshold"],
    ))


def stratified_split(examples: list[dict], seed: int, test_fraction: float) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    train, test = [], []
    for expected in (False, True):
        group = [item for item in examples if item["head_shift"] is expected]
        rng.shuffle(group)
        test_count = min(len(group) - 1, max(1, round(len(group) * test_fraction)))
        test.extend(group[:test_count])
        train.extend(group[test_count:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def quantile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def summarize(values: list[float]) -> dict:
    return {
        "mean": statistics.fmean(values) if values else None,
        "standard_deviation": statistics.pstdev(values) if len(values) > 1 else 0 if values else None,
        "p10": quantile(values, 0.10),
        "median": quantile(values, 0.50),
        "p90": quantile(values, 0.90),
    }


def repeated_validation(examples: list[dict], *, seed: int, trials: int, test_fraction: float) -> dict:
    selected_thresholds = []
    tuned_balanced = []
    tuned_accuracy = []
    baseline_balanced = []
    wins = ties = 0
    for index in range(trials):
        train, test = stratified_split(examples, seed + index, test_fraction)
        selected = select_threshold(train)
        tuned = threshold_metrics(test, selected["threshold"])
        baseline = threshold_metrics(test, BASELINE_THRESHOLD)
        selected_thresholds.append(selected["threshold"])
        tuned_balanced.append(tuned["balanced_accuracy"])
        tuned_accuracy.append(tuned["accuracy"])
        baseline_balanced.append(baseline["balanced_accuracy"])
        if tuned["balanced_accuracy"] > baseline["balanced_accuracy"]:
            wins += 1
        elif tuned["balanced_accuracy"] == baseline["balanced_accuracy"]:
            ties += 1
    return {
        "seed": seed,
        "trials": trials,
        "test_fraction": test_fraction,
        "split_kind": "repeated_stratified_random",
        "selected_threshold": summarize(selected_thresholds),
        "test_balanced_accuracy": summarize(tuned_balanced),
        "test_accuracy": summarize(tuned_accuracy),
        "baseline_test_balanced_accuracy": summarize(baseline_balanced),
        "beats_baseline_fraction": wins / trials,
        "ties_baseline_fraction": ties / trials,
    }


def bootstrap_thresholds(examples: list[dict], *, seed: int, trials: int) -> dict:
    rng = random.Random(seed)
    groups = {
        expected: [item for item in examples if item["head_shift"] is expected]
        for expected in (False, True)
    }
    thresholds = []
    balanced = []
    for _ in range(trials):
        sample = [
            rng.choice(groups[expected])
            for expected in (False, True)
            for _ in range(len(groups[expected]))
        ]
        selected = select_threshold(sample)
        thresholds.append(selected["threshold"])
        balanced.append(selected["balanced_accuracy"])
    return {
        "seed": seed,
        "trials": trials,
        "kind": "stratified_class_bootstrap",
        "selected_threshold": summarize(thresholds),
        "in_sample_balanced_accuracy": summarize(balanced),
    }


def score_ranges(examples: list[dict]) -> dict:
    result = {}
    for expected, name in ((False, "no_shift"), (True, "head_shift")):
        values = [item["score"] for item in examples if item["head_shift"] is expected]
        result[name] = {
            "count": len(values),
            "minimum": min(values) if values else None,
            "median": quantile(values, 0.50),
            "maximum": max(values) if values else None,
        }
    return result


def optimize(labels_path: Path, run_path: Path, *, seed: int, trials: int, bootstraps: int, test_fraction: float) -> dict:
    labels = read_usable_labels(labels_path)
    run = read_run(run_path)
    rows = []
    for provider in evaluate.PROVIDERS:
        for variant in evaluate.VARIANTS:
            examples = calibration_examples(labels, run, provider, variant)
            final = select_threshold(examples)
            rows.append({
                "provider": provider,
                "variant": variant,
                "examples": len(examples),
                "coverage": len(examples) / len(labels) if labels else None,
                "baseline": threshold_metrics(examples, BASELINE_THRESHOLD),
                "all_data_optimum": final,
                "score_ranges": score_ranges(examples),
                "randomized_validation": repeated_validation(
                    examples,
                    seed=seed,
                    trials=trials,
                    test_fraction=test_fraction,
                ),
                "bootstrap": bootstrap_thresholds(examples, seed=seed + 100_000, trials=bootstraps),
            })

    full = {row["provider"]: row for row in rows if row["variant"] == "full"}
    two_d_optimum = full["vision_2d"]["all_data_optimum"]["threshold"]
    three_d_optimum = full["vision_3d"]["all_data_optimum"]["threshold"]
    return {
        "schema_version": 1,
        "method": {
            "selection": "maximize all-data balanced accuracy, then accuracy, then proximity to the legacy 0.08 threshold",
            "validation": "repeated stratified random train/test splits; validation does not select the final threshold",
            "baseline_threshold_sw": BASELINE_THRESHOLD,
            "seed": seed,
            "trials": trials,
            "bootstraps": bootstraps,
            "test_fraction": test_fraction,
            "uses_all_usable_shots_for_final_selection": True,
        },
        "dataset": {
            "usable_shots": len(labels),
            "head_shift": sum(item["head_shift"] for item in labels),
            "no_shift": sum(not item["head_shift"] for item in labels),
            "clip_ids": sorted({item["clip_id"] for item in labels}),
        },
        "recommended": {
            "vision_2d": {
                "role": "production_primary",
                "deploy": True,
                "variant": "full",
                "shift_threshold_sw": round(two_d_optimum, 3),
                "exact_all_data_optimum_sw": two_d_optimum,
            },
            "vision_3d": {
                "role": "evaluation_only",
                "deploy": False,
                "variant": "full",
                "shift_threshold_sw": None,
                "descriptive_all_data_optimum_sw": three_d_optimum,
                "reason": "randomized threshold tuning underperformed the unchanged no-shift baseline",
            },
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--trials", type=int, default=DEFAULT_TRIALS)
    parser.add_argument("--bootstraps", type=int, default=DEFAULT_BOOTSTRAPS)
    parser.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    args = parser.parse_args()
    if not 0 < args.test_fraction < 1:
        raise SystemExit("--test-fraction must be between 0 and 1")
    report = optimize(
        args.labels,
        args.run,
        seed=args.seed,
        trials=args.trials,
        bootstraps=args.bootstraps,
        test_fraction=args.test_fraction,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
