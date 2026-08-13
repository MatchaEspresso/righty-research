#!/usr/bin/env python3
"""Score frozen Righty predictions against manually completed labels."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


VARIANTS = ("raw", "filter_only", "gates_only", "full")
PROVIDERS = ("vision_2d", "vision_3d")


def read_run_documents(run_dir):
    """Yield native run artifacts, never reports generated beside them."""
    for path in sorted(Path(run_dir).glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        if "predictions" in document or "frames" in document:
            yield document
        elif path.name.endswith(".performance.json") and "runtime" in document:
            yield document


def read_labels(path):
    labels = []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if not row.get("clip_id"):
                continue
            usable = row["usable"].strip().lower() == "true"
            shift = row["head_shift"].strip().lower()
            if usable and shift not in ("true", "false"):
                raise ValueError(f"usable label needs head_shift: {row}")
            if not usable and shift:
                raise ValueError(f"unusable label must leave head_shift blank: {row}")
            labels.append({
                **row,
                "start_ms": int(row["start_ms"]),
                "end_ms": int(row["end_ms"]),
                "usable": usable,
                "head_shift": shift == "true" if usable else None,
            })
    return labels


def read_predictions(run_dir):
    predictions = []
    for document in read_run_documents(run_dir):
        predictions.extend(document.get("predictions", []))
    return predictions


def runtime_metrics(run_dir):
    two_d, three_d, total = [], [], []
    trace_frames = []
    dropped = 0
    processed_duration_ms = 0
    evaluation_wall_clock_ms = 0
    runtime_frame_count = 0
    for document in read_run_documents(run_dir):
        runtime = document.get("runtime", {})
        processed_duration_ms += runtime.get("processedVideoMs", 0)
        evaluation_wall_clock_ms += runtime.get("wallClockMs", 0)
        runtime_frame_count += runtime.get("framesProcessed", 0)
        frames = document.get("frames", [])
        if frames and "vision2DMs" in frames[0]:
            two_d.extend(frame["vision2DMs"] for frame in frames)
            three_d.extend(frame["vision3DMs"] for frame in frames)
            total.extend(frame["totalAnalysisMs"] for frame in frames)
            dropped = max(dropped, max(frame.get("droppedFrames", 0) for frame in frames))
        if frames and "timestampMs" in frames[0] and "vision2D" in frames[0]:
            trace_frames.extend(frames)
    trace_frames.sort(key=lambda frame: frame["timestampMs"])
    duration_ms = trace_frames[-1]["timestampMs"] - trace_frames[0]["timestampMs"] if len(trace_frames) > 1 else 0
    measured_frame_count = runtime_frame_count or len(trace_frames)
    throughput_fps = ratio(measured_frame_count * 1000, evaluation_wall_clock_ms)
    sampled_input_fps = ratio(measured_frame_count * 1000, processed_duration_ms)
    availability = {}
    for provider, key in (("vision_2d", "vision2D"), ("vision_3d", "vision3D")):
        availability[provider] = ratio(sum(frame[key]["available"] for frame in trace_frames), len(trace_frames))
    return {
        "vision_2d_latency_p50_ms": percentile(two_d, 0.50),
        "vision_2d_latency_p95_ms": percentile(two_d, 0.95),
        "vision_3d_latency_p50_ms": percentile(three_d, 0.50),
        "vision_3d_latency_p95_ms": percentile(three_d, 0.95),
        "total_latency_p50_ms": percentile(total, 0.50),
        "total_latency_p95_ms": percentile(total, 0.95),
        "effective_processed_fps": throughput_fps if throughput_fps is not None else ratio(len(trace_frames) * 1000, duration_ms),
        "sampled_input_fps": sampled_input_fps,
        "processed_video_duration_ms": processed_duration_ms or None,
        "evaluation_wall_clock_ms": evaluation_wall_clock_ms or None,
        "drop_rate": ratio(dropped, len(trace_frames) + dropped),
        "availability": availability,
    }


def match(labels, predictions):
    """One-to-one deterministic matching inside manually supplied shot windows."""
    unused = set(range(len(predictions)))
    pairs = []
    for label in sorted(labels, key=lambda item: (item["clip_id"], item["start_ms"], item["shot_id"])):
        candidates = [
            index for index in unused
            if predictions[index]["clipID"] == label["clip_id"]
            and label["start_ms"] <= predictions[index]["eventMs"] <= label["end_ms"]
        ]
        if not candidates:
            pairs.append((label, None))
            continue
        chosen = min(candidates, key=lambda index: (
            abs(predictions[index]["eventMs"] - label["end_ms"]),
            predictions[index]["eventMs"],
            predictions[index]["shotIndex"],
        ))
        unused.remove(chosen)
        pairs.append((label, predictions[chosen]))
    return pairs, [predictions[index] for index in sorted(unused)]


def score(labels, predictions, provider, variant, runtime):
    group = [item for item in predictions if item["provider"] == provider and item["variant"] == variant]
    pairs, extras = match(labels, group)
    tp = sum(prediction is not None for _, prediction in pairs)
    fn = sum(prediction is None for _, prediction in pairs)
    fp = len(extras)
    usable_total = sum(label["usable"] for label in labels)
    unusable_total = len(labels) - usable_total
    shifted_total = sum(label["usable"] and label["head_shift"] for label in labels)
    no_shift_total = sum(label["usable"] and not label["head_shift"] for label in labels)
    judged = correct = unsafe = explicit_rejections = abstentions = 0
    usable_abstentions = predicted_shift = true_shift = true_no_shift = 0
    for label, prediction in pairs:
        if prediction is None:
            continue
        verdict = prediction["decision"]["verdict"]
        if verdict == "abstain":
            abstentions += 1
        if label["usable"]:
            if verdict == "abstain":
                usable_abstentions += 1
            else:
                judged += 1
                correct += (verdict == "head_shift") == label["head_shift"]
                if verdict == "head_shift":
                    predicted_shift += 1
                    true_shift += label["head_shift"]
                elif not label["head_shift"]:
                    true_no_shift += 1
        elif verdict == "abstain":
            explicit_rejections += 1
        else:
            unsafe += 1
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    row = {
        "provider": provider,
        "variant": variant,
        "shot_precision": precision,
        "shot_recall": recall,
        "shot_f1": ratio(2 * precision * recall, precision + recall) if precision is not None and recall is not None else None,
        "selective_accuracy": ratio(correct, judged),
        "usable_coverage": ratio(judged, usable_total),
        "end_to_end_accuracy": ratio(correct, usable_total),
        "head_shift_precision": ratio(true_shift, predicted_shift),
        "head_shift_recall": ratio(true_shift, shifted_total),
        "no_shift_recall": ratio(true_no_shift, no_shift_total),
        "balanced_accuracy": mean_available(ratio(true_shift, shifted_total), ratio(true_no_shift, no_shift_total)),
        "usable_abstention_rate": ratio(usable_abstentions, usable_total),
        "unreliable_rejection_rate": ratio(explicit_rejections, unusable_total),
        "unsafe_feedback_rate": ratio(unsafe, unusable_total),
        "abstentions": abstentions,
        "explicit_unreliable_rejections": explicit_rejections,
        "unsafe_feedback": unsafe,
        "false_positives": fp,
        "false_negatives": fn,
    }
    row["provider_availability"] = runtime["availability"][provider]
    row.update({key: value for key, value in runtime.items() if key != "availability"})
    return row


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def mean_available(*values):
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    return values[max(0, int((len(values) * fraction + 0.999999)) - 1)]


def evaluate(labels_path, runs_path):
    labels = read_labels(labels_path)
    predictions = read_predictions(runs_path)
    runtime = runtime_metrics(runs_path)
    return [score(labels, predictions, provider, variant, runtime) for provider in PROVIDERS for variant in VARIANTS]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", required=True)
    parser.add_argument("--runs", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rows = evaluate(args.labels, args.runs)
    if len(rows) != 8:
        raise SystemExit("expected exactly eight provider/ablation rows")
    Path(args.output).write_text(json.dumps({"schema_version": 1, "rows": rows}, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
