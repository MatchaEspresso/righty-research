#!/usr/bin/env python3
"""Build the privacy-safe, side-by-side pilot comparison used by the README."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


DETECTION_WIDTH = 720
PANEL_WIDTH = 480
PANEL_HEIGHT = 854
CANVAS_WIDTH = 1080
CANVAS_HEIGHT = 1080
PANEL_TOP = 128
PANEL_LEFTS = (40, 560)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", default="evaluation/labels.csv")
    parser.add_argument("--captures", default="evaluation/captures")
    parser.add_argument("--report", help="Defaults to the selected capture session's report.json")
    parser.add_argument("--output", default="docs/assets/head-shift-comparison.gif")
    parser.add_argument("--poster", default="docs/assets/head-shift-comparison.jpg")
    return parser.parse_args()


def selected_attempts(labels_path: Path) -> list[dict[str, object]]:
    with labels_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))

    selected: dict[bool, dict[str, object]] = {}
    for order, row in enumerate(rows, start=1):
        if row["usable"].strip().lower() != "true":
            continue
        target = row["head_shift"].strip().lower() == "true"
        selected.setdefault(target, {**row, "order": order, "target": target})
        if len(selected) == 2:
            break
    if len(selected) != 2:
        raise ValueError("labels need at least one usable head-shift and no-shift attempt")
    return sorted(selected.values(), key=lambda row: int(row["order"]))


def full_2d_scores(report_path: Path) -> dict[str, float]:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {
        case["shot_id"]: float(case["filtered_shift_sw"])
        for case in report.get("cases", [])
        if case.get("provider") == "vision_2d"
        and case.get("variant") == "full"
        and case.get("filtered_shift_sw") is not None
    }


def video_path(captures: Path, attempt: dict[str, object]) -> Path:
    path = captures / str(attempt["clip_id"]) / "shots" / f"{attempt['shot_id']}.mp4"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def choose_face(
    faces: np.ndarray,
    frame_width: int,
    frame_height: int,
    previous: tuple[float, float, float, float] | None,
) -> tuple[float, float, float, float] | None:
    candidates = []
    for x, y, width, height in faces:
        center_x = x + width / 2
        center_y = y + height / 2
        if not (0.30 * frame_width <= center_x <= 0.70 * frame_width):
            continue
        if not (0.18 * frame_height <= center_y <= 0.60 * frame_height):
            continue
        candidates.append((float(x), float(y), float(width), float(height)))
    if not candidates:
        return None
    if previous is None:
        return max(candidates, key=lambda item: item[2] * item[3])

    previous_center = (previous[0] + previous[2] / 2, previous[1] + previous[3] / 2)

    def distance(item: tuple[float, float, float, float]) -> float:
        center = (item[0] + item[2] / 2, item[1] + item[3] / 2)
        position = np.hypot(center[0] - previous_center[0], center[1] - previous_center[1])
        size = abs(item[2] - previous[2]) + abs(item[3] - previous[3])
        return float(position + 0.35 * size)

    chosen = min(candidates, key=distance)
    return chosen if distance(chosen) <= max(125.0, previous[2] * 2.5) else None


def interpolate_and_smooth(
    boxes: list[tuple[float, float, float, float] | None],
) -> list[tuple[float, float, float, float]]:
    known = [index for index, box in enumerate(boxes) if box is not None]
    if not known:
        raise RuntimeError("face detector found no usable face boxes")

    values = np.empty((len(boxes), 4), dtype=np.float64)
    for component in range(4):
        samples = np.array([boxes[index][component] for index in known], dtype=np.float64)
        values[:, component] = np.interp(np.arange(len(boxes)), known, samples)

    smoothed = values.copy()
    for index in range(len(values)):
        start = max(0, index - 2)
        end = min(len(values), index + 3)
        smoothed[index] = np.median(values[start:end], axis=0)
    return [tuple(map(float, row)) for row in smoothed]


def face_track(path: Path) -> tuple[list[tuple[float, float, float, float]], int, int, int]:
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    capture = cv2.VideoCapture(str(path))
    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    detection_height = round(source_height * DETECTION_WIDTH / source_width)
    boxes: list[tuple[float, float, float, float] | None] = []
    previous = None
    detected = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame = cv2.resize(frame, (DETECTION_WIDTH, detection_height), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(
            gray,
            scaleFactor=1.08,
            minNeighbors=4,
            minSize=(28, 28),
            maxSize=(180, 180),
        )
        chosen = choose_face(faces, DETECTION_WIDTH, detection_height, previous)
        boxes.append(chosen)
        if chosen is not None:
            detected += 1
            previous = chosen
    capture.release()
    if detected < max(8, len(boxes) // 4):
        raise RuntimeError(f"face tracking was too sparse for privacy review: {detected}/{len(boxes)}")
    return interpolate_and_smooth(boxes), detected, DETECTION_WIDTH, detection_height


def blur_face(
    panel: np.ndarray,
    box: tuple[float, float, float, float],
    detection_size: tuple[int, int],
) -> None:
    detection_width, detection_height = detection_size
    x, y, width, height = box
    center_x = (x + width / 2) * PANEL_WIDTH / detection_width
    center_y = (y + height / 2) * PANEL_HEIGHT / detection_height
    blur_width = max(72, width * 2.0 * PANEL_WIDTH / detection_width)
    blur_height = max(88, height * 2.2 * PANEL_HEIGHT / detection_height)
    left = max(0, round(center_x - blur_width / 2))
    right = min(PANEL_WIDTH, round(center_x + blur_width / 2))
    top = max(0, round(center_y - blur_height * 0.52))
    bottom = min(PANEL_HEIGHT, round(center_y + blur_height * 0.48))
    if right <= left or bottom <= top:
        raise RuntimeError("invalid face blur region")

    region = panel[top:bottom, left:right]
    pixel_width = max(5, region.shape[1] // 18)
    pixel_height = max(5, region.shape[0] // 18)
    pixelated = cv2.resize(region, (pixel_width, pixel_height), interpolation=cv2.INTER_AREA)
    pixelated = cv2.resize(pixelated, (region.shape[1], region.shape[0]), interpolation=cv2.INTER_NEAREST)
    kernel = min(51, region.shape[0] // 2 * 2 - 1, region.shape[1] // 2 * 2 - 1)
    if kernel >= 3:
        pixelated = cv2.GaussianBlur(pixelated, (kernel, kernel), 0)
    panel[top:bottom, left:right] = pixelated


def centered_text(
    canvas: np.ndarray,
    text: str,
    center_x: int,
    y: int,
    scale: float,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
    cv2.putText(
        canvas,
        text,
        (round(center_x - size[0] / 2), y),
        cv2.FONT_HERSHEY_DUPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def render_intermediate(
    attempts: list[dict[str, object]],
    paths: list[Path],
    tracks: list[list[tuple[float, float, float, float]]],
    detection_sizes: list[tuple[int, int]],
    scores: dict[str, float],
    destination: Path,
) -> tuple[float, int]:
    captures = [cv2.VideoCapture(str(path)) for path in paths]
    fps = min(capture.get(cv2.CAP_PROP_FPS) or 24.0 for capture in captures)
    frame_count = min(len(track) for track in tracks)
    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"MJPG"),
        fps,
        (CANVAS_WIDTH, CANVAS_HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError("could not create intermediate comparison video")

    colors = ((111, 213, 154), (98, 166, 255))
    for frame_index in range(frame_count):
        canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), (17, 20, 26), dtype=np.uint8)
        for panel_index, (attempt, capture, track, left, color) in enumerate(
            zip(attempts, captures, tracks, PANEL_LEFTS, colors)
        ):
            ok, frame = capture.read()
            if not ok:
                frame_count = frame_index
                break
            panel = cv2.resize(frame, (PANEL_WIDTH, PANEL_HEIGHT), interpolation=cv2.INTER_AREA)
            blur_face(panel, track[frame_index], detection_sizes[panel_index])
            canvas[PANEL_TOP:PANEL_TOP + PANEL_HEIGHT, left:left + PANEL_WIDTH] = panel
            label = "HEAD SHIFT" if bool(attempt["target"]) else "NO HEAD SHIFT"
            centered_text(canvas, label, left + PANEL_WIDTH // 2, 75, 0.84, color, 2)
            score = scores.get(str(attempt["shot_id"]))
            score_text = f"Vision 2D: {score:.3f} SW" if score is not None else "Vision 2D"
            centered_text(canvas, score_text, left + PANEL_WIDTH // 2, 1025, 0.57, (226, 230, 237), 1)
        else:
            cv2.line(canvas, (540, 112), (540, 996), (70, 76, 88), 2)
            centered_text(canvas, "Configured threshold: 0.043 shoulder widths", 540, 1065, 0.48, (172, 179, 190), 1)
            writer.write(canvas)
            continue
        break

    writer.release()
    for capture in captures:
        capture.release()
    return fps, frame_count


def encode_assets(intermediate: Path, output: Path, poster: Path) -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required")
    output.parent.mkdir(parents=True, exist_ok=True)
    poster.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        "fps=12,scale=800:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=112:stats_mode=diff[p];"
        "[s1][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle"
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(intermediate), "-filter_complex", filter_graph,
            "-loop", "0", str(output),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-ss", "1.75", "-i", str(intermediate), "-frames:v", "1",
            "-q:v", "2", str(poster),
        ],
        check=True,
    )


def main() -> None:
    args = arguments()
    labels_path = Path(args.labels)
    captures = Path(args.captures)
    output = Path(args.output)
    poster = Path(args.poster)
    attempts = selected_attempts(labels_path)
    report_path = (
        Path(args.report)
        if args.report
        else Path("evaluation/runs") / str(attempts[0]["clip_id"]) / "report.json"
    )
    paths = [video_path(captures, attempt) for attempt in attempts]
    scores = full_2d_scores(report_path)

    tracks = []
    detection_sizes = []
    detection_counts = []
    for path in paths:
        track, count, width, height = face_track(path)
        tracks.append(track)
        detection_sizes.append((width, height))
        detection_counts.append(count)

    with tempfile.TemporaryDirectory(prefix="righty-comparison-") as directory:
        intermediate = Path(directory) / "comparison.avi"
        fps, frames = render_intermediate(
            attempts,
            paths,
            tracks,
            detection_sizes,
            scores,
            intermediate,
        )
        encode_assets(intermediate, output, poster)

    selected = ", ".join(f"{attempt['shot_id']} (row {attempt['order']})" for attempt in attempts)
    print(f"Selected {selected} in original label order.")
    print(f"Rendered {frames} frames at {fps:.2f} FPS; face detections: {detection_counts}.")
    print(f"Wrote anonymized GIF: {output}")
    print(f"Wrote anonymized poster: {poster}")


if __name__ == "__main__":
    main()
