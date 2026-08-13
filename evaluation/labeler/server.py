#!/usr/bin/env python3
"""Local basketball-shot importer and blind MVP labeling server."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import uuid
import webbrowser
import zipfile
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"
CAPTURES_DIR = PROJECT_ROOT / "evaluation" / "captures"
EXPORTS_DIR = PROJECT_ROOT / "evaluation" / "exports"
LABELS_PATH = PROJECT_ROOT / "evaluation" / "labels.csv"
DETECTOR_SOURCE = Path(__file__).resolve().parent / "ShotDetector.swift"
DETECTOR_BINARY = PROJECT_ROOT / "evaluation" / ".cache" / "righty-shot-detector"
LABEL_FIELDS = (
    "clip_id",
    "shot_id",
    "start_ms",
    "end_ms",
    "usable",
    "head_shift",
    "failure_reason",
    "notes",
)
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v"}
FAILURE_REASONS = {
    "subject_out_of_frame",
    "occluded",
    "wrong_camera_angle",
    "multiple_people",
    "incomplete_attempt",
    "camera_moved",
    "cannot_judge_head",
    "other",
}


@dataclass
class ImportJob:
    id: str
    status: str = "choosing"
    message: str = "Choose a phone video in the Finder window."
    session_id: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)

    def payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "status": self.status,
            "message": self.message,
            "session_id": self.session_id,
            "error": self.error,
        }


JOBS: dict[str, ImportJob] = {}
JOBS_LOCK = threading.Lock()
DATA_LOCK = threading.Lock()


def slug(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-").lower()
    return cleaned[:48] or "righty-session"


def probe_video(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "format=duration",
            "-show_entries",
            "stream=width,height,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    stream = payload["streams"][0]
    numerator, denominator = stream.get("avg_frame_rate", "0/1").split("/", 1)
    fps = float(numerator) / float(denominator) if float(denominator) else 0
    return {
        "duration_ms": round(float(payload["format"]["duration"]) * 1000),
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": round(fps, 3),
    }


def detector_needs_build() -> bool:
    return not DETECTOR_BINARY.exists() or DETECTOR_BINARY.stat().st_mtime < DETECTOR_SOURCE.stat().st_mtime


def build_detector() -> None:
    DETECTOR_BINARY.parent.mkdir(parents=True, exist_ok=True)
    if not detector_needs_build():
        return
    subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-parse-as-library",
            "-module-cache-path",
            "/private/tmp/righty-labeler-swift-cache",
            str(DETECTOR_SOURCE),
            "-o",
            str(DETECTOR_BINARY),
        ],
        check=True,
    )


def detect_candidates(source: Path, output: Path) -> dict[str, Any]:
    build_detector()
    subprocess.run([str(DETECTOR_BINARY), str(source), str(output)], check=True)
    return json.loads(output.read_text(encoding="utf-8"))


def make_session_id(source: Path) -> str:
    identity = f"{source.resolve()}:{source.stat().st_size}:{source.stat().st_mtime_ns}"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:8]
    return f"{slug(source.stem)}-{digest}"


def make_shot(event_ms: int, duration_ms: int, index: int) -> dict[str, Any]:
    start_ms = max(0, event_ms - 2_000)
    end_ms = min(duration_ms, event_ms + 1_000)
    return {
        "shot_id": f"shot-{index:03d}",
        "event_ms": event_ms,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "filename": f"shot-{index:03d}.mp4",
    }


def render_shot(source: Path, destination: Path, start_ms: int, end_ms: int) -> None:
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("invalid shot boundaries")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.mp4")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{start_ms / 1000:.3f}",
        "-i",
        str(source),
        "-t",
        f"{(end_ms - start_ms) / 1000:.3f}",
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "21",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        os.replace(temporary, destination)
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or "Unknown ffmpeg error").strip()
        if len(detail) > 1_200:
            detail = detail[-1_200:]
        raise RuntimeError(f"Could not make {destination.name}. ffmpeg said: {detail}") from None
    finally:
        temporary.unlink(missing_ok=True)


def import_video(source: Path, progress=lambda _status, _message: None) -> str:
    source = source.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("Choose an MP4, MOV, or M4V video file.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("ffmpeg and ffprobe must be installed and available on PATH")

    session_id = make_session_id(source)
    session_dir = CAPTURES_DIR / session_id
    manifest_path = session_dir / "manifest.json"
    if manifest_path.exists():
        return session_id

    session_dir.mkdir(parents=True, exist_ok=True)
    progress("detecting", "Finding basketball attempts with Apple Vision…")
    info = probe_video(source)
    detection_path = session_dir / "detection.json"
    if detection_path.exists():
        progress("detecting", "Using the completed attempt detection from the previous import…")
        detection = json.loads(detection_path.read_text(encoding="utf-8"))
    else:
        detection = detect_candidates(source, detection_path)
    events = [int(candidate["event_ms"]) for candidate in detection.get("candidates", [])]
    shots = [make_shot(event, info["duration_ms"], index + 1) for index, event in enumerate(events)]

    progress("clipping", f"Making {len(shots)} individual review clips…")
    for index, shot in enumerate(shots, 1):
        progress("clipping", f"Making review clip {index} of {len(shots)}…")
        render_shot(
            source,
            session_dir / "shots" / shot["filename"],
            shot["start_ms"],
            shot["end_ms"],
        )

    manifest = {
        "schema_version": 1,
        "session_id": session_id,
        "display_name": source.stem,
        "source_path": str(source),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        **info,
        "shots": shots,
    }
    write_json_atomic(manifest_path, manifest)
    return session_id


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def read_manifest(session_id: str) -> dict[str, Any]:
    safe_id = slug(session_id)
    path = CAPTURES_DIR / safe_id / "manifest.json"
    if not path.exists():
        raise FileNotFoundError("session not found")
    return json.loads(path.read_text(encoding="utf-8"))


def list_sessions() -> list[dict[str, Any]]:
    sessions = []
    if not CAPTURES_DIR.exists():
        return sessions
    labels = read_labels()
    for path in sorted(CAPTURES_DIR.glob("*/manifest.json"), key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        session_labels = labels.get(manifest["session_id"], {})
        sessions.append({
            "session_id": manifest["session_id"],
            "display_name": manifest["display_name"],
            "created_at": manifest["created_at"],
            "shot_count": len(manifest["shots"]),
            "labeled_count": sum(shot["shot_id"] in session_labels for shot in manifest["shots"]),
        })
    return sessions


def read_labels() -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    if not LABELS_PATH.exists():
        return result
    with LABELS_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(line for line in handle if not line.startswith("#")):
            if not row.get("clip_id") or not row.get("shot_id"):
                continue
            normalized = dict(row)
            normalized["start_ms"] = int(row["start_ms"])
            normalized["end_ms"] = int(row["end_ms"])
            normalized["usable"] = row["usable"].lower() == "true"
            normalized["head_shift"] = (
                row["head_shift"].lower() == "true" if row["head_shift"] else None
            )
            result.setdefault(row["clip_id"], {})[row["shot_id"]] = normalized
    return result


def validate_label(payload: dict[str, Any]) -> dict[str, Any]:
    session_id = str(payload.get("clip_id", ""))
    shot_id = str(payload.get("shot_id", ""))
    manifest = read_manifest(session_id)
    shot = next((item for item in manifest["shots"] if item["shot_id"] == shot_id), None)
    if shot is None:
        raise ValueError("shot not found in this session")

    usable = payload.get("usable")
    head_shift = payload.get("head_shift")
    failure_reason = str(payload.get("failure_reason") or "")
    if not isinstance(usable, bool):
        raise ValueError("usable must be true or false")
    if usable and not isinstance(head_shift, bool):
        raise ValueError("a usable shot needs a head-shift label")
    if not usable and head_shift is not None:
        raise ValueError("an unusable shot cannot have a head-shift label")
    if not usable and failure_reason not in FAILURE_REASONS:
        raise ValueError("choose why the attempt is unusable")
    if usable:
        failure_reason = ""

    return {
        "clip_id": session_id,
        "shot_id": shot_id,
        "start_ms": int(shot["start_ms"]),
        "end_ms": int(shot["end_ms"]),
        "usable": usable,
        "head_shift": head_shift if usable else None,
        "failure_reason": failure_reason,
        "notes": str(payload.get("notes") or "").strip(),
    }


def save_label(payload: dict[str, Any]) -> dict[str, Any]:
    normalized = validate_label(payload)
    with DATA_LOCK:
        labels = read_labels()
        labels.setdefault(normalized["clip_id"], {})[normalized["shot_id"]] = normalized
        LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            "w", dir=LABELS_PATH.parent, delete=False, newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS, lineterminator="\n")
            writer.writeheader()
            for clip_id in sorted(labels):
                for shot_id in sorted(labels[clip_id]):
                    row = dict(labels[clip_id][shot_id])
                    row["usable"] = str(bool(row["usable"])).lower()
                    row["head_shift"] = (
                        "" if row["head_shift"] is None else str(bool(row["head_shift"])).lower()
                    )
                    writer.writerow(row)
            handle.write("# Complete labels before examining model predictions. head_shift is blank for unusable shots.\n")
            temporary = Path(handle.name)
        os.replace(temporary, LABELS_PATH)
    return normalized


def session_payload(session_id: str) -> dict[str, Any]:
    manifest = read_manifest(session_id)
    labels = read_labels().get(session_id, {})
    return {**manifest, "labels": labels}


def build_labeled_export(session_id: str) -> Path:
    manifest = read_manifest(session_id)
    labels = read_labels().get(session_id, {})
    no_shift = []
    right_shift = []
    unusable = 0
    unlabeled = 0
    for shot in sorted(manifest["shots"], key=lambda item: item["start_ms"]):
        label = labels.get(shot["shot_id"])
        if label is None:
            unlabeled += 1
        elif not label["usable"]:
            unusable += 1
        elif label["head_shift"]:
            right_shift.append((shot, label))
        else:
            no_shift.append((shot, label))

    if not no_shift and not right_shift:
        raise ValueError("this session has no labeled usable clips to export")

    export_name = f"Righty_{slug(manifest['display_name'])}_labeled_clips.zip"
    export_path = EXPORTS_DIR / export_name
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=EXPORTS_DIR, delete=False, suffix=".tmp.zip") as handle:
        temporary = Path(handle.name)

    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as archive:
            readme = (
                f"Righty labeled clip export: {manifest['display_name']}\n\n"
                f"01_no_right_shift: {len(no_shift)} usable clips\n"
                f"02_right_shift: {len(right_shift)} usable clips\n"
                f"Excluded unusable clips: {unusable}\n"
                f"Excluded unlabeled clips: {unlabeled}\n\n"
                "Clips remain in source-video time order inside each folder.\n"
            )
            archive.writestr("README.txt", readme)
            archive.writestr("01_no_right_shift/", "")
            for shot, _label in no_shift:
                source = CAPTURES_DIR / session_id / "shots" / shot["filename"]
                if not source.is_file():
                    raise FileNotFoundError(f"generated clip is missing: {shot['filename']}")
                archive.write(source, f"01_no_right_shift/{shot['filename']}")
            archive.writestr("02_right_shift/", "")
            for shot, _label in right_shift:
                source = CAPTURES_DIR / session_id / "shots" / shot["filename"]
                if not source.is_file():
                    raise FileNotFoundError(f"generated clip is missing: {shot['filename']}")
                archive.write(source, f"02_right_shift/{shot['filename']}")

            label_buffer = io.StringIO(newline="")
            writer = csv.DictWriter(label_buffer, fieldnames=LABEL_FIELDS)
            writer.writeheader()
            for shot, label in no_shift + right_shift:
                row = {**label, "start_ms": shot["start_ms"], "end_ms": shot["end_ms"]}
                row["usable"] = "true"
                row["head_shift"] = str(bool(label["head_shift"])).lower()
                writer.writerow(row)
            archive.writestr("labels.csv", label_buffer.getvalue())
        os.replace(temporary, export_path)
    finally:
        temporary.unlink(missing_ok=True)
    return export_path


def update_shot(session_id: str, shot_id: str, start_ms: int, end_ms: int) -> dict[str, Any]:
    with DATA_LOCK:
        manifest = read_manifest(session_id)
        if start_ms < 0 or end_ms > manifest["duration_ms"] or end_ms - start_ms < 500:
            raise ValueError("clip must be at least 0.5 seconds and stay inside the source video")
        shot = next((item for item in manifest["shots"] if item["shot_id"] == shot_id), None)
        if shot is None:
            raise FileNotFoundError("shot not found")
        shot["start_ms"] = start_ms
        shot["end_ms"] = end_ms
        render_shot(
            Path(manifest["source_path"]),
            CAPTURES_DIR / session_id / "shots" / shot["filename"],
            start_ms,
            end_ms,
        )
        write_json_atomic(CAPTURES_DIR / session_id / "manifest.json", manifest)
        labels = read_labels()
        existing = labels.get(session_id, {}).get(shot_id)
        if existing:
            existing["start_ms"] = start_ms
            existing["end_ms"] = end_ms
            rewrite_labels(labels)
    return shot


def add_shot(session_id: str, start_ms: int, end_ms: int) -> dict[str, Any]:
    with DATA_LOCK:
        manifest = read_manifest(session_id)
        if start_ms < 0 or end_ms > manifest["duration_ms"] or end_ms - start_ms < 500:
            raise ValueError("clip must be at least 0.5 seconds and stay inside the source video")
        next_index = max(
            [int(re.sub(r"\D", "", item["shot_id"]) or 0) for item in manifest["shots"]],
            default=0,
        ) + 1
        shot = {
            "shot_id": f"shot-{next_index:03d}",
            "event_ms": round((start_ms + end_ms) / 2),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "filename": f"shot-{next_index:03d}.mp4",
        }
        render_shot(
            Path(manifest["source_path"]),
            CAPTURES_DIR / session_id / "shots" / shot["filename"],
            start_ms,
            end_ms,
        )
        manifest["shots"].append(shot)
        manifest["shots"].sort(key=lambda item: item["start_ms"])
        write_json_atomic(CAPTURES_DIR / session_id / "manifest.json", manifest)
    return shot


def delete_shot(session_id: str, shot_id: str) -> None:
    with DATA_LOCK:
        manifest = read_manifest(session_id)
        shot = next((item for item in manifest["shots"] if item["shot_id"] == shot_id), None)
        if shot is None:
            raise FileNotFoundError("shot not found")
        manifest["shots"] = [item for item in manifest["shots"] if item["shot_id"] != shot_id]
        write_json_atomic(CAPTURES_DIR / session_id / "manifest.json", manifest)
        (CAPTURES_DIR / session_id / "shots" / shot["filename"]).unlink(missing_ok=True)
        labels = read_labels()
        labels.get(session_id, {}).pop(shot_id, None)
        rewrite_labels(labels)


def rewrite_labels(labels: dict[str, dict[str, dict[str, Any]]]) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=LABELS_PATH.parent, delete=False, newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=LABEL_FIELDS, lineterminator="\n")
        writer.writeheader()
        for clip_id in sorted(labels):
            for shot_id in sorted(labels[clip_id]):
                row = dict(labels[clip_id][shot_id])
                row["usable"] = str(bool(row["usable"])).lower()
                row["head_shift"] = "" if row["head_shift"] is None else str(bool(row["head_shift"])).lower()
                writer.writerow(row)
        handle.write("# Complete labels before examining model predictions. head_shift is blank for unusable shots.\n")
        temporary = Path(handle.name)
    os.replace(temporary, LABELS_PATH)


def choose_video() -> Path | None:
    script = (
        'POSIX path of (choose file with prompt "Choose today’s basketball video" '
        'of type {"public.movie"})'
    )
    completed = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    if completed.returncode != 0:
        if "User canceled" in completed.stderr:
            return None
        raise RuntimeError(completed.stderr.strip() or "could not open the video chooser")
    return Path(completed.stdout.strip())


def start_import_job(path: Path | None = None) -> ImportJob:
    job = ImportJob(id=uuid.uuid4().hex[:10])
    with JOBS_LOCK:
        JOBS[job.id] = job

    def run() -> None:
        try:
            source = path or choose_video()
            if source is None:
                job.status = "cancelled"
                job.message = "Import cancelled."
                return

            def progress(status: str, message: str) -> None:
                job.status = status
                job.message = message

            job.session_id = import_video(source, progress)
            job.status = "done"
            job.message = "Ready to label."
        except Exception as error:  # surfaced in the local UI
            job.status = "error"
            job.error = str(error)
            job.message = "Import failed."

    threading.Thread(target=run, daemon=True).start()
    return job


class Handler(BaseHTTPRequestHandler):
    server_version = "RightyLabeler/1.0"

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/sessions":
                return self.json_response({"sessions": list_sessions()})
            export_match = re.fullmatch(r"/api/sessions/([^/]+)/export\.zip", path)
            if export_match:
                session_id = urllib.parse.unquote(export_match.group(1))
                export_path = build_labeled_export(session_id)
                return self.file_response(export_path, download_name=export_path.name)
            if path.startswith("/api/sessions/"):
                session_id = urllib.parse.unquote(path.removeprefix("/api/sessions/"))
                return self.json_response(session_payload(session_id))
            if path.startswith("/api/jobs/"):
                job_id = path.removeprefix("/api/jobs/")
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if job is None:
                    return self.error_response(HTTPStatus.NOT_FOUND, "job not found")
                return self.json_response(job.payload())
            if path == "/api/labels.csv":
                return self.file_response(LABELS_PATH, download_name="righty-labels.csv")
            if path.startswith("/media/"):
                relative = Path(urllib.parse.unquote(path.removeprefix("/media/")))
                if relative.is_absolute() or ".." in relative.parts:
                    return self.error_response(HTTPStatus.BAD_REQUEST, "invalid media path")
                return self.file_response(CAPTURES_DIR / relative)
            if path == "/":
                path = "/index.html"
            relative = Path(path.lstrip("/"))
            if relative.is_absolute() or ".." in relative.parts:
                return self.error_response(HTTPStatus.BAD_REQUEST, "invalid path")
            return self.file_response(STATIC_DIR / relative)
        except FileNotFoundError as error:
            self.error_response(HTTPStatus.NOT_FOUND, str(error))
        except Exception as error:
            self.error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            body = self.read_json()
            if path == "/api/import":
                supplied = body.get("path")
                job = start_import_job(Path(supplied).expanduser() if supplied else None)
                return self.json_response(job.payload(), status=HTTPStatus.ACCEPTED)
            if path == "/api/labels":
                return self.json_response(save_label(body))
            match = re.fullmatch(r"/api/sessions/([^/]+)/shots/([^/]+)", path)
            if match:
                shot = update_shot(
                    urllib.parse.unquote(match.group(1)),
                    urllib.parse.unquote(match.group(2)),
                    int(body["start_ms"]),
                    int(body["end_ms"]),
                )
                return self.json_response(shot)
            match = re.fullmatch(r"/api/sessions/([^/]+)/shots", path)
            if match:
                shot = add_shot(
                    urllib.parse.unquote(match.group(1)),
                    int(body["start_ms"]),
                    int(body["end_ms"]),
                )
                return self.json_response(shot, status=HTTPStatus.CREATED)
            self.error_response(HTTPStatus.NOT_FOUND, "endpoint not found")
        except (ValueError, KeyError) as error:
            self.error_response(HTTPStatus.BAD_REQUEST, str(error))
        except FileNotFoundError as error:
            self.error_response(HTTPStatus.NOT_FOUND, str(error))
        except Exception as error:
            self.error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

    def do_DELETE(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        try:
            match = re.fullmatch(r"/api/sessions/([^/]+)/shots/([^/]+)", path)
            if not match:
                return self.error_response(HTTPStatus.NOT_FOUND, "endpoint not found")
            delete_shot(urllib.parse.unquote(match.group(1)), urllib.parse.unquote(match.group(2)))
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
        except FileNotFoundError as error:
            self.error_response(HTTPStatus.NOT_FOUND, str(error))
        except Exception as error:
            self.error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def json_response(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def error_response(self, status: HTTPStatus, message: str) -> None:
        self.json_response({"error": message}, status=status)

    def file_response(self, path: Path, download_name: str | None = None) -> None:
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError("file not found")
        size = path.stat().st_size
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        range_header = self.headers.get("Range")
        start, end, status = 0, size - 1, HTTPStatus.OK
        if range_header:
            match = re.match(r"bytes=(\d*)-(\d*)", range_header)
            if match:
                start = int(match.group(1) or 0)
                end = min(int(match.group(2) or size - 1), size - 1)
                status = HTTPStatus.PARTIAL_CONTENT
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        if download_name:
            self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[labeler] {format % args}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--video", type=Path, help="Import this video before starting the server")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    args = parser.parse_args()

    if args.video:
        print(f"Importing {args.video}…", flush=True)
        session_id = import_video(args.video, lambda _status, message: print(message, flush=True))
        print(f"Imported as {session_id}", flush=True)

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Righty labeler: {url}", flush=True)
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
