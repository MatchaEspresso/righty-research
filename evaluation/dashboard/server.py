#!/usr/bin/env python3
"""Local replay, ablation, and evaluation dashboard for the Righty MVP."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from collections import Counter
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
STATIC_DIR = Path(__file__).resolve().parent / "static"
CAPTURES_DIR = EVALUATION_DIR / "captures"
RUNS_DIR = EVALUATION_DIR / "runs"
LABELS_PATH = EVALUATION_DIR / "labels.csv"
CALIBRATION_PATH = EVALUATION_DIR / "config" / "calibration.json"
BINARY_PATH = EVALUATION_DIR / ".cache" / "righty-batch-evaluator"
RUNNER_SOURCE = Path(__file__).resolve().parent / "RightyBatchEvaluator.swift"
SWIFT_SOURCES = (
    PROJECT_ROOT / "ios/RightyLive/RightyLive/Righty/RightyTypes.swift",
    PROJECT_ROOT / "ios/RightyLive/RightyLive/Righty/RightyDecisionEngine.swift",
    PROJECT_ROOT / "ios/RightyLive/RightyLive/Righty/AppleVisionPoseRunner.swift",
    RUNNER_SOURCE,
)

sys.path.insert(0, str(EVALUATION_DIR))
import evaluate  # noqa: E402


@dataclass
class EvaluationJob:
    id: str
    session_id: str
    total: int
    status: str = "queued"
    completed: int = 0
    current_shot: str | None = None
    message: str = "Waiting to start."
    error: str | None = None
    created_at: float = field(default_factory=time.time)

    def payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "session_id": self.session_id,
            "status": self.status,
            "completed": self.completed,
            "total": self.total,
            "current_shot": self.current_shot,
            "message": self.message,
            "error": self.error,
        }


JOBS: dict[str, EvaluationJob] = {}
JOBS_LOCK = threading.Lock()
RUN_LOCK = threading.Lock()


def read_labels(path: Path = LABELS_PATH) -> list[dict[str, Any]]:
    return evaluate.read_labels(path)


def label_summary(labels: list[dict[str, Any]]) -> dict[str, Any]:
    usable = [label for label in labels if label["usable"]]
    unusable = [label for label in labels if not label["usable"]]
    return {
        "total": len(labels),
        "usable": len(usable),
        "shifted": sum(label["head_shift"] is True for label in usable),
        "no_shift": sum(label["head_shift"] is False for label in usable),
        "unusable": len(unusable),
        "failure_reasons": dict(sorted(Counter(label["failure_reason"] for label in unusable).items())),
        "clip_ids": sorted({label["clip_id"] for label in labels}),
    }


def calibration_summary() -> dict[str, Any] | None:
    if not CALIBRATION_PATH.is_file():
        return None
    document = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    full_rows = {
        row["provider"]: {
            "baseline": row["baseline"],
            "all_data_optimum": row["all_data_optimum"],
            "randomized_validation": row["randomized_validation"],
            "bootstrap": row["bootstrap"],
        }
        for row in document.get("rows", []) if row.get("variant") == "full"
    }
    return {
        "method": document.get("method", {}),
        "dataset": document.get("dataset", {}),
        "recommended": document.get("recommended", {}),
        "full_rows": full_rows,
    }


def list_sessions() -> list[dict[str, Any]]:
    labels_by_clip = Counter(label["clip_id"] for label in read_labels())
    sessions = []
    for clip_id, count in sorted(labels_by_clip.items()):
        manifest_path = CAPTURES_DIR / clip_id / "manifest.json"
        if not manifest_path.is_file():
            sessions.append({
                "session_id": clip_id,
                "display_name": clip_id,
                "label_count": count,
                "shot_count": 0,
                "ready": False,
                "missing": "capture manifest",
                "has_report": False,
            })
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report_path = RUNS_DIR / clip_id / "report.json"
        sessions.append({
            "session_id": clip_id,
            "display_name": manifest.get("display_name", clip_id),
            "label_count": count,
            "shot_count": len(manifest.get("shots", [])),
            "ready": all((manifest_path.parent / "shots" / shot["filename"]).is_file() for shot in manifest.get("shots", [])),
            "missing": None,
            "has_report": report_path.is_file(),
        })
    return sessions


def binary_needs_build() -> bool:
    return not BINARY_PATH.exists() or any(BINARY_PATH.stat().st_mtime < path.stat().st_mtime for path in SWIFT_SOURCES)


def build_binary() -> None:
    BINARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not binary_needs_build():
        return
    subprocess.run(
        [
            "xcrun",
            "swiftc",
            "-parse-as-library",
            "-module-cache-path",
            "/private/tmp/righty-dashboard-swift-cache",
            *(str(path) for path in SWIFT_SOURCES),
            "-o",
            str(BINARY_PATH),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def classify_case(label: dict[str, Any], prediction: dict[str, Any] | None) -> dict[str, Any]:
    expected = "reject" if not label["usable"] else ("head_shift" if label["head_shift"] else "no_shift")
    if prediction is None:
        outcome = "missing_event"
        verdict = "missing"
        decision: dict[str, Any] = {}
    else:
        decision = prediction.get("decision", {})
        verdict = decision.get("verdict", "missing")
        if label["usable"]:
            if verdict == "abstain":
                outcome = "abstained_usable"
            elif verdict == expected:
                outcome = "correct"
            else:
                outcome = "incorrect"
        elif verdict == "abstain":
            outcome = "safe_rejection"
        else:
            outcome = "unsafe_feedback"
    return {
        "clip_id": label["clip_id"],
        "shot_id": label["shot_id"],
        "start_ms": label["start_ms"],
        "end_ms": label["end_ms"],
        "usable": label["usable"],
        "failure_reason": label.get("failure_reason") or None,
        "expected": expected,
        "verdict": verdict,
        "outcome": outcome,
        "event_ms": prediction.get("eventMs") if prediction else None,
        "raw_shift_sw": decision.get("rawShiftSW"),
        "filtered_shift_sw": decision.get("filteredShiftSW"),
        "abstention_reasons": decision.get("abstentionReasons", []),
        "video_url": f"/media/{urllib.parse.quote(label['clip_id'])}/shots/{urllib.parse.quote(label['shot_id'])}.mp4",
    }


def build_report(labels_path: Path, run_directory: Path) -> dict[str, Any]:
    labels = read_labels(labels_path)
    dataset = label_summary(labels)
    rows = evaluate.evaluate(labels_path, run_directory)
    predictions = evaluate.read_predictions(run_directory)
    run_files = [path for path in sorted(run_directory.glob("*.json")) if path.name != "report.json"]
    run_document = json.loads(run_files[0].read_text(encoding="utf-8")) if run_files else {}
    cases = []
    extras = []
    for provider in evaluate.PROVIDERS:
        for variant in evaluate.VARIANTS:
            group = [item for item in predictions if item["provider"] == provider and item["variant"] == variant]
            pairs, unmatched = evaluate.match(labels, group)
            for label, prediction in pairs:
                cases.append({
                    "provider": provider,
                    "variant": variant,
                    **classify_case(label, prediction),
                })
            extras.extend({
                "provider": provider,
                "variant": variant,
                "clip_id": item.get("clipID"),
                "shot_id": item.get("shotID"),
                "event_ms": item.get("eventMs"),
            } for item in unmatched)

    shot_executions = run_document.get("shots", [])
    return {
        "schema_version": 2,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": dataset,
        "runtime": run_document.get("runtime", {}),
        "calibration": calibration_summary(),
        "providers": list(evaluate.PROVIDERS),
        "variants": list(evaluate.VARIANTS),
        "rows": rows,
        "cases": cases,
        "extras": extras,
        "diagnostics": {
            "shots_processed": len(shot_executions),
            "events_detected": sum(item.get("eventDetected", False) for item in shot_executions),
            "events_missing": sum(not item.get("eventDetected", False) for item in shot_executions),
        },
        "limitations": [
            "Latency and throughput are measured by offline replay on this Mac, not on the iPhone.",
            "This dataset contains one recording session and one primary shooter.",
            "Ground truth currently has one human annotator; inter-rater agreement is not measured.",
            "The shifted/no-shift classes are imbalanced, so balanced accuracy should accompany raw accuracy.",
            "Candidate windows originated from the same 2D wrist-phase proposal system; shot-event recall is not fully independent unless missed attempts were manually added.",
            f"Unreliable labels currently cover only {', '.join(dataset['failure_reasons']) or 'no failure types'}; add occlusion, out-of-frame, camera-motion, and wrong-angle examples before making broad safety claims.",
        ],
    }


def report_path(session_id: str) -> Path:
    return RUNS_DIR / session_id / "report.json"


def read_report(session_id: str) -> dict[str, Any] | None:
    path = report_path(session_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def start_evaluation(session_id: str) -> EvaluationJob:
    safe_session = Path(session_id).name
    manifest_path = CAPTURES_DIR / safe_session / "manifest.json"
    if safe_session != session_id or not manifest_path.is_file():
        raise FileNotFoundError("capture session not found")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    labels = [label for label in read_labels() if label["clip_id"] == session_id]
    if not labels:
        raise ValueError("this session has no completed labels")
    if len(labels) != len(manifest.get("shots", [])):
        raise ValueError(f"labels are incomplete: {len(labels)} labels for {len(manifest.get('shots', []))} shots")

    with JOBS_LOCK:
        active = next((job for job in JOBS.values() if job.status in {"queued", "compiling", "running", "scoring"}), None)
        if active:
            return active
        job = EvaluationJob(id=uuid.uuid4().hex, session_id=session_id, total=len(labels))
        JOBS[job.id] = job

    def run() -> None:
        try:
            with RUN_LOCK:
                job.status = "compiling"
                job.message = "Preparing the shared Swift evaluation runner."
                build_binary()
                run_directory = RUNS_DIR / session_id
                run_directory.mkdir(parents=True, exist_ok=True)
                output_path = run_directory / "run.json"
                temporary_path = run_directory / "run.pending.json"
                temporary_path.unlink(missing_ok=True)
                job.status = "running"
                job.message = "Replaying Vision 2D and Vision 3D."
                process = subprocess.Popen(
                    [str(BINARY_PATH), str(manifest_path), str(temporary_path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                assert process.stderr is not None
                diagnostics: list[str] = []
                for line in process.stderr:
                    match = re.match(r"RIGHTY_PROGRESS (\d+) (\d+) (\S+)", line.strip())
                    if match:
                        job.completed = int(match.group(1))
                        job.total = int(match.group(2))
                        job.current_shot = match.group(3)
                        job.message = f"Finished {job.current_shot} ({job.completed} of {job.total})."
                    elif line.strip():
                        diagnostics.append(line.strip())
                        diagnostics = diagnostics[-20:]
                return_code = process.wait()
                if return_code:
                    detail = " ".join(diagnostics)
                    raise RuntimeError(f"Swift evaluator exited with status {return_code}{': ' + detail if detail else ''}")
                os.replace(temporary_path, output_path)
                job.status = "scoring"
                job.message = "Scoring predictions and assembling ablations."
                report = build_report(LABELS_PATH, run_directory)
                destination = report_path(session_id)
                temporary_report = destination.with_suffix(".pending.json")
                temporary_report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                os.replace(temporary_report, destination)
                job.status = "done"
                job.completed = job.total
                job.message = "Evaluation complete."
        except subprocess.CalledProcessError as error:
            job.status = "error"
            detail = (error.stderr or error.stdout or str(error)).strip()
            job.error = detail[-2_000:]
            job.message = "Could not prepare the Swift evaluator."
        except Exception as error:
            job.status = "error"
            job.error = str(error)
            job.message = "Evaluation failed."

    threading.Thread(target=run, daemon=True).start()
    return job


class Handler(BaseHTTPRequestHandler):
    server_version = "RightyEvaluationLab/1.0"

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        try:
            if path == "/api/status":
                sessions = list_sessions()
                return self.json_response({
                    "labels": label_summary(read_labels()),
                    "calibration": calibration_summary(),
                    "sessions": sessions,
                    "active_job": next((job.payload() for job in JOBS.values() if job.status not in {"done", "error"}), None),
                })
            if path.startswith("/api/jobs/"):
                job_id = path.removeprefix("/api/jobs/")
                with JOBS_LOCK:
                    job = JOBS.get(job_id)
                if not job:
                    return self.error_response(HTTPStatus.NOT_FOUND, "job not found")
                return self.json_response(job.payload())
            if path == "/api/report":
                session_id = urllib.parse.parse_qs(parsed.query).get("session_id", [""])[0]
                report = read_report(session_id)
                if report is None:
                    return self.error_response(HTTPStatus.NOT_FOUND, "evaluation has not been run yet")
                return self.json_response(report)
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
        path = urllib.parse.urlparse(self.path).path
        try:
            if path != "/api/run":
                return self.error_response(HTTPStatus.NOT_FOUND, "endpoint not found")
            body = self.read_json()
            job = start_evaluation(body.get("session_id", ""))
            self.json_response(job.payload(), status=HTTPStatus.ACCEPTED)
        except (ValueError, KeyError) as error:
            self.error_response(HTTPStatus.BAD_REQUEST, str(error))
        except FileNotFoundError as error:
            self.error_response(HTTPStatus.NOT_FOUND, str(error))
        except Exception as error:
            self.error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(error))

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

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

    def file_response(self, path: Path) -> None:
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
        self.end_headers()
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    # Browsers routinely cancel range requests while scrubbing video.
                    return
                remaining -= len(chunk)

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"[evaluation] {format % args}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    url = f"http://{args.host}:{args.port}"
    print(f"Righty Evaluation Lab: {url}", flush=True)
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
