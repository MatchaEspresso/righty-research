import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch


MODULE_PATH = Path(__file__).parents[1] / "labeler" / "server.py"
SPEC = importlib.util.spec_from_file_location("righty_labeler", MODULE_PATH)
labeler = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = labeler
SPEC.loader.exec_module(labeler)


class ShotWindowTests(unittest.TestCase):
    def test_candidate_window_clamps_to_video(self):
        first = labeler.make_shot(event_ms=750, duration_ms=10_000, index=1)
        last = labeler.make_shot(event_ms=9_700, duration_ms=10_000, index=2)

        self.assertEqual((first["start_ms"], first["end_ms"]), (0, 1_750))
        self.assertEqual((last["start_ms"], last["end_ms"]), (7_700, 10_000))
        self.assertEqual(first["filename"], "shot-001.mp4")

    def test_clip_uses_first_audio_track_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "shot-001.mp4"
            with patch.object(labeler.subprocess, "run") as run, patch.object(labeler.os, "replace"):
                labeler.render_shot(Path("iphone.mov"), destination, 0, 3_000)

            command = run.call_args.args[0]
            self.assertIn("0:a:0?", command)
            self.assertNotIn("0:a?", command)

    def test_clip_error_includes_ffmpeg_detail(self):
        error = labeler.subprocess.CalledProcessError(
            234,
            ["ffmpeg"],
            stderr="Decoding requested, but no decoder found for: none",
        )
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "shot-001.mp4"
            with patch.object(labeler.subprocess, "run", side_effect=error):
                with self.assertRaisesRegex(RuntimeError, "no decoder found"):
                    labeler.render_shot(Path("iphone.mov"), destination, 0, 3_000)


class StaticLaunchTests(unittest.TestCase):
    def test_direct_file_uses_relative_assets_and_local_handoff(self):
        static_dir = MODULE_PATH.parent / "static"
        html = (static_dir / "index.html").read_text(encoding="utf-8")
        javascript = (static_dir / "app.js").read_text(encoding="utf-8")

        self.assertIn('href="./styles.css"', html)
        self.assertIn('src="./app.js"', html)
        self.assertIn('window.location.protocol === "file:"', javascript)
        self.assertIn('http://127.0.0.1:8765', javascript)
        self.assertIn('?import=1', javascript)


class LabeledExportTests(unittest.TestCase):
    def test_export_orders_no_shift_before_right_shift(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            captures = root / "captures"
            exports = root / "exports"
            labels_path = root / "labels.csv"
            session_id = "today-1234abcd"
            session_dir = captures / session_id
            shots_dir = session_dir / "shots"
            shots_dir.mkdir(parents=True)
            shots = [
                {"shot_id": "shot-001", "start_ms": 0, "end_ms": 3_000, "filename": "shot-001.mp4"},
                {"shot_id": "shot-002", "start_ms": 4_000, "end_ms": 7_000, "filename": "shot-002.mp4"},
                {"shot_id": "shot-003", "start_ms": 8_000, "end_ms": 11_000, "filename": "shot-003.mp4"},
            ]
            (session_dir / "manifest.json").write_text(json.dumps({
                "session_id": session_id,
                "display_name": "today",
                "shots": shots,
            }))
            for shot in shots:
                (shots_dir / shot["filename"]).write_bytes(shot["shot_id"].encode())

            labels = {
                session_id: {
                    "shot-001": {
                        "clip_id": session_id, "shot_id": "shot-001", "start_ms": 0, "end_ms": 3_000,
                        "usable": True, "head_shift": False, "failure_reason": "", "notes": "",
                    },
                    "shot-002": {
                        "clip_id": session_id, "shot_id": "shot-002", "start_ms": 4_000, "end_ms": 7_000,
                        "usable": False, "head_shift": None, "failure_reason": "occluded", "notes": "",
                    },
                    "shot-003": {
                        "clip_id": session_id, "shot_id": "shot-003", "start_ms": 8_000, "end_ms": 11_000,
                        "usable": True, "head_shift": True, "failure_reason": "", "notes": "",
                    },
                }
            }
            with patch.object(labeler, "CAPTURES_DIR", captures), \
                 patch.object(labeler, "EXPORTS_DIR", exports), \
                 patch.object(labeler, "LABELS_PATH", labels_path):
                labeler.rewrite_labels(labels)
                export_path = labeler.build_labeled_export(session_id)

                with zipfile.ZipFile(export_path) as archive:
                    names = archive.namelist()
                    self.assertLess(names.index("01_no_right_shift/shot-001.mp4"), names.index("02_right_shift/shot-003.mp4"))
                    self.assertNotIn("shot-002.mp4", "\n".join(names))
                    self.assertIn("Excluded unusable clips: 1", archive.read("README.txt").decode())


class LabelPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.captures = self.root / "captures"
        self.labels = self.root / "labels.csv"
        self.session_id = "today-1234abcd"
        session_dir = self.captures / self.session_id
        session_dir.mkdir(parents=True)
        (session_dir / "manifest.json").write_text(json.dumps({
            "session_id": self.session_id,
            "display_name": "today",
            "duration_ms": 10_000,
            "shots": [{
                "shot_id": "shot-001",
                "start_ms": 1_000,
                "end_ms": 4_000,
                "event_ms": 3_000,
                "filename": "shot-001.mp4",
            }],
        }))
        self.patches = [
            patch.object(labeler, "CAPTURES_DIR", self.captures),
            patch.object(labeler, "LABELS_PATH", self.labels),
        ]
        for item in self.patches:
            item.start()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temporary.cleanup()

    def test_usable_label_requires_head_shift(self):
        with self.assertRaisesRegex(ValueError, "head-shift"):
            labeler.validate_label({
                "clip_id": self.session_id,
                "shot_id": "shot-001",
                "usable": True,
                "head_shift": None,
            })

    def test_unusable_label_requires_reason(self):
        with self.assertRaisesRegex(ValueError, "choose why"):
            labeler.validate_label({
                "clip_id": self.session_id,
                "shot_id": "shot-001",
                "usable": False,
                "head_shift": None,
                "failure_reason": "",
            })

    def test_save_round_trips_mvp_label(self):
        labeler.save_label({
            "clip_id": self.session_id,
            "shot_id": "shot-001",
            "usable": True,
            "head_shift": False,
            "notes": "clear rear view",
        })

        saved = labeler.read_labels()[self.session_id]["shot-001"]
        self.assertTrue(saved["usable"])
        self.assertFalse(saved["head_shift"])
        self.assertEqual(saved["notes"], "clear rear view")

    def test_unusable_cannot_keep_head_shift(self):
        with self.assertRaisesRegex(ValueError, "cannot have"):
            labeler.validate_label({
                "clip_id": self.session_id,
                "shot_id": "shot-001",
                "usable": False,
                "head_shift": True,
                "failure_reason": "occluded",
            })


if __name__ == "__main__":
    unittest.main()
