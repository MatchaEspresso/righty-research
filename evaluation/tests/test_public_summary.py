import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import export_public_summary


class PublicSummaryTests(unittest.TestCase):
    def test_frozen_pilot_artifact_reproduces_documented_full_2d_metrics(self):
        path = Path(__file__).parents[1] / "results" / "pilot-001.predictions.json"
        summary = json.loads(path.read_text(encoding="utf-8"))
        attempts = summary["attempts"]

        self.assertEqual(63, len(attempts))
        self.assertTrue(all(len(attempt["outputs"]) == 8 for attempt in attempts))
        serialized = json.dumps(summary).lower()
        for forbidden in ("/users/", "timothy", "img_", "shot-", ".mp4", ".mov"):
            self.assertNotIn(forbidden, serialized)

        usable = [attempt for attempt in attempts if attempt["label"]["usable"]]
        unreliable = [attempt for attempt in attempts if not attempt["label"]["usable"]]

        def full_2d(attempt):
            return next(
                output for output in attempt["outputs"]
                if output["provider"] == "vision_2d" and output["variant"] == "full"
            )

        judged = [attempt for attempt in usable if full_2d(attempt)["verdict"] != "abstain"]
        correct = sum(full_2d(attempt)["verdict"] == attempt["label"]["target"] for attempt in judged)
        shifted = [attempt for attempt in usable if attempt["label"]["target"] == "head_shift"]
        steady = [attempt for attempt in usable if attempt["label"]["target"] == "no_shift"]
        shift_recall = sum(full_2d(attempt)["verdict"] == "head_shift" for attempt in shifted) / len(shifted)
        no_shift_recall = sum(full_2d(attempt)["verdict"] == "no_shift" for attempt in steady) / len(steady)
        rejected = sum(full_2d(attempt)["verdict"] == "abstain" for attempt in unreliable)
        unsafe = sum(full_2d(attempt)["verdict"] in {"head_shift", "no_shift"} for attempt in unreliable)

        self.assertAlmostEqual(0.8611111111, correct / len(usable))
        self.assertAlmostEqual(0.8115384615, (shift_recall + no_shift_recall) / 2)
        self.assertEqual(2, rejected)
        self.assertEqual(23, unsafe)
        self.assertAlmostEqual(
            9.3406868275,
            summary["runtime"]["frames_processed"] * 1000 / summary["runtime"]["wall_clock_ms"],
        )

    def test_export_uses_anonymous_attempt_ids_and_all_eight_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.csv"
            labels.write_text(
                "clip_id,shot_id,start_ms,end_ms,usable,head_shift,failure_reason,notes\n"
                "private-clip,private-shot,0,100,true,true,,private note\n",
                encoding="utf-8",
            )
            predictions = []
            for provider in export_public_summary.PUBLIC_PROVIDERS:
                for variant in export_public_summary.PUBLIC_VARIANTS:
                    predictions.append({
                        "clipID": "private-clip",
                        "shotID": "private-shot",
                        "shotIndex": 1,
                        "eventMs": 50,
                        "provider": provider,
                        "variant": variant,
                        "decision": {
                            "verdict": "head_shift",
                            "rawShiftSW": 0.1,
                            "filteredShiftSW": 0.09,
                            "abstentionReasons": [],
                            "validBaselineSamples": 3,
                            "validMotionSamples": 4,
                            "baselineCoverage": 1.0,
                            "motionCoverage": 0.8,
                        },
                    })
            run = root / "run.json"
            run.write_text(json.dumps({
                "predictions": predictions,
                "frames": [{
                    "vision2D": {"available": True},
                    "vision3D": {"available": True},
                    "vision2DMs": 1.0,
                    "vision3DMs": 2.0,
                    "totalAnalysisMs": 3.0,
                    "droppedFrames": 0,
                }],
                "runtime": {
                    "executionKind": "test",
                    "analysisIntervalMs": 100,
                    "processedVideoMs": 100,
                    "wallClockMs": 50,
                    "framesProcessed": 1,
                    "operatingSystem": "private system",
                },
            }), encoding="utf-8")
            report = root / "report.json"
            report.write_text(json.dumps({"rows": []}), encoding="utf-8")
            calibration = root / "calibration.json"
            calibration.write_text(json.dumps({
                "dataset": {"clip_ids": ["private-clip"], "usable_shots": 1},
                "method": {"seed": 1},
                "recommended": {},
                "rows": [],
            }), encoding="utf-8")

            summary = export_public_summary.build_summary(labels, run, report, calibration)
            serialized = json.dumps(summary)

            self.assertEqual("attempt-001", summary["attempts"][0]["attempt_id"])
            self.assertEqual(8, len(summary["attempts"][0]["outputs"]))
            self.assertNotIn("private-clip", serialized)
            self.assertNotIn("private-shot", serialized)
            self.assertNotIn("private note", serialized)
            self.assertNotIn("private system", serialized)


if __name__ == "__main__":
    unittest.main()
