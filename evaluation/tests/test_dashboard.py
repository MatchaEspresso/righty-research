import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "dashboard" / "server.py"
SPEC = importlib.util.spec_from_file_location("righty_dashboard", MODULE_PATH)
dashboard = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = dashboard
SPEC.loader.exec_module(dashboard)


class ReportTests(unittest.TestCase):
    def test_report_contains_two_pipeline_ablations_and_rejection_cases(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.csv"
            labels.write_text(
                "clip_id,shot_id,start_ms,end_ms,usable,head_shift,failure_reason,notes\n"
                "clip,shot-001,0,100,true,true,,\n"
                "clip,shot-002,200,300,true,false,,\n"
                "clip,shot-003,400,500,false,,occluded,\n",
                encoding="utf-8",
            )
            predictions = []
            for provider in dashboard.evaluate.PROVIDERS:
                for variant in dashboard.evaluate.VARIANTS:
                    predictions.extend([
                        self.prediction(provider, variant, 1, 50, "head_shift"),
                        self.prediction(provider, variant, 2, 250, "no_shift"),
                        self.prediction(provider, variant, 3, 450, "abstain", ["low_window_coverage"]),
                    ])
            (root / "run.json").write_text(json.dumps({
                "runtime": {"processedVideoMs": 9000, "wallClockMs": 3000, "framesProcessed": 90},
                "shots": [
                    {"shotID": "shot-001", "eventDetected": True},
                    {"shotID": "shot-002", "eventDetected": True},
                    {"shotID": "shot-003", "eventDetected": True},
                ],
                "frames": [{
                    "timestampMs": index * 100,
                    "vision2DMs": 4,
                    "vision3DMs": 9,
                    "totalAnalysisMs": 13,
                    "droppedFrames": 0,
                    "vision2D": {"available": True},
                    "vision3D": {"available": True},
                } for index in range(90)],
                "predictions": predictions,
            }), encoding="utf-8")

            report = dashboard.build_report(labels, root)

            self.assertEqual(8, len(report["rows"]))
            self.assertEqual(3, report["dataset"]["total"])
            self.assertEqual(3, report["diagnostics"]["events_detected"])
            full_cases = [case for case in report["cases"] if case["variant"] == "full"]
            self.assertEqual(6, len(full_cases))
            self.assertEqual(2, sum(case["outcome"] == "safe_rejection" for case in full_cases))
            self.assertTrue(all(row["unreliable_rejection_rate"] == 1 for row in report["rows"]))

    @staticmethod
    def prediction(provider, variant, shot_index, event_ms, verdict, reasons=None):
        return {
            "clipID": "clip",
            "shotID": f"shot-{shot_index:03d}",
            "shotIndex": shot_index,
            "eventMs": event_ms,
            "provider": provider,
            "variant": variant,
            "decision": {
                "verdict": verdict,
                "abstentionReasons": reasons or [],
                "rawShiftSW": None,
                "filteredShiftSW": None,
            },
        }


class DashboardStaticTests(unittest.TestCase):
    def test_interface_exposes_run_ablation_and_failure_views(self):
        static = MODULE_PATH.parent / "static"
        html = (static / "index.html").read_text(encoding="utf-8")
        javascript = (static / "app.js").read_text(encoding="utf-8")

        self.assertIn("Run both pipelines", html)
        self.assertIn("Ablation study", html)
        self.assertIn("Decision thresholds", html)
        self.assertIn("Failure and rejection cases", html)
        self.assertIn('variant === "full"', javascript)
        self.assertIn("unsafe_feedback", javascript)


if __name__ == "__main__":
    unittest.main()
