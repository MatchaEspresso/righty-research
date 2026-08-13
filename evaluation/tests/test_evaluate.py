import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import evaluate


class EvaluateTests(unittest.TestCase):
    def test_generated_report_is_not_counted_as_another_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = {
                "predictions": [],
                "runtime": {
                    "processedVideoMs": 1000,
                    "wallClockMs": 500,
                    "framesProcessed": 10,
                },
            }
            (root / "run.json").write_text(json.dumps(run), encoding="utf-8")
            (root / "report.json").write_text(
                json.dumps({"schema_version": 2, "runtime": run["runtime"], "rows": []}),
                encoding="utf-8",
            )

            runtime = evaluate.runtime_metrics(root)

            self.assertEqual(1000, runtime["processed_video_duration_ms"])
            self.assertEqual(500, runtime["evaluation_wall_clock_ms"])
            self.assertEqual(20.0, runtime["effective_processed_fps"])
            self.assertEqual(10.0, runtime["sampled_input_fps"])

    def test_eight_rows_and_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.csv"
            labels.write_text(
                "clip_id,shot_id,start_ms,end_ms,usable,head_shift,failure_reason,notes\n"
                "clip,s1,0,100,true,true,,\n"
                "clip,s2,200,300,false,,head_occluded,\n",
                encoding="utf-8",
            )
            predictions = []
            for provider in evaluate.PROVIDERS:
                for variant in evaluate.VARIANTS:
                    predictions.extend([
                        {"clipID": "clip", "shotIndex": 1, "eventMs": 50, "provider": provider, "variant": variant, "decision": {"verdict": "head_shift"}},
                        {"clipID": "clip", "shotIndex": 2, "eventMs": 250, "provider": provider, "variant": variant, "decision": {"verdict": "abstain"}},
                    ])
            (root / "run.json").write_text(json.dumps({"predictions": predictions}), encoding="utf-8")
            rows = evaluate.evaluate(labels, root)
            self.assertEqual(8, len(rows))
            self.assertTrue(all(row["unsafe_feedback"] == 0 for row in rows))
            self.assertTrue(all(row["explicit_unreliable_rejections"] == 1 for row in rows))


if __name__ == "__main__":
    unittest.main()
