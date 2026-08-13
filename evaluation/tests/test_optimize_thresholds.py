import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))
import optimize_thresholds


class ThresholdOptimizationTests(unittest.TestCase):
    def test_selects_midpoint_that_separates_classes(self):
        examples = [
            {"score": 0.01, "head_shift": False},
            {"score": 0.03, "head_shift": False},
            {"score": 0.09, "head_shift": True},
            {"score": 0.12, "head_shift": True},
        ]
        selected = optimize_thresholds.select_threshold(examples)
        self.assertEqual(1.0, selected["balanced_accuracy"])
        self.assertAlmostEqual(0.06, selected["threshold"])

    def test_stratified_split_randomizes_both_classes(self):
        examples = [
            {"score": index / 100, "head_shift": expected, "shot_id": f"{expected}-{index}"}
            for expected in (False, True)
            for index in range(10)
        ]
        train, test = optimize_thresholds.stratified_split(examples, seed=7, test_fraction=0.3)
        self.assertEqual(6, len(test))
        self.assertEqual({False, True}, {item["head_shift"] for item in test})
        self.assertNotEqual([item["shot_id"] for item in examples[-6:]], [item["shot_id"] for item in test])

    def test_optimizer_uses_all_shots_for_final_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.csv"
            labels.write_text(
                "clip_id,shot_id,start_ms,end_ms,usable,head_shift,failure_reason,notes\n"
                "clip,shot-001,0,100,true,false,,\n"
                "clip,shot-002,200,300,true,false,,\n"
                "clip,shot-003,400,500,true,true,,\n"
                "clip,shot-004,600,700,true,true,,\n",
                encoding="utf-8",
            )
            predictions = []
            for provider in ("vision_2d", "vision_3d"):
                for variant in ("raw", "filter_only", "gates_only", "full"):
                    for index, score in enumerate((0.01, 0.03, 0.09, 0.12), 1):
                        predictions.append({
                            "clipID": "clip",
                            "shotIndex": index,
                            "eventMs": (index - 1) * 200 + 50,
                            "provider": provider,
                            "variant": variant,
                            "decision": {"verdict": "no_shift", "filteredShiftSW": score},
                        })
            run = root / "run.json"
            run.write_text(json.dumps({"predictions": predictions}), encoding="utf-8")
            report = optimize_thresholds.optimize(
                labels,
                run,
                seed=1,
                trials=10,
                bootstraps=10,
                test_fraction=0.5,
            )
            self.assertTrue(report["method"]["uses_all_usable_shots_for_final_selection"])
            self.assertAlmostEqual(0.06, report["recommended"]["vision_2d"]["shift_threshold_sw"])
            self.assertIsNone(report["recommended"]["vision_3d"]["shift_threshold_sw"])
            self.assertEqual(8, len(report["rows"]))


if __name__ == "__main__":
    unittest.main()
