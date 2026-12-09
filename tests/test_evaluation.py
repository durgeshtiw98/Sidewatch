import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

from blindspot.config import Config
from blindspot.evaluation import Metrics
from blindspot.replay import evaluate_scenarios, main, read_jsonl, run_manifest
from blindspot.synthetic import frames_for, split_for


def item(label="pedestrian", ttc=1.0, bbox=None):
    return {"label": label, "ttc_s": ttc, "bbox": bbox or [0, 0, 20, 40]}


class MetricTests(unittest.TestCase):
    def test_duplicate_prediction_is_false_positive(self):
        metrics = Metrics()
        metrics.add({"status": "ok", "objects": [item(), item()]}, [item(ttc=1.15)])
        report = metrics.report()
        self.assertEqual(report["true_positives"], 1)
        self.assertEqual(report["false_positives"], 1)
        self.assertAlmostEqual(report["precision"], 0.5)
        self.assertAlmostEqual(report["ttc_mae_ms"], 150.0)

    def test_missing_predictions_reduce_ttc_coverage(self):
        metrics = Metrics()
        metrics.add({"status": "ok", "objects": []}, [item()])
        report = metrics.report()
        self.assertEqual(report["false_negatives"], 1)
        self.assertEqual(report["missed_collision_objects"], 1)
        self.assertEqual(report["ttc_coverage"], 0.0)
        self.assertIsNone(report["ttc_mae_ms"])

    def test_wrong_class_is_fp_and_fn(self):
        metrics = Metrics()
        metrics.add({"status": "ok", "objects": [item("vehicle")]}, [item()])
        report = metrics.report()
        self.assertEqual(report["false_positives"], 1)
        self.assertEqual(report["false_negatives"], 1)
        self.assertEqual(report["true_positives"], 0)

    def test_no_collision_and_warmup(self):
        metrics = Metrics()
        metrics.add({"status": "ok", "objects": [item(ttc=1)]}, [item(ttc=None)])
        metrics.add({"status": "ok", "objects": [item(ttc=None)]}, [item(ttc=2)])
        report = metrics.report()
        self.assertEqual(report["false_collision_objects"], 1)
        self.assertEqual(report["missed_collision_objects"], 1)
        self.assertIsNone(report["ttc_mae_ms"])

    def test_stale_frame_counts_as_missing_detection(self):
        metrics = Metrics()
        metrics.add({"status": "stale_ego", "objects": []}, [item()])
        self.assertEqual(metrics.report()["stale_ego_frames"], 1)
        self.assertEqual(metrics.report()["recall"], 0)

    def test_invalid_truth_rejected(self):
        for truth in (item(ttc=float("nan")), item(ttc=-1), item(label="unknown"), item(bbox=[0, 0, -1, 5])):
            with self.assertRaises(ValueError):
                Metrics().add({"status": "ok", "objects": []}, [truth])


class ReplayTests(unittest.TestCase):
    def test_simulation_deterministic(self):
        self.assertEqual(list(frames_for("a", 3)), list(frames_for("a", 3)))
        self.assertNotEqual(list(frames_for("a", 3)), list(frames_for("b", 3)))

    def test_split_is_by_scenario(self):
        ids = [f"scenario-{i}" for i in range(50)]
        for split in ("train", "validation", "test"):
            expected = sum(split_for(sid) == split for sid in ids)
            result = evaluate_scenarios(((sid, lambda sid=sid: frames_for(sid)) for sid in ids), selected_split=split)
            self.assertEqual(result["scenarios_evaluated"], expected)
            self.assertEqual(result["metrics"]["frames"], expected*12)

    def test_tracking_resets_between_scenarios(self):
        one_frame = lambda: list(frames_for("same"))[:1]
        result = evaluate_scenarios([("one", one_frame), ("two", one_frame)], selected_split="all")
        self.assertEqual(result["scenarios_evaluated"], 2)
        self.assertEqual(result["metrics"]["ttc_evaluated_pairs"], 0)

    def test_duplicate_ids_and_empty_scenarios_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_scenarios([("x", lambda: frames_for("x")), ("x", lambda: frames_for("x"))], selected_split="all")
        with self.assertRaises(ValueError):
            evaluate_scenarios([("x", lambda: [])], selected_split="all")
        with self.assertRaises(ValueError):
            evaluate_scenarios([], selected_split="test")

    def test_jsonl_manifest_end_to_end(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            frames = list(frames_for("fixture"))
            (root/"frames.jsonl").write_text("\n".join(json.dumps(f) for f in frames))
            manifest = {"schema_version": 1, "kind": "observations", "scenarios": [{"id": "fixture", "frames": "frames.jsonl"}]}
            (root/"manifest.json").write_text(json.dumps(manifest))
            with redirect_stdout(StringIO()):
                main(["--manifest", str(root/"manifest.json"), "--split", "all", "--output", str(root/"result.json")])
            result = json.loads((root/"result.json").read_text())
            self.assertEqual(result["metrics"]["frames"], 12)
            self.assertEqual(len(result["manifest_sha256"]), 64)

    def test_small_synthetic_manifest(self):
        result = run_manifest("examples/synthetic.json", Config(), "test")
        self.assertTrue(result["synthetic"])
        self.assertEqual(result["scenarios_in_pool"], 200)
        self.assertEqual(result["scenarios_evaluated"], 38)
        self.assertGreater(result["metrics"]["missed_collision_objects"], 0)

    def test_backwards_time_rejected_even_when_ego_is_stale(self):
        frames = list(frames_for("stale"))[:2]
        frames[0]["timestamp"], frames[1]["timestamp"] = 5, 4
        with self.assertRaisesRegex(ValueError, "Non-monotonic"):
            evaluate_scenarios([("stale", lambda: frames)], selected_split="all")

    def test_bad_json_and_unknown_config_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/"bad.json"
            path.write_text("{bad}")
            with self.assertRaisesRegex(ValueError, "Invalid JSON"):
                list(read_jsonl(path))
            path.write_text('{"typo": 1}')
            with self.assertRaisesRegex(ValueError, "Unknown configuration"):
                Config.load(path)
