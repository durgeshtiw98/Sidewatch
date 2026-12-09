"""Independent geometry checks, coordinate invariance, and failure regressions.

Generated checks test implementation consistency under the stated planar model;
they are not recordings, image inference, or evidence of real-world accuracy.
"""

from dataclasses import asdict
import math
import random
import unittest

from blindspot.config import Config
from blindspot.evaluation import Metrics, iou
from blindspot.geometry import time_to_collision
from blindspot.pipeline import Pipeline, severity
from blindspot.replay import evaluate_scenarios
from blindspot.synthetic import frames_for, split_for
from blindspot.types import Detection, EgoState


def boundary_reference(x, y, vx, vy, length, width, radius, horizon):
    """Enumerate boundary-crossing events, independently of the slab algorithm."""
    xmin, xmax = -length-radius, radius
    ymin, ymax = -width/2-radius, width/2+radius
    def inside(t):
        px, py = x+vx*t, y+vy*t
        return xmin-1e-10 <= px <= xmax+1e-10 and ymin-1e-10 <= py <= ymax+1e-10
    if inside(0):
        return 0.0
    events = []
    if vx != 0:
        events.extend(((xmin-x)/vx, (xmax-x)/vx))
    if vy != 0:
        events.extend(((ymin-y)/vy, (ymax-y)/vy))
    possible = [t for t in events if 0 <= t <= horizon and inside(t)]
    return min(possible) if possible else None


def det(x, y=0, label="pedestrian", confidence=0.9):
    return Detection(label, confidence, (0, 0, 20, 40), x, y)


def item(ttc=1.0, label="pedestrian", bbox=(0, 0, 20, 40)):
    return {"ttc_s": ttc, "label": label, "bbox": list(bbox)}


class CollisionReferenceTests(unittest.TestCase):
    def assert_ttc_equal(self, actual, expected):
        if expected is None:
            self.assertIsNone(actual)
        else:
            self.assertIsNotNone(actual)
            self.assertAlmostEqual(actual, expected, places=8)

    def test_10000_random_cases_against_independent_boundary_reference(self):
        rng = random.Random(90712)
        for i in range(10000):
            args = (rng.uniform(-30, 30), rng.uniform(-15, 15), rng.uniform(-15, 15),
                    rng.uniform(-8, 8), rng.uniform(3, 15), rng.uniform(1, 4),
                    rng.uniform(0.1, 1.5), rng.uniform(1, 12))
            with self.subTest(case=i):
                self.assert_ttc_equal(time_to_collision(*args), boundary_reference(*args))

    def test_1000_left_right_reflections_and_unit_scalings(self):
        rng = random.Random(6649)
        for i in range(1000):
            x, y, vx, vy = (rng.uniform(-20, 20) for _ in range(4))
            expected = time_to_collision(x, y, vx, vy, 8, 2.5, 0.35)
            with self.subTest(case=i):
                self.assert_ttc_equal(time_to_collision(x, -y, vx, -vy, 8, 2.5, 0.35), expected)
                scale = rng.uniform(0.1, 10)
                self.assert_ttc_equal(time_to_collision(x*scale, y*scale, vx*scale, vy*scale,
                                                        8*scale, 2.5*scale, 0.35*scale), expected)

    def test_small_nonzero_velocity_can_cross_a_nearby_boundary(self):
        actual = time_to_collision(0.35+2e-9, 0, -5e-10, 0, 8, 2.5, 0.35)
        self.assertIsNotNone(actual)
        self.assertAlmostEqual(actual, 4.0, places=6)

    def test_horizon_boundary_is_inclusive(self):
        self.assertAlmostEqual(time_to_collision(8.35, 0, -1, 0, 8, 2.5, 0.35), 8)
        self.assertIsNone(time_to_collision(8.35001, 0, -1, 0, 8, 2.5, 0.35))

    def test_parallel_motion_and_corner_contact(self):
        self.assertIsNone(time_to_collision(10, 2, -5, 0, 8, 2.5, 0.35))
        self.assertAlmostEqual(time_to_collision(2.35, 3.6, -1, -1, 8, 2.5, 0.35), 2)


class TrackingRegressionTests(unittest.TestCase):
    def test_1000_global_coordinate_rotations_and_translations_preserve_ttc(self):
        rng = random.Random(4219)
        for i in range(1000):
            yaw, tx, ty = rng.uniform(-math.pi, math.pi), rng.uniform(-1000, 1000), rng.uniform(-1000, 1000)
            speed = rng.uniform(1, 10)
            initial = rng.uniform(3, 10)
            pipeline = Pipeline()
            first = pipeline.process(0, [det(initial)], EgoState(0, tx, ty, yaw, speed))["objects"][0]
            x = initial-speed*0.1
            second = pipeline.process(0.1, [det(x)], EgoState(0.1, tx+speed*0.1*math.cos(yaw),
                                                       ty+speed*0.1*math.sin(yaw), yaw, speed))["objects"][0]
            with self.subTest(case=i):
                self.assertEqual(first["track_id"], second["track_id"])
                expected = max(0.0, (x-0.35)/speed)
                if expected > 8:
                    self.assertIsNone(second["ttc_s"])
                else:
                    self.assertAlmostEqual(second["ttc_s"], expected, places=7)
                self.assertAlmostEqual(second["relative_vx"], -speed, places=7)
                self.assertAlmostEqual(second["relative_vy"], 0, places=7)

    def test_crossing_pedestrian_warns_with_stationary_ego(self):
        pipeline = Pipeline()
        pipeline.process(0, [det(-4, 4)], EgoState(0, 0, 0, 0, 0))
        obj = pipeline.process(0.1, [det(-4, 3.9)], EgoState(0.1, 0, 0, 0, 0))["objects"][0]
        self.assertAlmostEqual(obj["ttc_s"], 2.3)
        self.assertEqual(obj["severity"], "warning")

    def test_reverse_truck_predicts_rear_impact(self):
        pipeline = Pipeline()
        pipeline.process(0, [det(-12)], EgoState(0, 0, 0, 0, -2))
        obj = pipeline.process(0.1, [det(-11.8)], EgoState(0.1, -0.2, 0, 0, -2))["objects"][0]
        self.assertAlmostEqual(obj["ttc_s"], 1.725)

    def test_faster_leading_object_is_receding(self):
        pipeline = Pipeline()
        pipeline.process(0, [det(10)], EgoState(0, 0, 0, 0, 5))
        obj = pipeline.process(0.1, [det(10.2)], EgoState(0.1, 0.5, 0, 0, 5))["objects"][0]
        self.assertIsNone(obj["ttc_s"])
        self.assertEqual(obj["severity"], "clear")

    def test_short_detection_gap_recovers_identity_without_ghost_warning(self):
        pipeline = Pipeline()
        first = pipeline.process(0, [det(10)], EgoState(0, 0, 0, 0, 5))["objects"][0]
        missed = pipeline.process(0.1, [], EgoState(0.1, 0.5, 0, 0, 5))
        self.assertEqual(missed["objects"], [])
        recovered = pipeline.process(0.2, [det(9)], EgoState(0.2, 1, 0, 0, 5))["objects"][0]
        self.assertEqual(recovered["track_id"], first["track_id"])
        self.assertAlmostEqual(recovered["relative_vx"], -5)

    def test_invalid_lidar_does_not_consume_frame_or_delete_tracks(self):
        pipeline = Pipeline()
        pipeline.process(0, [det(10)], EgoState(0, 0, 0, 0, 5))
        before = {tid: asdict(track) for tid, track in pipeline.tracks.items()}
        with self.assertRaises(ValueError):
            pipeline.process(1, [det(5)], EgoState(1, 5, 0, 0, 5), [[float("nan"), 0]], 1)
        self.assertEqual(pipeline.last_timestamp, 0)
        self.assertEqual({tid: asdict(track) for tid, track in pipeline.tracks.items()}, before)
        self.assertEqual(pipeline.process(1, [det(5)], EgoState(1, 5, 0, 0, 5))["status"], "ok")

    def test_lidar_assignment_uses_nearest_pair_independent_of_detection_order(self):
        state = EgoState(0, 0, 0, 0, 0)
        for observations in ([det(10), det(10.4)], [det(10.4), det(10)]):
            objects = Pipeline().process(0, observations, state, [[10.35, 0]], 0)["objects"]
            by_x = {original.x: obj for original, obj in zip(observations, objects)}
            self.assertEqual(by_x[10]["range_source"], "camera")
            self.assertEqual(by_x[10.4]["range_source"], "camera+lidar")

    def test_unrelated_lidar_is_not_fused(self):
        obj = Pipeline().process(0, [det(10)], EgoState(0, 0, 0, 0, 0), [[20, 5]], 0)["objects"][0]
        self.assertEqual(obj["range_source"], "camera")
        self.assertEqual(obj["x"], 10)

    def test_warning_threshold_edges(self):
        cfg = Config()
        cases = [(None, "clear"), (0, "critical"), (1.5, "critical"), (1.50001, "warning"),
                 (3, "warning"), (3.00001, "caution"), (5, "caution"), (5.00001, "clear")]
        for ttc, expected in cases:
            with self.subTest(ttc=ttc):
                self.assertEqual(severity(ttc, "vehicle", cfg), expected)


class MetricIntegrityTests(unittest.TestCase):
    def test_invalid_predictions_are_rejected_before_any_counter_changes(self):
        bad = [item(ttc=float("nan")), item(ttc=float("inf")), item(ttc=-1), item(label="unknown"),
               item(bbox=(0, 0, 0, 1)), item(bbox=(0, 0, float("nan"), 1))]
        for prediction in bad:
            with self.subTest(prediction=prediction):
                metrics = Metrics()
                before = metrics.report()
                with self.assertRaises(ValueError):
                    metrics.add({"status": "ok", "objects": [prediction]}, [])
                self.assertEqual(metrics.report(), before)

    def test_report_is_a_snapshot(self):
        metrics = Metrics()
        metrics.add({"status": "ok", "objects": [item()]}, [item()])
        first = metrics.report()
        metrics.add({"status": "ok", "objects": []}, [item()])
        self.assertEqual(first["per_class_counts"]["pedestrian"]["fn"], 0)
        first["per_class_counts"]["pedestrian"]["tp"] = 9000
        self.assertEqual(metrics.report()["true_positives"], 1)

    def test_rmse_and_mae_have_independent_known_answers(self):
        metrics = Metrics()
        for predicted in (1.1, 1.3):
            metrics.add({"status": "ok", "objects": [item(ttc=predicted)]}, [item(ttc=1)])
        self.assertAlmostEqual(metrics.report()["ttc_mae_ms"], 200)
        self.assertAlmostEqual(metrics.report()["ttc_rmse_ms"], math.sqrt(0.05)*1000)

    def test_iou_symmetry_disjoint_touching_and_translation(self):
        self.assertEqual(iou([0, 0, 2, 2], [2, 0, 4, 2]), 0)
        self.assertAlmostEqual(iou([0, 0, 2, 2], [1, 0, 3, 2]), 1/3)
        self.assertAlmostEqual(iou([1, 0, 3, 2], [0, 0, 2, 2]), 1/3)
        self.assertAlmostEqual(iou([10, 20, 12, 22], [11, 20, 13, 22]), 1/3)

    def test_iou_threshold_is_inclusive(self):
        metrics = Metrics(iou_threshold=0.5)
        metrics.add({"status": "ok", "objects": [item(bbox=(0, 0, 10, 40))]}, [item()])
        self.assertEqual(metrics.report()["true_positives"], 1)

    def test_multiple_ground_truth_objects_cannot_share_prediction(self):
        metrics = Metrics()
        metrics.add({"status": "ok", "objects": [item()]}, [item(), item()])
        self.assertEqual(metrics.report()["true_positives"], 1)
        self.assertEqual(metrics.report()["false_negatives"], 1)
        self.assertEqual(metrics.report()["ttc_coverage"], 0.5)

    def test_empty_metrics_have_no_invented_accuracy(self):
        result = Metrics().report()
        for name in ("precision", "recall", "f1", "ttc_coverage", "ttc_mae_ms"):
            self.assertIsNone(result[name])


class ReplayIsolationTests(unittest.TestCase):
    def test_nonselected_splits_are_not_opened(self):
        ids = [f"isolation-{i}" for i in range(100)]
        chosen = next(sid for sid in ids if split_for(sid) == "test")
        excluded = next(sid for sid in ids if split_for(sid) == "train")
        def forbidden():
            raise AssertionError("Training data must not be opened in this test evaluation")
        result = evaluate_scenarios([(excluded, forbidden), (chosen, lambda: frames_for(chosen))])
        self.assertEqual(result["scenarios_evaluated"], 1)

    def test_metrics_invariant_to_scenario_order(self):
        ids = [f"order-{i}" for i in range(20)]
        def run(order):
            return evaluate_scenarios(((sid, lambda sid=sid: frames_for(sid)) for sid in order), selected_split="all")["metrics"]
        first, second = run(ids), run(reversed(ids))
        for key in first:
            if isinstance(first[key], float):
                self.assertAlmostEqual(first[key], second[key], places=8)
            else:
                self.assertEqual(first[key], second[key])
