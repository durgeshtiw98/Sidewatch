import math
import unittest

from blindspot.config import Config
from blindspot.geometry import Calibration, time_to_collision
from blindspot.pipeline import Pipeline, severity
from blindspot.types import Detection, EgoState


def detection(x, y=0, label="pedestrian", confidence=0.9):
    return Detection(label, confidence, (10, 10, 30, 80), x, y)


def ego(t, speed=5.0, yaw=0.0, x=None, y=0.0):
    return EgoState(t, speed*t if x is None else x, y, yaw, speed)


class GeometryTests(unittest.TestCase):
    def test_collision_cases(self):
        cases = [
            ((10, 0, -5, 0), 1.93),
            ((10, 0, 5, 0), None),
            ((10, 4, -5, 0), None),
            ((-4, 5, 0, -1), 3.4),
            ((-12, 0, 2, 0), 1.825),
            ((-4, 0, 0, 0), 0.0),
            ((10, 0, 0, 0), None),
            ((50, 0, -1, 0), None),
        ]
        for args, expected in cases:
            with self.subTest(args=args):
                result = time_to_collision(*args, 8, 2.5, 0.35)
                if expected is None:
                    self.assertIsNone(result)
                else:
                    self.assertAlmostEqual(result, expected)

    def test_crossing_must_overlap_in_time_on_both_axes(self):
        self.assertIsNone(time_to_collision(10, 5, -5, -0.2, 8, 2.5, 0.35))

    def test_bad_geometry_rejected(self):
        for x in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                time_to_collision(x, 0, -1, 0, 8, 2.5, 0.35)
        with self.assertRaises(ValueError):
            time_to_collision(1, 0, -1, 0, -8, 2.5, 0.35)

    def test_projection_rejects_outside_horizon_and_singular(self):
        c = Calibration((1, 0, 0, 0, 1, 0, 0, 1, -1), 1280, 720)
        with self.assertRaises(ValueError):
            c.project(0.2, 1)
        with self.assertRaises(ValueError):
            c.project(-1, 4)
        with self.assertRaises(ValueError):
            Calibration((0,)*9, 1280, 720)


class PipelineTests(unittest.TestCase):
    def test_stationary_object_and_ego_compensation(self):
        pipeline = Pipeline()
        first = pipeline.process(0, [detection(10)], ego(0))["objects"][0]
        self.assertEqual(first["track_status"], "warming_up")
        self.assertIsNone(first["ttc_s"])
        second = pipeline.process(0.1, [detection(9.5)], ego(0.1))["objects"][0]
        self.assertEqual(first["track_id"], second["track_id"])
        self.assertAlmostEqual(second["relative_vx"], -5.0)
        self.assertAlmostEqual(second["ttc_s"], 1.83)
        self.assertEqual(second["severity"], "critical")

    def test_heading_rotation(self):
        pipeline = Pipeline()
        pipeline.process(0, [detection(10)], EgoState(0, 0, 0, math.pi/2, 5))
        result = pipeline.process(0.1, [detection(9.5)], EgoState(0.1, 0, 0.5, math.pi/2, 5))["objects"][0]
        self.assertAlmostEqual(result["relative_vx"], -5)
        self.assertAlmostEqual(result["relative_vy"], 0)

    def test_heading_change_does_not_invent_object_motion(self):
        pipeline = Pipeline()
        first = pipeline.process(0, [detection(10)], ego(0, speed=0))["objects"][0]
        second = pipeline.process(0.1, [detection(0, -10)], ego(0.1, speed=0, yaw=math.pi/2))["objects"][0]
        self.assertEqual(first["track_id"], second["track_id"])
        self.assertAlmostEqual(second["relative_vx"], 0)
        self.assertAlmostEqual(second["relative_vy"], 0)
        self.assertIsNone(second["ttc_s"])

    def test_causal_ego_interpolation(self):
        pipeline = Pipeline()
        pipeline.process(0, [detection(10)], ego(0))
        result = pipeline.process(0.1, [detection(9.5)], ego(0))["objects"][0]
        self.assertAlmostEqual(result["ttc_s"], 1.83)

    def test_stale_and_future_ego(self):
        for state in (ego(0), ego(2)):
            pipeline = Pipeline()
            result = pipeline.process(1, [detection(4)], state)
            self.assertEqual(result["status"], "stale_ego")
            self.assertEqual(result["objects"], [])
            self.assertEqual(pipeline.tracks, {})

    def test_duplicate_or_backwards_frame_rejected(self):
        pipeline = Pipeline()
        pipeline.process(1, [], ego(1))
        for t in (1, 0.9):
            with self.assertRaises(ValueError):
                pipeline.process(t, [], ego(t))

    def test_occupancy_warns_during_warmup(self):
        obj = Pipeline().process(0, [detection(-4)], ego(0))["objects"][0]
        self.assertEqual(obj["ttc_s"], 0)
        self.assertEqual(obj["severity"], "critical")

    def test_tracks_expire(self):
        pipeline = Pipeline()
        first = pipeline.process(0, [detection(10)], ego(0))["objects"][0]
        later = pipeline.process(1, [detection(5)], ego(1))["objects"][0]
        self.assertNotEqual(first["track_id"], later["track_id"])
        self.assertEqual(later["track_status"], "warming_up")

    def test_association_is_one_to_one(self):
        pipeline = Pipeline()
        first = pipeline.process(0, [detection(10), detection(10, 3)], ego(0))["objects"]
        later = pipeline.process(0.1, [detection(9.5, 3), detection(9.5)], ego(0.1))["objects"]
        self.assertEqual([o["track_id"] for o in later], [first[1]["track_id"], first[0]["track_id"]])

    def test_lidar_is_optional_and_gated(self):
        pipeline = Pipeline()
        result = pipeline.process(0, [detection(10), detection(10.5)], ego(0), [[10.2, 0]], 0)["objects"]
        self.assertEqual([o["range_source"] for o in result], ["camera+lidar", "camera"])
        self.assertAlmostEqual(result[0]["x"], 10.14)
        for timestamp in (-1, 1, -0.01):
            result = Pipeline().process(0, [detection(10)], ego(0), [[10.2, 0]], timestamp)["objects"][0]
            self.assertEqual(result["range_source"], "camera")

    def test_lidar_nan_rejected(self):
        with self.assertRaises(ValueError):
            Pipeline().process(0, [detection(10)], ego(0), [[float("nan"), 0]], 0)

    def test_confidence_threshold_and_region(self):
        self.assertEqual(Pipeline().process(0, [detection(10, confidence=0.2)], ego(0))["objects"], [])
        config = Config(roi_x_min=-2)
        obj = Pipeline(config).process(0, [detection(-4)], ego(0))["objects"][0]
        self.assertEqual(obj["severity"], "clear")
        self.assertFalse(obj["in_region"])

    def test_pedestrian_warning_margin(self):
        self.assertEqual(severity(1.8, "pedestrian", Config()), "critical")
        self.assertEqual(severity(1.8, "vehicle", Config()), "warning")

    def test_input_and_config_validation(self):
        for kwargs in ({"velocity_alpha": 0}, {"warning_s": 0.5}, {"vehicle_width_m": -2}, {"horizon_s": float("nan")}):
            with self.assertRaises(ValueError):
                Config(**kwargs)
        with self.assertRaises(ValueError):
            detection(1, label="unknown")
        with self.assertRaises(ValueError):
            Detection("pedestrian", 0.9, (0, 0, 0, 3), 1, 1)
