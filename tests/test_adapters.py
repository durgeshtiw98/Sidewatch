import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

from blindspot.calibrate import fit
from blindspot.camera import CameraDetector, object_type
from blindspot.geometry import Calibration
from blindspot.ros_common import ego_from_odometry, stamp_ns


class CalibrationTests(unittest.TestCase):
    def test_fit_measured_correspondences(self):
        points = json.loads(Path("examples/calibration-points.json").read_text())
        result = fit(points["points"], 1280, 720)
        self.assertLess(result["fit_rmse_m"], 1e-7)
        calibration = Calibration(tuple(result["homography"]), 1280, 720)
        x, y = calibration.project(600, 450)
        self.assertAlmostEqual(x, 9)
        self.assertAlmostEqual(y, 0)

    def test_degenerate_calibration_rejected(self):
        points = [{"pixel": [20+i, 20+i], "ground_m": [i, i]} for i in range(4)]
        with self.assertRaises(ValueError):
            fit(points, 1280, 720)


class CameraTests(unittest.TestCase):
    def test_classifier_mapping(self):
        self.assertEqual(object_type("person"), "pedestrian")
        self.assertEqual(object_type("bus"), "vehicle")
        self.assertEqual(object_type("dog"), "other")

    def test_missing_weights_fail_before_optional_import(self):
        with self.assertRaisesRegex(ValueError, "existing local"):
            CameraDetector("/nonexistent/weights.pt", None)

    def test_detector_adapter_projection_and_truncation(self):
        class Tensor:
            def __init__(self, data):
                self.data = data
            def cpu(self):
                return self
            def tolist(self):
                return self.data
        result = NS(boxes=NS(xyxy=Tensor([[10, 10, 30, 100], [10, 10, 30, 720]]),
                             conf=Tensor([0.9, 0.9]), cls=Tensor([0, 0])), names={0: "person"})
        detector = CameraDetector.__new__(CameraDetector)
        detector.model = NS(predict=lambda **kwargs: [result])
        detector.calibration = Calibration((0.01, 0, 0, 0, 0.01, 0, 0, 0, 1), 1280, 720)
        detector.confidence, detector.device = 0.35, "cpu"
        detections = detector.detect(NS(shape=(720, 1280, 3)))
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].label, "pedestrian")
        self.assertAlmostEqual(detections[0].x, 0.2)
        self.assertAlmostEqual(detections[0].y, 1)
        with self.assertRaisesRegex(ValueError, "resolution"):
            detector.detect(NS(shape=(480, 640, 3)))


class OdometryTests(unittest.TestCase):
    def message(self):
        return NS(header=NS(stamp=NS(sec=1, nanosec=100_000_000), frame_id="odom"), child_frame_id="base_link",
                  pose=NS(pose=NS(position=NS(x=2, y=3), orientation=NS(x=0, y=0, z=math.sin(0.5), w=math.cos(0.5)))),
                  twist=NS(twist=NS(linear=NS(x=-2))))

    def test_timestamp_heading_and_reverse_speed(self):
        ego = ego_from_odometry(self.message())
        self.assertAlmostEqual(ego.timestamp, 1.1)
        self.assertAlmostEqual(ego.yaw, 1.0)
        self.assertEqual(ego.speed, -2)

    def test_bad_frames_quaternion_and_timestamp(self):
        msg = self.message()
        msg.child_frame_id = "rear_axle"
        with self.assertRaises(ValueError):
            ego_from_odometry(msg)
        msg = self.message()
        msg.pose.pose.orientation.w = 0
        with self.assertRaises(ValueError):
            ego_from_odometry(msg)
        with self.assertRaises(ValueError):
            stamp_ns(NS(sec=1, nanosec=1_000_000_000))
