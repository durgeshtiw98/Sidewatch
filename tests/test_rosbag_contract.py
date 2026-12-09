"""Test replay contracts with fake transport; this is not ROS runtime validation."""

from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

from blindspot.config import Config
from blindspot.rosbag import replay_frames
from blindspot.types import Detection


def header(nanosec):
    return NS(stamp=NS(sec=1, nanosec=nanosec), frame_id="odom")


def odometry(nanosec, x):
    return NS(header=header(nanosec), child_frame_id="base_link",
              pose=NS(pose=NS(position=NS(x=x, y=0), orientation=NS(x=0, y=0, z=0, w=1))),
              twist=NS(twist=NS(linear=NS(x=5))))


def module(name, **attrs):
    result = ModuleType(name)
    result.__dict__.update(attrs)
    return result


class RosbagContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.labels = [{"timestamp_ns": 1_100_000_000, "objects": []}]
        self.messages = [("/camera/image_raw", NS(header=header(100_000_000)), 0),
                         ("/vehicle/odometry", odometry(0, 0), 1),
                         ("/vehicle/odometry", odometry(200_000_000, 1), 2)]

    def run_replay(self):
        (self.root/"labels.jsonl").write_text("\n".join(json.dumps(row) for row in self.labels))
        messages = self.messages
        class Reader:
            def open(self, *args):
                self.position = 0
            def get_all_topics_and_types(self):
                return [NS(name="/camera/image_raw", type="sensor_msgs/msg/Image"),
                        NS(name="/vehicle/odometry", type="nav_msgs/msg/Odometry")]
            def has_next(self):
                return self.position < len(messages)
            def read_next(self):
                value = messages[self.position]
                self.position += 1
                return value
        modules = {
            "rosbag2_py": module("rosbag2_py", SequentialReader=Reader,
                                 StorageOptions=lambda **kwargs: kwargs, ConverterOptions=lambda *args: args),
            "rclpy": module("rclpy"),
            "rclpy.serialization": module("rclpy.serialization", deserialize_message=lambda value, kind: value),
            "rosidl_runtime_py": module("rosidl_runtime_py"),
            "rosidl_runtime_py.utilities": module("rosidl_runtime_py.utilities", get_message=lambda name: name),
            "cv_bridge": module("cv_bridge", CvBridge=lambda: NS(imgmsg_to_cv2=lambda *args, **kwargs: "pixels")),
        }
        entry = {"bag": "fake-bag", "annotations": "labels.jsonl", "weights": "fake.pt", "calibration": "fake.json"}
        detector = NS(detect=lambda image: [Detection("pedestrian", 0.9, (1, 1, 10, 20), 9.5, 0)])
        with ExitStack() as stack:
            stack.enter_context(patch.dict("sys.modules", modules))
            stack.enter_context(patch("blindspot.rosbag.CameraDetector", return_value=detector))
            stack.enter_context(patch("blindspot.rosbag.Calibration.load", return_value=object()))
            return list(replay_frames(entry, self.root, Config()))

    def test_uses_causal_header_time_not_record_order_or_future_ego(self):
        frames = self.run_replay()
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["timestamp"], 1.1)
        self.assertEqual(frames[0]["ego"]["timestamp"], 1.0)
        self.assertEqual(frames[0]["ego"]["x"], 0)
        self.assertEqual(frames[0]["detections"][0]["label"], "pedestrian")

    def test_missing_annotation_fails(self):
        self.labels = []
        with self.assertRaisesRegex(ValueError, "Missing camera annotation"):
            self.run_replay()

    def test_unmatched_annotation_fails(self):
        self.labels.append({"timestamp_ns": 1_200_000_000, "objects": []})
        with self.assertRaisesRegex(ValueError, "absent from the bag"):
            self.run_replay()

    def test_duplicate_annotation_fails(self):
        self.labels.append(self.labels[0])
        with self.assertRaisesRegex(ValueError, "unique integer"):
            self.run_replay()

    def test_missing_causal_odometry_fails(self):
        self.messages = self.messages[:1]+self.messages[2:]
        with self.assertRaisesRegex(ValueError, "precedes first odometry"):
            self.run_replay()

    def test_duplicate_image_header_time_fails(self):
        self.messages.append(self.messages[0])
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            self.run_replay()
