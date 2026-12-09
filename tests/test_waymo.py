"""Artificial Parquet fixtures exercise the reader; no Waymo data is included."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

from blindspot.waymo import benchmark, decode_image, discover, main, read_segment

try:
    import cv2
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:
    OPTIONAL_AVAILABLE = False
else:
    OPTIONAL_AVAILABLE = True


@unittest.skipUnless(OPTIONAL_AVAILABLE, "Install PyArrow and OpenCV for optional Waymo contract tests")
class WaymoTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "camera_image").mkdir()
        (self.root / "camera_box").mkdir()
        self.segment = "artificial-segment"
        encoded_ok, encoded = cv2.imencode(".jpg", np.zeros((60, 80, 3), dtype=np.uint8))
        self.assertTrue(encoded_ok)
        self.image_bytes = encoded.tobytes()
        self.images = [self.image(100, 1), self.image(100, 4), self.image(200, 1)]
        self.boxes = [self.box(100, 1), self.box(100, 4, object_id="two")]
        self.write()

    def key(self, t, camera):
        return {"key.segment_context_name": self.segment, "key.frame_timestamp_micros": t,
                "key.camera_name": camera}

    def image(self, t, camera):
        return {**self.key(t, camera), "[CameraImageComponent].image": self.image_bytes}

    def box(self, t, camera, object_id="one", type_id=2):
        return {**self.key(t, camera), "key.camera_object_id": object_id, "[CameraBoxComponent].type": type_id,
                "[CameraBoxComponent].box.center.x": 20.0, "[CameraBoxComponent].box.center.y": 30.0,
                "[CameraBoxComponent].box.size.x": 20.0, "[CameraBoxComponent].box.size.y": 40.0}

    def write(self):
        pq.write_table(pa.Table.from_pylist(self.images), self.root / "camera_image" / f"{self.segment}.parquet")
        pq.write_table(pa.Table.from_pylist(self.boxes), self.root / "camera_box" / f"{self.segment}.parquet")

    def frames(self, cameras=None):
        return list(read_segment(*discover(self.root)[0], cameras or {1, 4}))

    def test_parquet_join_and_empty_image_are_retained(self):
        frames = self.frames()
        self.assertEqual(len(frames), 3)
        self.assertEqual(frames[0]["ground_truth"][0]["bbox"], [10, 10, 30, 50])
        self.assertEqual(frames[1]["camera_id"], 4)
        self.assertEqual(frames[2]["ground_truth"], [])
        self.assertEqual(decode_image(frames[0]["image_bytes"]).shape, (60, 80, 3))

    def test_camera_filter(self):
        frames = self.frames({1})
        self.assertEqual(len(frames), 2)
        self.assertTrue(all(f["camera_id"] == 1 for f in frames))

    def test_real_decoder_benchmark_contract_without_model(self):
        def detector(image):
            self.assertEqual(image.shape, (60, 80, 3))
            return [{"label": "pedestrian", "bbox": [10, 10, 30, 50]}]
        result = benchmark(self.root, detector, cameras=["FRONT", "SIDE_LEFT"])
        self.assertEqual(result["segments_evaluated"], 1)
        self.assertEqual(result["metrics"]["frames"], 3)
        self.assertEqual(result["metrics"]["true_positives"], 2)
        self.assertEqual(result["metrics"]["false_positives"], 1)
        self.assertFalse(result["ttc_evaluated"])
        self.assertNotIn("ttc_mae_ms", result["metrics"])

    def test_frame_cap(self):
        result = benchmark(self.root, lambda image: [], cameras=["FRONT"], max_frames=1)
        self.assertEqual(result["metrics"]["frames"], 1)

    def test_inspect_cli(self):
        with redirect_stdout(StringIO()):
            main(["--data-root", str(self.root), "--inspect", "--output", str(self.root / "inspection.json")])
        result = json.loads((self.root / "inspection.json").read_text())
        self.assertFalse(result["inference_run"])
        self.assertEqual(result["segment_ids"], [self.segment])

    def test_invalid_or_missing_pairs_fail(self):
        with self.assertRaises(ValueError):
            discover(self.root, max_segments=0)
        with self.assertRaisesRegex(ValueError, "No camera_image"):
            discover(self.root / "absent")
        (self.root / "camera_box" / f"{self.segment}.parquet").rename(self.root / "moved.parquet")
        with self.assertRaisesRegex(ValueError, "Missing matching"):
            discover(self.root)

    def test_duplicate_image_and_box_ids_fail(self):
        self.images.append(self.images[0])
        self.write()
        with self.assertRaisesRegex(ValueError, "Duplicate camera frame"):
            self.frames()
        self.images.pop()
        self.boxes.append(self.boxes[0])
        self.write()
        with self.assertRaisesRegex(ValueError, "unique and nonempty"):
            self.frames()

    def test_dangling_labels_and_bad_context_fail(self):
        self.boxes.append(self.box(300, 1, object_id="dangling"))
        self.write()
        with self.assertRaisesRegex(ValueError, "frames missing"):
            self.frames()
        self.boxes.pop()
        self.images[0]["key.segment_context_name"] = "wrong"
        self.write()
        with self.assertRaisesRegex(ValueError, "context name"):
            self.frames()

    def test_invalid_image_bytes_fail(self):
        with self.assertRaisesRegex(ValueError, "decode"):
            decode_image(b"invalid JPEG")

    def test_vehicle_and_cyclist_mapping_and_sign_exclusion(self):
        self.boxes = [self.box(100, 1, "car", 1), self.box(100, 4, "cyclist", 4), self.box(200, 1, "sign", 3)]
        self.write()
        frames = self.frames()
        self.assertEqual(frames[0]["ground_truth"][0]["label"], "vehicle")
        self.assertEqual(frames[1]["ground_truth"][0]["label"], "vehicle")
        self.assertEqual(frames[2]["ground_truth"], [])

    def test_invalid_camera_enum_is_not_silently_coerced(self):
        self.images[0]["key.camera_name"] = 1.0
        self.write()
        with self.assertRaisesRegex(ValueError, "camera name"):
            self.frames()

    def test_unknown_box_enum_is_not_silently_excluded(self):
        self.boxes[0]["[CameraBoxComponent].type"] = 99
        self.write()
        with self.assertRaisesRegex(ValueError, "box type"):
            self.frames()

    def test_excluded_sign_label_still_requires_a_corresponding_image(self):
        self.boxes.append(self.box(300, 1, "sign", 3))
        self.write()
        with self.assertRaisesRegex(ValueError, "frames missing"):
            self.frames()

    def test_empty_image_buffer_has_a_consistent_validation_error(self):
        with self.assertRaises(ValueError):
            decode_image(b"")

    def test_missing_parquet_column_rejected(self):
        del self.boxes[0]["[CameraBoxComponent].box.size.x"]
        del self.boxes[1]["[CameraBoxComponent].box.size.x"]
        self.write()
        with self.assertRaisesRegex(ValueError, "Missing Waymo v2 columns"):
            self.frames()

    def test_frame_cap_across_segments_counts_segments_not_images(self):
        other = "second-artificial-segment"
        other_images = [{**row, "key.segment_context_name": other} for row in self.images]
        other_boxes = [{**row, "key.segment_context_name": other} for row in self.boxes]
        pq.write_table(pa.Table.from_pylist(other_images), self.root / "camera_image" / f"{other}.parquet")
        pq.write_table(pa.Table.from_pylist(other_boxes), self.root / "camera_box" / f"{other}.parquet")
        result = benchmark(self.root, lambda image: [], cameras=["FRONT", "SIDE_LEFT"], max_frames=4)
        self.assertEqual(result["segments_evaluated"], 2)
        self.assertEqual(result["metrics"]["frames"], 4)
        self.assertEqual(sum(result["frames_per_camera_id"].values()), 4)
