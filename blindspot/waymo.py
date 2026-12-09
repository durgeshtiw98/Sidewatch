"""Read local Waymo Perception v2 Parquet and benchmark camera detection.

This path scores native 2D labels. It intentionally does not invent TTC labels or
convert Waymo's sensor vehicle into a truck. Data access remains with the user.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

from . import __version__
from .camera import object_type
from .evaluation import Metrics, iou
from .types import finite


CAMERAS = {"FRONT": 1, "FRONT_LEFT": 2, "FRONT_RIGHT": 3, "SIDE_LEFT": 4, "SIDE_RIGHT": 5}
KEYS = ["key.segment_context_name", "key.frame_timestamp_micros", "key.camera_name"]
BOX_COLUMNS = KEYS + ["key.camera_object_id", "[CameraBoxComponent].type"] + [
    f"[CameraBoxComponent].box.{field}.{axis}" for field in ("center", "size") for axis in ("x", "y")]
IMAGE_COLUMNS = KEYS + ["[CameraImageComponent].image"]
# Match the detector's broad vehicle class, including bicycles/motorcycles.
LABELS = {1: "vehicle", 2: "pedestrian", 4: "vehicle"}


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _rows(path, columns):
    import pyarrow.parquet as pq
    with pq.ParquetFile(path) as parquet:
        missing = set(columns) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"Missing Waymo v2 columns in {path}: {sorted(missing)}")
        # Image batches stay small; one JPEG is decoded at a time.
        for batch in parquet.iter_batches(batch_size=16, columns=columns):
            yield from batch.to_pylist()


def discover(root, max_segments=3):
    root = Path(root).resolve()
    _positive_int(max_segments, "max_segments")
    images = sorted((root / "camera_image").glob("*.parquet"))[:max_segments]
    if not images:
        raise ValueError(f"No camera_image/*.parquet in {root}. Download Perception v2 components first.")
    pairs = []
    for image in images:
        boxes = root / "camera_box" / image.name
        if not boxes.is_file():
            raise ValueError(f"Missing matching camera_box file: {boxes}")
        pairs.append((image.stem, image, boxes))
    return pairs


def _key(row, segment):
    context, timestamp, camera = (row[name] for name in KEYS)
    if context != segment:
        raise ValueError("Parquet context name differs from segment filename")
    _positive_int(timestamp, "frame_timestamp_micros")
    if isinstance(camera, bool) or not isinstance(camera, int) or camera not in CAMERAS.values():
        raise ValueError("Invalid Waymo camera name")
    return timestamp, camera


def read_segment(segment, image_path, box_path, camera_ids):
    labels, label_ids, label_frames = defaultdict(list), set(), set()
    for row in _rows(box_path, BOX_COLUMNS):
        key = _key(row, segment)
        if key[1] not in camera_ids:
            continue
        label_id = (*key, row["key.camera_object_id"])
        if not isinstance(label_id[-1], str) or not label_id[-1] or label_id in label_ids:
            raise ValueError("Camera object IDs must be unique and nonempty within each frame")
        label_ids.add(label_id)
        label_frames.add(key)
        type_id = row["[CameraBoxComponent].type"]
        if isinstance(type_id, bool) or not isinstance(type_id, int) or type_id not in range(5):
            raise ValueError("Invalid Waymo box type")
        label = LABELS.get(type_id)
        if label is None:
            continue
        prefix = "[CameraBoxComponent].box."
        cx, cy, sx, sy = (row[prefix+name] for name in ("center.x", "center.y", "size.x", "size.y"))
        finite(cx, cy, sx, sy)
        bbox = [cx-sx/2, cy-sy/2, cx+sx/2, cy+sy/2]
        iou(bbox, bbox)  # Validate geometry before any scoring.
        labels[key].append({"id": label_id[-1], "label": label, "bbox": bbox})
    seen = set()
    for row in _rows(image_path, IMAGE_COLUMNS):
        key = _key(row, segment)
        if key[1] not in camera_ids:
            continue
        if key in seen:
            raise ValueError("Duplicate camera frame in Waymo input")
        seen.add(key)
        encoded = row["[CameraImageComponent].image"]
        if not isinstance(encoded, bytes) or not encoded:
            raise ValueError("Missing encoded camera image")
        yield {"segment": segment, "timestamp_micros": key[0], "camera_id": key[1],
               "image_bytes": encoded, "ground_truth": labels.pop(key, [])}
    if label_frames - seen:
        raise ValueError("Camera labels refer to frames missing from camera_image")


def decode_image(encoded):
    if not isinstance(encoded, bytes) or not encoded:
        raise ValueError("Expected nonempty encoded camera image bytes")
    import cv2
    import numpy as np
    try:
        image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as exc:
        raise ValueError("Could not decode Waymo camera image") from exc
    if image is None:
        raise ValueError("Could not decode Waymo camera image")
    return image


class YoloBoxes:
    def __init__(self, weights, confidence=0.35, device="cpu"):
        weights = Path(weights).resolve()
        if not weights.is_file() or weights.suffix != ".pt":
            raise ValueError("Provide an existing local .pt checkpoint")
        finite(confidence)
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        self.confidence, self.device = confidence, device

    def __call__(self, image):
        boxes = []
        for result in self.model.predict(source=image, conf=self.confidence, device=self.device, verbose=False):
            if result.boxes is None:
                continue
            for bbox, class_id in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.cls.cpu().tolist()):
                label = object_type(result.names[int(class_id)])
                if label in ("pedestrian", "vehicle"):
                    boxes.append({"label": label, "bbox": bbox})
        return boxes


def benchmark(root, detector, cameras=("FRONT", "SIDE_LEFT", "SIDE_RIGHT"), max_segments=3, max_frames=100):
    _positive_int(max_frames, "max_frames")
    if not cameras or any(name not in CAMERAS for name in cameras):
        raise ValueError("Select valid Waymo camera names")
    pairs = discover(root, max_segments)
    camera_ids = {CAMERAS[name] for name in cameras}
    metric, segments, per_camera = Metrics(), [], defaultdict(int)
    started = time.perf_counter()
    for segment, image, boxes in pairs:
        if metric.frames >= max_frames:
            break
        count_before = metric.frames
        for frame in read_segment(segment, image, boxes, camera_ids):
            # Null TTC is an internal adapter value only: no TTC metrics are returned.
            predictions = [{**p, "ttc_s": None} for p in detector(decode_image(frame["image_bytes"]))]
            truth = [{**g, "ttc_s": None} for g in frame["ground_truth"]]
            metric.add({"status": "ok", "objects": predictions}, truth)
            per_camera[str(frame["camera_id"])] += 1
            if metric.frames >= max_frames:
                break
        if metric.frames > count_before:
            segments.append(segment)
    if not metric.frames:
        raise ValueError("No frames for selected cameras")
    keep = ("frames", "iou_threshold", "true_positives", "false_positives", "false_negatives",
            "precision", "recall", "f1", "per_class_counts")
    full = metric.report()
    return {"schema_version": 1, "software_version": __version__, "source": "waymo_perception_v2_camera_detection",
            "synthetic": False, "segments_evaluated": len(segments), "segment_ids": segments,
            "cameras": list(cameras), "frames_per_camera_id": dict(per_camera), "frame_limit": max_frames,
            "elapsed_s": time.perf_counter()-started, "metrics": {k: full[k] for k in keep},
            "ttc_evaluated": False, "class_scope": ["pedestrian", "vehicle"],
            "limitations": ["Detection only: no tracking, ROS playback, ranging, or TTC validation.",
                            "Vehicle combines Waymo VEHICLE and CYCLIST; signs/unknown and detector other classes excluded.",
                            "IoU 0.5 precision/recall/F1 are custom metrics, not official Waymo AP/APH.",
                            "Segment and frame caps define a pilot subset; results do not represent the full dataset."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, help="Local partition folder containing camera_image/ and camera_box/")
    parser.add_argument("--inspect", action="store_true", help="Check file pairs and schemas without a detector")
    parser.add_argument("--weights")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cameras", nargs="+", choices=tuple(CAMERAS), default=["FRONT", "SIDE_LEFT", "SIDE_RIGHT"])
    parser.add_argument("--max-segments", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.inspect:
            pairs = discover(args.data_root, args.max_segments)
            # Reading the first batch verifies required columns in each component.
            for _, images, boxes in pairs:
                next(_rows(images, IMAGE_COLUMNS), None)
                next(_rows(boxes, BOX_COLUMNS), None)
            result = {"status": "schemas_checked", "segment_ids": [p[0] for p in pairs], "inference_run": False}
        else:
            if not args.weights or not args.output:
                raise ValueError("Benchmark requires --weights and --output; use --inspect for an input check")
            result = benchmark(args.data_root, YoloBoxes(args.weights, args.confidence, args.device),
                               args.cameras, args.max_segments, args.max_frames)
            digest = hashlib.sha256()
            with Path(args.weights).open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    digest.update(chunk)
            result.update(weights_sha256=digest.hexdigest(), confidence=args.confidence, device=args.device)
        if args.output:
            path = Path(args.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ImportError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Waymo input failed: {exc}\n")


if __name__ == "__main__":
    main()
