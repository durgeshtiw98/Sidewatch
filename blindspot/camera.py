"""Optional ML adapter: local YOLO weights plus measured ground-plane calibration."""

from pathlib import Path

from .types import Detection


def object_type(name):
    if name in ("person", "pedestrian"):
        return "pedestrian"
    if name in ("car", "truck", "bus", "motorcycle", "bicycle", "vehicle"):
        return "vehicle"
    return "other"


class CameraDetector:
    def __init__(self, weights, calibration, confidence=0.35, device="cpu"):
        weights = Path(weights).resolve()
        if not weights.is_file() or weights.suffix != ".pt":
            raise ValueError("Provide an existing local .pt detector checkpoint")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        from ultralytics import YOLO
        self.model = YOLO(str(weights), task="detect")
        self.calibration = calibration
        self.confidence = confidence
        self.device = device

    def detect(self, bgr_image):
        calibration = self.calibration
        if bgr_image.shape[:2] != (calibration.image_height, calibration.image_width):
            raise ValueError("Camera resolution differs from calibration")
        results = self.model.predict(source=bgr_image, conf=self.confidence, device=self.device, verbose=False)
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for bbox, confidence, class_id in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()):
                x1, y1, x2, y2 = bbox
                # A bottom-truncated box has no visible ground contact point.
                if y2 >= calibration.image_height-1:
                    continue
                try:
                    x, y = calibration.project((x1+x2)/2, y2)
                except ValueError:
                    continue
                label = object_type(result.names[int(class_id)])
                detections.append(Detection(label, confidence, tuple(bbox), x, y))
        return detections
