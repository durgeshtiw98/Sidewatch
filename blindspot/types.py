"""Validated, transport-independent data contracts. SI units throughout."""

from dataclasses import dataclass
import math


CLASSES = ("pedestrian", "vehicle", "other")


def finite(*values: float) -> None:
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
        raise ValueError("Expected finite numeric values")


@dataclass(frozen=True)
class EgoState:
    timestamp: float
    x: float
    y: float
    yaw: float
    speed: float

    def __post_init__(self):
        finite(self.timestamp, self.x, self.y, self.yaw, self.speed)


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]
    x: float
    y: float

    def __post_init__(self):
        if self.label not in CLASSES:
            raise ValueError(f"Unknown object type: {self.label}")
        finite(self.confidence, self.x, self.y, *self.bbox)
        if len(self.bbox) != 4 or not 0 <= self.confidence <= 1:
            raise ValueError("Invalid bounding box or confidence")
        x1, y1, x2, y2 = self.bbox
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Bounding box must have positive area")


def detection_from_dict(row: dict) -> Detection:
    return Detection(row["label"], row["confidence"], tuple(row["bbox"]), row["x"], row["y"])


def body_to_world(x: float, y: float, ego: EgoState) -> tuple[float, float]:
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    return ego.x + c * x - s * y, ego.y + s * x + c * y


def world_vector_to_body(x: float, y: float, yaw: float) -> tuple[float, float]:
    c, s = math.cos(yaw), math.sin(yaw)
    return c * x + s * y, -s * x + c * y
