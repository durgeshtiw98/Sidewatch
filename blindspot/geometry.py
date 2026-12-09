"""Ground-plane camera ranging and constant-velocity footprint intersection."""

from dataclasses import dataclass
import math
import json
from pathlib import Path

from .types import finite


RADII = {"pedestrian": 0.35, "vehicle": 1.0, "other": 0.4}


def time_to_collision(x, y, vx, vy, length, width, radius, horizon=8.0):
    """First entry into truck rectangle expanded by object radius; None = no entry.

    Velocity is relative to ego, expressed in the current ego frame. The expanded
    rectangle is conservative at corners. Ego yaw rate/acceleration are not modeled.
    """
    finite(x, y, vx, vy, length, width, radius, horizon)
    if length <= 0 or width <= 0 or radius < 0 or horizon <= 0:
        raise ValueError("Invalid collision geometry")
    entry, leave = 0.0, horizon
    for pos, vel, low, high in (
        (x, vx, -length - radius, radius),
        (y, vy, -width / 2 - radius, width / 2 + radius),
    ):
        if vel == 0:
            if not low <= pos <= high:
                return None
            continue
        a, b = (low - pos) / vel, (high - pos) / vel
        entry, leave = max(entry, min(a, b)), min(leave, max(a, b))
        if entry > leave:
            return None
    return entry if leave >= 0 else None


@dataclass(frozen=True)
class Calibration:
    homography: tuple[float, ...]
    image_width: int
    image_height: int
    max_range_m: float = 50.0

    def __post_init__(self):
        finite(*self.homography, self.image_width, self.image_height, self.max_range_m)
        if len(self.homography) != 9 or self.image_width <= 0 or self.image_height <= 0 or self.max_range_m <= 0:
            raise ValueError("Invalid calibration dimensions")
        h = self.homography
        det = h[0] * (h[4]*h[8]-h[5]*h[7]) - h[1] * (h[3]*h[8]-h[5]*h[6]) + h[2] * (h[3]*h[7]-h[4]*h[6])
        if abs(det) < 1e-12:
            raise ValueError("Singular ground-plane homography")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls(tuple(data["homography"]), data["image_width"], data["image_height"], data.get("max_range_m", 50.0))

    def project(self, u, v):
        finite(u, v)
        if not 0 <= u < self.image_width or not 0 <= v < self.image_height:
            raise ValueError("Contact point outside calibrated image")
        h = self.homography
        w = h[6] * u + h[7] * v + h[8]
        if abs(w) < 1e-9:
            raise ValueError("Contact point at projective horizon")
        x, y = (h[0]*u+h[1]*v+h[2])/w, (h[3]*u+h[4]*v+h[5])/w
        if not math.isfinite(x) or not math.isfinite(y) or math.hypot(x, y) > self.max_range_m:
            raise ValueError("Projected object outside calibrated range")
        return x, y
