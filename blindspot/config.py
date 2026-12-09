"""Configuration is shared by live nodes, offline replays, and tests."""

from dataclasses import asdict, dataclass, fields
import json
from pathlib import Path

from .types import finite


@dataclass(frozen=True)
class Config:
    # base_link is the front bumper centre: x forward, y left.
    vehicle_length_m: float = 8.0
    vehicle_width_m: float = 2.5
    max_ego_age_s: float = 0.2
    track_timeout_s: float = 0.7
    association_gate_m: float = 2.5
    velocity_alpha: float = 0.6
    min_confidence: float = 0.35
    horizon_s: float = 8.0
    critical_s: float = 1.5
    warning_s: float = 3.0
    caution_s: float = 5.0
    pedestrian_margin_s: float = 0.5
    lidar_gate_m: float = 1.5
    lidar_weight: float = 0.7
    # Rectangular monitoring region around the truck.
    roi_x_min: float = -10.0
    roi_x_max: float = 25.0
    roi_y_min: float = -6.0
    roi_y_max: float = 6.0

    def __post_init__(self):
        finite(*asdict(self).values())
        for name in ("vehicle_length_m", "vehicle_width_m", "max_ego_age_s", "track_timeout_s",
                     "association_gate_m", "horizon_s", "lidar_gate_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 0 < self.velocity_alpha <= 1 or not 0 <= self.lidar_weight <= 1:
            raise ValueError("Invalid fusion or smoothing weight")
        if not 0 <= self.min_confidence <= 1:
            raise ValueError("Invalid confidence threshold")
        if not 0 < self.critical_s <= self.warning_s <= self.caution_s <= self.horizon_s:
            raise ValueError("Warning thresholds must be ordered within the TTC horizon")
        if self.pedestrian_margin_s < 0 or self.roi_x_min >= self.roi_x_max or self.roi_y_min >= self.roi_y_max:
            raise ValueError("Invalid pedestrian margin or monitoring region")

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text())
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        return cls(**data)
