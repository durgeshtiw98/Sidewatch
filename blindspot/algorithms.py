"""Selectable TTC estimators with explicit assumptions; none is a trained model."""

from dataclasses import dataclass
import math

from .geometry import time_to_collision
from .types import finite


@dataclass(frozen=True)
class Algorithm:
    id: str
    name: str
    description: str
    raw_velocity: bool = False
    radial: bool = False


ALGORITHMS = (
    Algorithm("footprint", "Smoothed footprint TTC",
              "Uses smoothed relative motion to predict entry into the expanded truck footprint. Default estimator."),
    Algorithm("raw_footprint", "Raw-velocity footprint TTC",
              "Uses velocity from the latest two observations with the same footprint geometry. More sensitive to observation noise.",
              raw_velocity=True),
    Algorithm("radial", "Radial TTC (baseline)",
              "Divides radial clearance from the front-bumper origin by current radial closing speed. Ignores lateral clearance and truck length, so it can warn on near misses.",
              radial=True),
)


def get_algorithm(identifier):
    for algorithm in ALGORITHMS:
        if algorithm.id == identifier:
            return algorithm
    raise ValueError(f"Unknown TTC algorithm: {identifier!r}")


def radial_time_to_collision(x, y, vx, vy, length, width, radius, horizon=8.0):
    """Educational baseline, not a geometric collision test.

    Radial closing speed = -dot(position, relative_velocity) / distance. This
    extrapolates the current radial closing rate even when the path misses ego.
    Immediate footprint occupancy is handled consistently with other estimators.
    """
    finite(x, y, vx, vy, length, width, radius, horizon)
    if length <= 0 or width <= 0 or radius < 0 or horizon <= 0:
        raise ValueError("Invalid collision geometry")
    if -length-radius <= x <= radius and abs(y) <= width/2+radius:
        return 0.0
    distance = math.hypot(x, y)
    closing_speed = -(x*vx+y*vy)/distance
    if closing_speed <= 0:
        return None
    ttc = (distance-radius)/closing_speed
    return ttc if 0 <= ttc <= horizon else None


def estimate_ttc(algorithm, x, y, vx, vy, length, width, radius, horizon):
    estimator = radial_time_to_collision if algorithm.radial else time_to_collision
    return estimator(x, y, vx, vy, length, width, radius, horizon)
