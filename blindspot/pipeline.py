"""Tracking, ego motion compensation, optional LiDAR association, graded warnings."""

from dataclasses import dataclass
import math

from .config import Config
from .algorithms import estimate_ttc, get_algorithm
from .geometry import RADII
from .types import Detection, EgoState, body_to_world, finite, world_vector_to_body


@dataclass
class Track:
    id: int
    label: str
    x: float
    y: float
    timestamp: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1


def severity(ttc, label, config):
    if ttc is None:
        return "clear"
    margin = config.pedestrian_margin_s if label == "pedestrian" else 0.0
    for level, threshold in (("critical", config.critical_s), ("warning", config.warning_s), ("caution", config.caution_s)):
        if ttc <= threshold + margin:
            return level
    return "clear"


class Pipeline:
    def __init__(self, config=None, algorithm="footprint"):
        self.config = config or Config()
        self.algorithm = get_algorithm(algorithm)
        self.tracks = {}
        self.next_id = 1
        self.last_timestamp = None

    def process(self, timestamp: float, detections: list[Detection], ego: EgoState,
                lidar_points=None, lidar_timestamp=None):
        finite(timestamp)
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError("Frame timestamps must strictly increase; reset pipeline for each replay")
        cfg = self.config
        age = timestamp - ego.timestamp
        if age < -1e-6 or age > cfg.max_ego_age_s:
            # Do not advance tracking with missing/future/stale ego data.
            return {"timestamp": timestamp, "algorithm": self.algorithm.id, "status": "stale_ego", "objects": []}
        # Bring the most recent causal odometry sample to image time.
        pose = EgoState(timestamp, ego.x + ego.speed * math.cos(ego.yaw) * age,
                        ego.y + ego.speed * math.sin(ego.yaw) * age, ego.yaw, ego.speed)
        points = []
        if lidar_points is not None and lidar_timestamp is not None:
            finite(lidar_timestamp)
            for point in lidar_points:
                if len(point) != 2:
                    raise ValueError("LiDAR points must be [x, y] in base_link")
                finite(*point)
                # Centres must be registered to the camera frame's source time.
                # Never fuse historical base_link points without a motion transform.
                if abs(timestamp - lidar_timestamp) <= 1e-6:
                    points.append(tuple(point))
        observations = []
        accepted = [det for det in detections if det.confidence >= cfg.min_confidence]
        # Match globally by nearest pair so detection order cannot make a more
        # distant camera object consume the only centre close to another object.
        lidar_candidates = sorted((math.hypot(point[0]-det.x, point[1]-det.y), di, pi)
                                  for di, det in enumerate(accepted) for pi, point in enumerate(points))
        lidar_matches, used_points = {}, set()
        for distance, di, pi in lidar_candidates:
            if distance <= cfg.lidar_gate_m and di not in lidar_matches and pi not in used_points:
                lidar_matches[di] = pi
                used_points.add(pi)
        for di, det in enumerate(accepted):
            x, y, source = det.x, det.y, "camera"
            if di in lidar_matches:
                idx, w = lidar_matches[di], cfg.lidar_weight
                x, y = (1-w)*x+w*points[idx][0], (1-w)*y+w*points[idx][1]
                source = "camera+lidar"
            wx, wy = body_to_world(x, y, pose)
            observations.append((det, x, y, wx, wy, source))
        # Input rejection above must leave the previous frame's state intact.
        self.last_timestamp = timestamp
        self.tracks = {k: v for k, v in self.tracks.items() if timestamp - v.timestamp <= cfg.track_timeout_s}
        # Greedy one-to-one matching by distance to predicted world position.
        candidates = []
        for i, (det, _, _, wx, wy, _) in enumerate(observations):
            for track in self.tracks.values():
                dt = timestamp - track.timestamp
                distance = math.hypot(wx - track.x - track.vx*dt, wy - track.y - track.vy*dt)
                if det.label == track.label and distance <= cfg.association_gate_m:
                    candidates.append((distance, i, track.id))
        matches, used = {}, set()
        for _, i, tid in sorted(candidates):
            if i not in matches and tid not in used:
                matches[i] = tid
                used.add(tid)
        objects = []
        for i, (det, x, y, wx, wy, source) in enumerate(observations):
            if i in matches:
                track = self.tracks[matches[i]]
                dt = timestamp - track.timestamp
                vx, vy = (wx-track.x)/dt, (wy-track.y)/dt
                alpha = cfg.velocity_alpha if track.hits > 1 and not self.algorithm.raw_velocity else 1.0
                track.vx, track.vy = alpha*vx+(1-alpha)*track.vx, alpha*vy+(1-alpha)*track.vy
                track.x, track.y, track.timestamp = wx, wy, timestamp
                track.hits += 1
            else:
                track = Track(self.next_id, det.label, wx, wy, timestamp)
                self.tracks[track.id] = track
                self.next_id += 1
            rvx, rvy = world_vector_to_body(track.vx - pose.speed*math.cos(pose.yaw),
                                             track.vy - pose.speed*math.sin(pose.yaw), pose.yaw)
            # Occupancy is immediately known even while velocity warms up.
            occupied = -cfg.vehicle_length_m-RADII[det.label] <= x <= RADII[det.label] and abs(y) <= cfg.vehicle_width_m/2+RADII[det.label]
            ttc = 0.0 if occupied else None
            if track.hits >= 2:
                ttc = estimate_ttc(self.algorithm, x, y, rvx, rvy, cfg.vehicle_length_m, cfg.vehicle_width_m, RADII[det.label], cfg.horizon_s)
            in_region = cfg.roi_x_min <= x <= cfg.roi_x_max and cfg.roi_y_min <= y <= cfg.roi_y_max
            objects.append({"track_id": track.id, "label": det.label, "confidence": det.confidence,
                            "bbox": list(det.bbox), "x": x, "y": y, "relative_vx": rvx if track.hits >= 2 else None,
                            "relative_vy": rvy if track.hits >= 2 else None, "ttc_s": ttc,
                            "severity": severity(ttc, det.label, cfg) if in_region else "clear",
                            "in_region": in_region, "track_status": "tracked" if track.hits >= 2 else "warming_up",
                            "range_source": source})
        return {"timestamp": timestamp, "algorithm": self.algorithm.id, "status": "ok", "objects": objects}
