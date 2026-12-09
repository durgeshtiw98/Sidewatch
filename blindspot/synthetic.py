"""Procedural sensor-observation fixtures; these do NOT exercise an ML detector.

Each scenario has an independent RNG. Truth uses closed-form straight-line motion,
not the pipeline's collision or tracking implementation. Boxes are artificial.
"""

import hashlib
import math
import random

from .geometry import RADII


def split_for(scenario_id):
    bucket = int.from_bytes(hashlib.sha256(scenario_id.encode()).digest()[:4], "big") % 100
    return "train" if bucket < 70 else "validation" if bucket < 80 else "test"


def frames_for(scenario_id, seed=42, frame_count=12):
    rng = random.Random(f"{seed}:{scenario_id}")
    kind = rng.choice(("approach", "crossing", "near_miss", "receding"))
    label = rng.choice(("pedestrian", "vehicle", "other"))
    radius = RADII[label]
    yaw = rng.uniform(-math.pi, math.pi)
    speed = 0.0 if kind == "crossing" else rng.uniform(3, 10)
    start_x = rng.uniform(12, 22) if kind != "crossing" else -4.0
    start_y = rng.uniform(3.5, 5.5) if kind == "crossing" else (3.5 if kind == "near_miss" else 0.0)
    relative_vx = speed if kind == "receding" else -speed
    relative_vy = -rng.uniform(0.5, 1.2) if kind == "crossing" else 0.0
    for i in range(frame_count):
        t = i * 0.1
        x, y = start_x + relative_vx*t, start_y + relative_vy*t
        if kind == "approach":
            truth_ttc = max(0.0, (x-radius)/speed)
        elif kind == "crossing":
            truth_ttc = max(0.0, (y-1.25-radius)/(-relative_vy))
        else:
            truth_ttc = None
        if truth_ttc is not None and truth_ttc > 8.0:
            truth_ttc = None
        bbox = [400+x*2, 250+y*8, 445+x*2, 360+y*8]
        truth = [{"id": "object-1", "label": label, "bbox": bbox, "ttc_s": truth_ttc}]
        detections = []
        if rng.random() >= 0.08:
            dx, dy = rng.gauss(0, 2.0), rng.gauss(0, 2.0)
            noisy_bbox = [bbox[0]+dx, bbox[1]+dy, bbox[2]+dx, bbox[3]+dy]
            detections.append({"label": label, "confidence": rng.uniform(0.65, 0.98), "bbox": noisy_bbox,
                               "x": x+rng.gauss(0, 0.06), "y": y+rng.gauss(0, 0.04)})
        if rng.random() < 0.02:
            detections.append({"label": "other", "confidence": 0.6, "bbox": [50, 50, 80, 100], "x": 20.0, "y": 5.0})
        yield {"timestamp": t, "ego": {"timestamp": t, "x": speed*t*math.cos(yaw),
                    "y": speed*t*math.sin(yaw), "yaw": yaw, "speed": speed},
               "detections": detections, "ground_truth": truth}
