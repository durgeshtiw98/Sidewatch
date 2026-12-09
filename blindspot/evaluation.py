"""One-to-one IoU evaluation with explicit denominators and TTC coverage."""

from dataclasses import dataclass, field

from .types import CLASSES, finite


def iou(a, b):
    for box in (a, b):
        if len(box) != 4:
            raise ValueError("Expected xyxy box")
        finite(*box)
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("Expected positive box area")
    intersection = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    area_a, area_b = (a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])
    return intersection / (area_a + area_b - intersection)


@dataclass
class Metrics:
    iou_threshold: float = 0.5
    frames: int = 0
    stale_frames: int = 0
    counts: dict = field(default_factory=lambda: {label: {"tp": 0, "fp": 0, "fn": 0} for label in CLASSES})
    gt_collision_count: int = 0
    ttc_pairs: int = 0
    ttc_error_s: float = 0.0
    ttc_squared_error: float = 0.0
    missed_collision_count: int = 0
    false_collision_count: int = 0

    def add(self, prediction, truth):
        if not 0 < self.iou_threshold <= 1:
            raise ValueError("IoU threshold must be in (0, 1]")
        # Validate the entire batch before changing any counters, including frames
        # with no truth objects, which never enter the pairwise IoU loop below.
        preds = prediction["objects"]
        for group, description in ((truth, "ground-truth"), (preds, "prediction")):
            for item in group:
                if item["label"] not in CLASSES:
                    raise ValueError(f"Unknown {description} class")
                iou(item["bbox"], item["bbox"])
                if item["ttc_s"] is not None:
                    finite(item["ttc_s"])
                    if item["ttc_s"] < 0:
                        raise ValueError(f"Negative {description} TTC")
        self.frames += 1
        self.stale_frames += prediction["status"] != "ok"
        candidates = []
        for pi, pred in enumerate(preds):
            for gi, gt in enumerate(truth):
                overlap = iou(pred["bbox"], gt["bbox"])
                if pred["label"] == gt["label"] and overlap >= self.iou_threshold:
                    candidates.append((-overlap, pi, gi))
        used_p, used_g, matches = set(), set(), {}
        for _, pi, gi in sorted(candidates):
            if pi not in used_p and gi not in used_g:
                used_p.add(pi)
                used_g.add(gi)
                matches[gi] = pi
                self.counts[truth[gi]["label"]]["tp"] += 1
        for pi, pred in enumerate(preds):
            if pi not in used_p:
                self.counts[pred["label"]]["fp"] += 1
                self.false_collision_count += pred["ttc_s"] is not None
        for gi, gt in enumerate(truth):
            if gi not in used_g:
                self.counts[gt["label"]]["fn"] += 1
            pred = preds[matches[gi]] if gi in matches else None
            actual = gt["ttc_s"]
            estimate = pred["ttc_s"] if pred else None
            if actual is not None:
                self.gt_collision_count += 1
                if estimate is None:
                    self.missed_collision_count += 1
                else:
                    error = abs(estimate-actual)
                    self.ttc_pairs += 1
                    self.ttc_error_s += error
                    self.ttc_squared_error += error*error
            elif estimate is not None:
                self.false_collision_count += 1

    def report(self):
        tp = sum(c["tp"] for c in self.counts.values())
        fp = sum(c["fp"] for c in self.counts.values())
        fn = sum(c["fn"] for c in self.counts.values())
        def ratio(a, b):
            return a/b if b else None
        return {"frames": self.frames, "stale_ego_frames": self.stale_frames,
                "iou_threshold": self.iou_threshold, "true_positives": tp, "false_positives": fp,
                "false_negatives": fn, "precision": ratio(tp, tp+fp), "recall": ratio(tp, tp+fn),
                "f1": ratio(2*tp, 2*tp+fp+fn), "per_class_counts": {label: values.copy() for label, values in self.counts.items()},
                "ttc_mae_ms": self.ttc_error_s/self.ttc_pairs*1000 if self.ttc_pairs else None,
                "ttc_rmse_ms": (self.ttc_squared_error/self.ttc_pairs)**0.5*1000 if self.ttc_pairs else None,
                "ttc_evaluated_pairs": self.ttc_pairs, "ground_truth_collision_objects": self.gt_collision_count,
                "ttc_coverage": ratio(self.ttc_pairs, self.gt_collision_count),
                "missed_collision_objects": self.missed_collision_count,
                "false_collision_objects": self.false_collision_count}
