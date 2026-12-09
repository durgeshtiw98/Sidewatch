"""Fit a ground homography from >=4 measured pixel/ground correspondences."""

import argparse
import json
from pathlib import Path

from .geometry import Calibration
from .types import finite


def _solve(matrix, rhs):
    a = [list(row)+[value] for row, value in zip(matrix, rhs)]
    n = len(rhs)
    for i in range(n):
        pivot = max(range(i, n), key=lambda j: abs(a[j][i]))
        a[i], a[pivot] = a[pivot], a[i]
        if abs(a[i][i]) < 1e-12:
            raise ValueError("Calibration points are degenerate; spread measured points across the ground plane")
        scale = a[i][i]
        a[i] = [v/scale for v in a[i]]
        for j in range(n):
            if j != i:
                scale = a[j][i]
                a[j] = [v-scale*w for v, w in zip(a[j], a[i])]
    return [row[-1] for row in a]


def fit(points, width, height, max_range=50.0):
    finite(width, height, max_range)
    if width <= 0 or height <= 0 or max_range <= 0 or len(points) < 4:
        raise ValueError("Need positive image dimensions and at least four measured correspondences")
    rows, values = [], []
    for point in points:
        u, v = point["pixel"]
        x, y = point["ground_m"]
        finite(u, v, x, y)
        if not 0 <= u < width or not 0 <= v < height:
            raise ValueError("Calibration point outside image")
        u, v, x, y = u/width, v/height, x/max_range, y/max_range
        rows.extend(([u, v, 1, 0, 0, 0, -x*u, -x*v], [0, 0, 0, u, v, 1, -y*u, -y*v]))
        values.extend((x, y))
    normal = [[sum(row[i]*row[j] for row in rows) for j in range(8)] for i in range(8)]
    rhs = [sum(row[i]*value for row, value in zip(rows, values)) for i in range(8)]
    a, b, c, d, e, f, g, h = _solve(normal, rhs)
    homography = (a*max_range/width, b*max_range/height, c*max_range,
                  d*max_range/width, e*max_range/height, f*max_range, g/width, h/height, 1.0)
    calibration = Calibration(homography, width, height, max_range)
    errors = []
    for point in points:
        px, py = calibration.project(*point["pixel"])
        x, y = point["ground_m"]
        errors.append(((px-x)**2+(py-y)**2)**0.5)
    return {"homography": list(homography), "image_width": width, "image_height": height,
            "max_range_m": max_range, "fit_rmse_m": (sum(e*e for e in errors)/len(errors))**0.5,
            "fit_points": len(points), "note": "Fit residual is not independent range accuracy; validate on separate measured points."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        data = json.loads(Path(args.points).read_text())
        result = fit(data["points"], data["image_width"], data["image_height"], data.get("max_range_m", 50.0))
        Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Calibration failed: {exc}\n")
    print(f"Saved calibration; fit RMSE {result['fit_rmse_m']:.4f} m. Validate on independent ground points.")


if __name__ == "__main__":
    main()
