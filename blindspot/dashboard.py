"""Export measured validation summaries and illustrative simulation replays.

The dashboard is static. Every replay estimate is computed by the Python pipeline;
no browser-side approximation is substituted for the estimator under test.
"""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import json
from pathlib import Path
import random

from .config import Config
from .algorithms import ALGORITHMS
from .backends import pipeline_context
from .types import Detection, EgoState
from .geometry import RADII
from .validate import source_fingerprint


SCENARIOS = [
    {"id": "pedestrian-crossing", "name": "Pedestrian crossing", "description": "A pedestrian enters the left blind spot while the truck is stationary.",
     "speed": 0, "actors": [("pedestrian", -3.5, 4.2, 0, -0.7)]},
    {"id": "front-approach", "name": "Forward approach", "description": "The truck approaches a stationary vehicle ahead.",
     "speed": 4, "actors": [("vehicle", 22, 0, -4, 0)]},
    {"id": "near-miss", "name": "Parallel near miss", "description": "A nearby pedestrian stays outside the collision footprint.",
     "speed": 4, "actors": [("pedestrian", 18, 3.2, -4, 0)]},
    {"id": "receding-object", "name": "Receding vehicle", "description": "The vehicle ahead moves away faster than the truck.",
     "speed": 4, "actors": [("vehicle", 5, 0.4, 2, 0)]},
    {"id": "reverse-approach", "name": "Reverse approach", "description": "The truck reverses toward a pedestrian behind its rear bumper.",
     "speed": -2, "actors": [("pedestrian", -16, 0, 2, 0)]},
    {"id": "multiple-objects", "name": "Multiple objects", "description": "An approaching vehicle and a crossing object, with a brief simulated detection gap.",
     "speed": 3, "actors": [("vehicle", 20, 0.3, -3, 0), ("other", 12, -3, -3, 0.5)]},
]


def reference_ttc(x, y, vx, vy, radius, config):
    """Analytical fixture truth by boundary-event enumeration, not Pipeline TTC."""
    xmin, xmax = -config.vehicle_length_m-radius, radius
    ymin, ymax = -config.vehicle_width_m/2-radius, config.vehicle_width_m/2+radius
    def inside(t):
        return xmin-1e-9 <= x+vx*t <= xmax+1e-9 and ymin-1e-9 <= y+vy*t <= ymax+1e-9
    if inside(0):
        return 0.0
    events = []
    if vx:
        events += [(xmin-x)/vx, (xmax-x)/vx]
    if vy:
        events += [(ymin-y)/vy, (ymax-y)/vy]
    valid = [t for t in events if 0 <= t <= config.horizon_s and inside(t)]
    return min(valid) if valid else None


def scenario_replay(scenario, config=None, backend="python"):
    config = config or Config()
    with ExitStack() as lifetime:
        pipelines = {algorithm.id: {mode: lifetime.enter_context(pipeline_context(config, algorithm.id, backend))
                                   for mode in ("camera", "fusion")} for algorithm in ALGORITHMS}
        return _scenario_frames(scenario, config, pipelines, backend)


def _scenario_frames(scenario, config, pipelines, backend):
    rng = random.Random("dashboard:"+scenario["id"])
    frames = []
    for i in range(81):
        t = i/10
        ego = EgoState(t, scenario["speed"]*t, 0, 0, scenario["speed"])
        detections, truth, lidar = [], [], []
        for actor_index, (label, x0, y0, vx, vy) in enumerate(scenario["actors"]):
            x, y = x0+vx*t, y0+vy*t
            truth.append({"id": actor_index+1, "label": label, "x": x, "y": y,
                          "relative_vx": vx, "relative_vy": vy,
                          "ttc_s": reference_ttc(x, y, vx, vy, RADII[label], config)})
            lidar.append([x+rng.gauss(0, 0.01), y+rng.gauss(0, 0.01)])
            bbox = (400+x*2, 250+y*8, 445+x*2, 360+y*8)
            if not (scenario["id"] == "multiple-objects" and actor_index == 1 and 22 <= i <= 26):
                detections.append(Detection(label, rng.uniform(0.83, 0.97), bbox,
                                            x+rng.gauss(0, 0.035), y+rng.gauss(0, 0.025)))
        estimates = {identifier: {"camera": modes["camera"].process(t, detections, ego),
                                 "fusion": modes["fusion"].process(t, detections, ego, lidar, t)}
                     for identifier, modes in pipelines.items()}
        frames.append({"timestamp": t, "speed_kmh": scenario["speed"]*3.6,
                       "truth": truth, "lidar": lidar, "estimates": estimates,
                       # Retain default-estimator fields for existing replay consumers.
                       **estimates["footprint"]})
    return {"id": scenario["id"], "name": scenario["name"], "description": scenario["description"],
            "source": "illustrative_simulated_observations", "backend": backend, "frames": frames}


def build_bundle(report, root, repository_url=None, backend="python"):
    if not report.get("success"):
        raise ValueError("Dashboard requires a successful validation report")
    if repository_url is not None and not repository_url.startswith("https://github.com/"):
        raise ValueError("Repository URL must be a GitHub HTTPS URL")
    config = Config()
    summary = report["test_results"]
    replays = report.get("replays", {})
    return {"schema_version": 1, "simulation_only": True, "repository_url": repository_url, "backend": backend,
            "generated_at_utc": report["generated_at_utc"],
            "source_fingerprint": report["source_fingerprint"]["sha256"],
            "source_matches_report": report["source_fingerprint"] == source_fingerprint(root),
            "test_results": {k: v for k, v in summary.items() if k != "tests"},
            "tests": summary["tests"], "benchmarks": {k: v for k, v in replays.items()},
            "not_evaluated": report["not_evaluated"], "config": asdict(config),
            "algorithms": [asdict(algorithm) for algorithm in ALGORITHMS], "default_algorithm": "footprint",
            "scenarios": [scenario_replay(scenario, config, backend) for scenario in SCENARIOS]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", default="reports/example-validation.json")
    parser.add_argument("--output", default="dashboard/dist/data/simulation.json")
    parser.add_argument("--repository-url")
    parser.add_argument("--backend", choices=("python", "cpp"), default="python")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    try:
        report = json.loads(Path(args.report).read_text())
        bundle = build_bundle(report, root, args.repository_url, args.backend)
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(bundle, separators=(",", ":"), allow_nan=False)+"\n")
        # Keep an evidence download beside the static page, without absolute local
        # tracebacks or environment paths from the complete development report.
        evidence = {key: bundle[key] for key in ("schema_version", "simulation_only", "generated_at_utc",
                    "source_fingerprint", "source_matches_report", "test_results", "tests", "benchmarks", "not_evaluated")}
        (target.parent/"validation.json").write_text(json.dumps(evidence, indent=2, allow_nan=False)+"\n")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"Dashboard export failed: {exc}\n")
    print(f"Exported {len(bundle['scenarios'])} simulated replays to {target}")


if __name__ == "__main__":
    main()
