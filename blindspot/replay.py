"""Streaming scenario evaluation. Never carry tracks across scenario boundaries."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

from . import __version__
from .config import Config
from .algorithms import ALGORITHMS, get_algorithm
from .evaluation import Metrics
from .backends import pipeline_context
from .synthetic import frames_for, split_for
from .types import EgoState, detection_from_dict, finite


def read_jsonl(path):
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc


def evaluate_scenarios(scenarios, config=None, selected_split="test", source="recorded_observations", algorithm="footprint", backend="python"):
    if selected_split not in ("train", "validation", "test", "all"):
        raise ValueError("Invalid split")
    config = config or Config()
    algorithm_spec = get_algorithm(algorithm)
    if backend not in ("python", "cpp"):
        raise ValueError("Backend must be python or cpp")
    metric = Metrics()
    scenario_count, considered, ids, digest = 0, 0, set(), hashlib.sha256()
    started = time.perf_counter()
    for scenario_id, frame_factory in scenarios:
        if not isinstance(scenario_id, str) or not scenario_id or scenario_id in ids:
            raise ValueError("Scenario IDs must be unique, nonempty strings")
        ids.add(scenario_id)
        digest.update((scenario_id+"\n").encode())
        considered += 1
        if selected_split != "all" and split_for(scenario_id) != selected_split:
            continue
        frame_count = 0
        previous_timestamp = None
        with pipeline_context(config, algorithm, backend) as pipeline:
            for frame in frame_factory():
                timestamp = frame["timestamp"]
                finite(timestamp)
                if previous_timestamp is not None and timestamp <= previous_timestamp:
                    raise ValueError(f"Non-monotonic frame timestamps in scenario {scenario_id}")
                previous_timestamp = timestamp
                ego = EgoState(**frame["ego"])
                detections = [detection_from_dict(d) for d in frame["detections"]]
                result = pipeline.process(frame["timestamp"], detections, ego,
                                          frame.get("lidar_points"), frame.get("lidar_timestamp"))
                metric.add(result, frame["ground_truth"])
                frame_count += 1
        if frame_count == 0:
            raise ValueError(f"Empty scenario: {scenario_id}")
        scenario_count += 1
    if not scenario_count:
        raise ValueError("No scenarios in selected split")
    return {"schema_version": 1, "software_version": __version__, "source": source,
            "algorithm": algorithm, "algorithm_description": algorithm_spec.description,
            "backend": backend,
            "synthetic": source == "synthetic_observations", "split": selected_split,
            "split_policy": "sha256(scenario_id)[:4] % 100: train<70, validation<80, test>=80",
            "scenarios_in_pool": considered, "scenarios_evaluated": scenario_count,
            "pool_ids_sha256": digest.hexdigest(), "config": asdict(config),
            "elapsed_s": time.perf_counter()-started, "metrics": metric.report(),
            "limitations": ["Constant velocity and fixed instantaneous heading; no acceleration or turn prediction.",
                            "TTC MAE uses matched finite pairs; inspect coverage and missed collisions together."] +
                (["Artificial boxes and noisy ground-plane observations; no images, ML inference, or real rosbags."]
                 if source == "synthetic_observations" else [])}


def run_manifest(path, config, split, algorithm="footprint", backend="python"):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported manifest schema")
    if manifest.get("kind") == "synthetic":
        count = manifest["scenario_count"]
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            raise ValueError("scenario_count must be a positive integer")
        seed = manifest.get("seed", 42)
        scenarios = ((f"synthetic-{i:08d}", lambda sid=f"synthetic-{i:08d}": frames_for(sid, seed)) for i in range(count))
        source = "synthetic_observations"
    elif manifest.get("kind") in ("observations", "rosbag"):
        kind = manifest["kind"]
        entries = manifest["scenarios"]
        # One ID = one independently recorded sequence; group correlated clips together.
        def factory(entry):
            if kind == "observations":
                return lambda: read_jsonl(path.parent / entry["frames"])
            from .rosbag import replay_frames
            return lambda: replay_frames(entry, path.parent, config)
        scenarios = ((entry["id"], factory(entry)) for entry in entries)
        source = "rosbag_camera_inference" if kind == "rosbag" else "recorded_observations"
    else:
        raise ValueError("Manifest kind must be synthetic, observations, or rosbag")
    result = evaluate_scenarios(scenarios, config, split, source, algorithm, backend)
    result["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--config")
    parser.add_argument("--algorithm", choices=tuple(a.id for a in ALGORITHMS), default="footprint")
    parser.add_argument("--backend", choices=("python", "cpp"), default="python")
    parser.add_argument("--split", choices=("train", "validation", "test", "all"), default="test")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        result = run_manifest(args.manifest, Config.load(args.config) if args.config else Config(), args.split, args.algorithm, args.backend)
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    except (ValueError, KeyError, TypeError, OSError, ImportError) as exc:
        parser.exit(2, f"Replay failed: {exc}\n")
    print(json.dumps({"source": result["source"], "scenarios_evaluated": result["scenarios_evaluated"],
                      "metrics": result["metrics"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
