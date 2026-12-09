"""C++/Python result parity, ownership, and execution-path regression tests."""

from dataclasses import replace
import math
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from blindspot.algorithms import ALGORITHMS
from blindspot.backends import make_pipeline, pipeline_context
from blindspot.config import Config
from blindspot.dashboard import SCENARIOS, scenario_replay
from blindspot.native import NativePipeline, library_path
from blindspot.pipeline import Pipeline
from blindspot.replay import run_manifest
from blindspot.synthetic import frames_for
from blindspot.types import Detection, EgoState, detection_from_dict


class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            library_path()
        except FileNotFoundError as exc:
            raise unittest.SkipTest(str(exc))

    def equivalent(self, actual, expected, path="result"):
        if isinstance(expected, dict):
            self.assertEqual(set(actual), set(expected), path)
            for key in expected:
                self.equivalent(actual[key], expected[key], path+"."+key)
        elif isinstance(expected, (list, tuple)):
            self.assertEqual(len(actual), len(expected), path)
            for index, (a, b) in enumerate(zip(actual, expected)):
                self.equivalent(a, b, path+f"[{index}]")
        elif isinstance(expected, float):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-9), f"{path}: {actual} != {expected}")
        else:
            self.assertEqual(actual, expected, path)

    def test_all_algorithms_match_python_on_seeded_synthetic_scenarios(self):
        for algorithm in ALGORITHMS:
            for sequence in range(60):
                with self.subTest(algorithm=algorithm.id, sequence=sequence), NativePipeline(algorithm=algorithm.id) as native:
                    reference = Pipeline(algorithm=algorithm.id)
                    for frame in frames_for(f"native-parity-{sequence}"):
                        detections = [detection_from_dict(d) for d in frame["detections"]]
                        ego = EgoState(**frame["ego"])
                        self.equivalent(native.process(frame["timestamp"], detections, ego),
                                        reference.process(frame["timestamp"], detections, ego))

    def test_turning_heading_signed_speed_and_lidar_match_python(self):
        rng = random.Random(9872)
        for algorithm in ALGORITHMS:
            config = replace(Config(), velocity_alpha=0.35, lidar_weight=0.4)
            reference = Pipeline(config, algorithm.id)
            with NativePipeline(config, algorithm.id) as native:
                for i in range(300):
                    t = i*.05
                    ego = EgoState(t, t, math.sin(t)*.4, math.sin(t*.2)*.8, math.cos(t)*3)
                    detections, lidar = [], []
                    for index, label in enumerate(("pedestrian", "vehicle", "other")):
                        x, y = 8+index*4+math.sin(t+index), (index-1)*2.7
                        lidar.append([x+.02, y-.02])
                        if not 90 <= i <= 96:
                            detections.append(Detection(label, .9, (20, 20, 50, 80), x+rng.gauss(0,.02), y+rng.gauss(0,.01)))
                    lidar_time = t if i%5 else t-.1
                    self.equivalent(native.process(t, detections, ego, lidar, lidar_time),
                                    reference.process(t, detections, ego, lidar, lidar_time))

    def test_stale_ego_and_rejected_lidar_preserve_state(self):
        det = Detection("pedestrian", .9, (0,0,20,40), 10, 0)
        with NativePipeline() as native:
            native.process(0, [det], EgoState(0,0,0,0,5))
            stale = native.process(1, [det], EgoState(0,0,0,0,5), [[float("nan"),0]], 1)
            self.assertEqual(stale["status"], "stale_ego")
            with self.assertRaises(ValueError):
                native.process(.1, [det], EgoState(.1,.5,0,0,5), [[float("nan"),0]], .1)
            valid = native.process(.1, [replace(det,x=9.5)], EgoState(.1,.5,0,0,5))
            self.assertAlmostEqual(valid["objects"][0]["ttc_s"], 1.83)
            with self.assertRaises(ValueError):
                native.process(.1, [], EgoState(.1,.5,0,0,5))

    def test_confidence_roi_and_expiry_match_reference(self):
        config = replace(Config(), min_confidence=.8, roi_x_min=-2)
        reference = Pipeline(config)
        with NativePipeline(config) as native:
            for t in (0, .1, 1, 1.1):
                detections = [Detection("vehicle", score, (0,0,20,40), x, 0) for score,x in ((.7,10),(.9,-4),(.8,12))]
                ego = EgoState(t,0,0,0,0)
                self.equivalent(native.process(t,detections,ego),reference.process(t,detections,ego))

    def test_dashboard_replays_use_cpp_and_preserve_default_results(self):
        for scenario in SCENARIOS:
            python = scenario_replay(scenario)
            native = scenario_replay(scenario, backend="cpp")
            self.assertEqual(native["backend"], "cpp")
            for a,b in zip(native["frames"],python["frames"]):
                self.equivalent(a,b)

    def test_replay_metrics_match_for_every_algorithm(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm.id):
                python = run_manifest("examples/synthetic.json", Config(), "test", algorithm.id)
                native = run_manifest("examples/synthetic.json", Config(), "test", algorithm.id, "cpp")
                self.assertEqual(native["backend"], "cpp")
                self.equivalent(native["metrics"], python["metrics"])

    def test_handles_close_idempotently_and_cannot_be_reused(self):
        native = NativePipeline()
        native.close()
        native.close()
        with self.assertRaises(RuntimeError):
            native.process(0, [], EgoState(0,0,0,0,0))
        with pipeline_context(backend="cpp") as scoped:
            self.assertEqual(scoped.process(0,[],EgoState(0,0,0,0,0))["status"], "ok")
        with self.assertRaises(RuntimeError):
            scoped.process(1,[],EgoState(1,0,0,0,0))

    def test_missing_library_and_unknown_backend_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", {"BLINDSPOT_CPP_LIBRARY": str(Path(directory)/"missing")}):
            with self.assertRaises(FileNotFoundError):
                make_pipeline(backend="cpp")
        with self.assertRaises(ValueError):
            make_pipeline(backend="unknown")
        with self.assertRaises(ValueError):
            NativePipeline(algorithm="unknown")
