"""Validate algorithm selection using analytical motion and shared replay inputs."""

import unittest

from blindspot.algorithms import ALGORITHMS, get_algorithm, radial_time_to_collision
from blindspot.config import Config
from blindspot.dashboard import SCENARIOS, reference_ttc, scenario_replay
from blindspot.geometry import time_to_collision
from blindspot.pipeline import Pipeline
from blindspot.replay import evaluate_scenarios
from blindspot.synthetic import frames_for
from blindspot.types import Detection, EgoState


def observation(x, y=0):
    return Detection("pedestrian", 0.9, (0, 0, 20, 40), x, y)


class AlgorithmTests(unittest.TestCase):
    def test_radial_matches_analytical_head_on_clearance_time(self):
        self.assertAlmostEqual(radial_time_to_collision(10, 0, -5, 0, 8, 2.5, 0.35), 1.93)

    def test_radial_baseline_can_warn_on_a_geometric_near_miss(self):
        args = (10, 3.2, -5, 0, 8, 2.5, 0.35)
        self.assertIsNone(time_to_collision(*args))
        self.assertGreater(radial_time_to_collision(*args), 0)

    def test_radial_stationary_and_receding_objects_have_no_closure(self):
        self.assertIsNone(radial_time_to_collision(10, 0, 0, 0, 8, 2.5, 0.35))
        self.assertIsNone(radial_time_to_collision(10, 0, 2, 0, 8, 2.5, 0.35))

    def test_immediate_occupancy_is_zero_for_every_algorithm(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm.id):
                pipeline = Pipeline(algorithm=algorithm.id)
                for t, x in ((0, -4), (0.1, -4.1)):
                    obj = pipeline.process(t, [observation(x)], EgoState(t, 0, 0, 0, 0))["objects"][0]
                    self.assertEqual(obj["ttc_s"], 0)
                    self.assertEqual(obj["severity"], "critical")
        self.assertEqual(radial_time_to_collision(0, 0, 0, 0, 8, 2.5, 0.35), 0)

    def test_radial_horizon_is_enforced(self):
        self.assertAlmostEqual(radial_time_to_collision(40.35, 0, -5, 0, 8, 2.5, 0.35), 8)
        self.assertIsNone(radial_time_to_collision(41, 0, -5, 0, 8, 2.5, 0.35))

    def test_radial_rejects_invalid_inputs(self):
        for value in (float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                radial_time_to_collision(value, 0, -5, 0, 8, 2.5, 0.35)
        with self.assertRaises(ValueError):
            radial_time_to_collision(10, 0, -5, 0, 8, -2.5, 0.35)

    def test_invalid_algorithm_cannot_silently_fall_back(self):
        for identifier in ("unknown", "", None):
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                Pipeline(algorithm=identifier)
        self.assertEqual(get_algorithm("footprint").id, "footprint")

    def test_raw_and_smoothed_velocity_produce_known_different_decisions(self):
        outputs = {}
        for identifier in ("footprint", "raw_footprint"):
            pipeline = Pipeline(algorithm=identifier)
            for t, x in ((0, 10), (0.1, 9.5), (0.2, 9.3)):
                result = pipeline.process(t, [observation(x)], EgoState(t, 0, 0, 0, 0))
            self.assertEqual(result["algorithm"], identifier)
            outputs[identifier] = result["objects"][0]
        self.assertAlmostEqual(outputs["footprint"]["relative_vx"], -3.2)
        self.assertAlmostEqual(outputs["raw_footprint"]["relative_vx"], -2)
        self.assertAlmostEqual(outputs["footprint"]["ttc_s"], (9.3-0.35)/3.2)
        self.assertAlmostEqual(outputs["raw_footprint"]["ttc_s"], (9.3-0.35)/2)
        self.assertEqual(outputs["footprint"]["severity"], "warning")
        self.assertEqual(outputs["raw_footprint"]["severity"], "caution")

    def test_all_algorithms_require_motion_observations_and_fresh_ego(self):
        for algorithm in ALGORITHMS:
            with self.subTest(algorithm=algorithm.id):
                pipeline = Pipeline(algorithm=algorithm.id)
                result = pipeline.process(0, [observation(10)], EgoState(0, 0, 0, 0, 0))
                self.assertIsNone(result["objects"][0]["ttc_s"])
                stale = pipeline.process(1, [observation(9)], EgoState(0, 0, 0, 0, 0))
                self.assertEqual(stale["status"], "stale_ego")
                self.assertEqual(stale["algorithm"], algorithm.id)

    def test_dashboard_contains_actual_algorithm_outputs_with_shared_inputs(self):
        scenario = scenario_replay(SCENARIOS[0])
        for frame in scenario["frames"]:
            self.assertEqual(set(frame["estimates"]), {a.id for a in ALGORITHMS})
            self.assertEqual(frame["camera"], frame["estimates"]["footprint"]["camera"])
            reference = reference_ttc(-3.5, 4.2-0.7*frame["timestamp"], 0, -0.7, 0.35, Config())
            self.assertEqual(frame["truth"][0]["ttc_s"], reference)
            for identifier, modes in frame["estimates"].items():
                for mode, result in modes.items():
                    self.assertEqual(result["algorithm"], identifier)
                    self.assertEqual(result["timestamp"], frame["timestamp"])
                    if mode == "camera":
                        self.assertEqual(result["objects"][0]["bbox"], frame["camera"]["objects"][0]["bbox"])
                        self.assertEqual(result["objects"][0]["x"], frame["camera"]["objects"][0]["x"])
        raw = scenario["frames"][12]["estimates"]["raw_footprint"]["camera"]["objects"][0]["ttc_s"]
        smooth = scenario["frames"][12]["estimates"]["footprint"]["camera"]["objects"][0]["ttc_s"]
        self.assertNotEqual(raw, smooth)

    def test_fusion_and_algorithm_selection_are_independent(self):
        scenario = scenario_replay(SCENARIOS[1])
        for identifier, modes in scenario["frames"][12]["estimates"].items():
            self.assertEqual(modes["camera"]["objects"][0]["range_source"], "camera")
            self.assertEqual(modes["fusion"]["objects"][0]["range_source"], "camera+lidar")
            self.assertEqual(modes["fusion"]["algorithm"], identifier)

    def test_offline_replay_records_the_selected_algorithm(self):
        for algorithm in ALGORITHMS:
            result = evaluate_scenarios([("example", lambda: frames_for("example"))],
                                        selected_split="all", algorithm=algorithm.id)
            self.assertEqual(result["algorithm"], algorithm.id)
            self.assertEqual(result["algorithm_description"], algorithm.description)
            self.assertEqual(result["metrics"]["frames"], 12)
