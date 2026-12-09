# Validation evidence and supported project claims

The project now includes independent collision-reference comparisons, tracking and warning regressions, metric-integrity tests, replay-isolation checks, and Waymo Parquet/JPEG fixture tests. A machine-readable validation report records exact test outcomes, skipped-test reasons, environment versions, source hashes, and optional synthetic replay results.

## Reproduce the evidence

Core tests use Python's standard library. The Waymo fixture tests additionally need the packages in `requirements-test.txt`; they do not require a detector checkpoint or a Waymo download.

```bash
python3 -m pip install -r requirements-test.txt
python3 -m blindspot.validate --require-all --stress --output reports/validation.json
```

For a quick check without the 100,000-scenario stress run:

```bash
python3 -m blindspot.validate --output reports/validation-quick.json
```

`--require-all` returns a failing exit code when any test is skipped. Without it, missing optional dependencies can produce a successful core run with explicit skips. The report distinguishes skipped tests from passes. An ordinary unittest command remains available: `python3 -m unittest discover -s tests -v`.

The saved [validation report](../reports/example-validation.json) records the exact named-test pass, skip, and failure counts, followed by the synthetic stress and test-subset replays. Compare its `source_fingerprint.files` hashes against the source when assessing whether it still describes the current code. The fingerprint detects source differences; it is not a signed or independently attested result. Code coverage has not been measured, and test counts must not be described as coverage percentages.

## What is tested

| Area | Evidence | Scope |
|---|---|---|
| Collision geometry | 10,000 seeded random comparisons against a separate boundary-event implementation | Planar, constant-velocity, expanded-rectangle model |
| Geometric invariance | 1,000 left/right reflection and unit-scaling inputs | Mathematical consistency; not independent recordings |
| Ego-motion compensation | 1,000 globally rotated and translated scenarios | Same local physical scenario must yield the same relative velocity and TTC |
| Tracking and warnings | Forward/reverse motion, lateral crossings, receding objects, detection gaps, occupancy, expiry, confidence and threshold edges | Controlled observations and analytical expected outcomes |
| Optional LiDAR fusion | Time/spatial gates, one-to-one association, detector-order independence, invalid-input state preservation | Preprocessed, time-registered centres; no raw point-cloud validation |
| Evaluation | Known MAE/RMSE answers, one-to-one matching, IoU edges, missing estimates, nonfinite input rejection, immutable report snapshots | Protects score denominators and reporting integrity |
| Replay | Scenario resets, deterministic generation, scenario-order invariance, nonselected splits never opened | Sequence isolation does not itself establish an untouched real-world test set |
| ROS bag adapter | Header-time synchronization, causal odometry, missing/duplicate annotation failures | Fake ROS transport fixtures; native ROS/DDS is not exercised |
| Waymo reader | Real Parquet serialization and JPEG decoding of artificial fixtures, schema/key/enum checks, empty images, camera filters and frame caps | No real Waymo images or detector inference |
| Validation reporting | Failed subtests counted by parent case, skips recorded accurately, source changes alter hashes | Reproducible evidence of the executed software checks |

Generated comparisons run inside named unittest methods. They must not be added to the named-test count or represented as separate real camera scenarios.

## Defects found and corrected

The added regressions first failed on the previous implementation. Corrections include rejecting malformed predicted boxes/TTC before modifying metric counters; making saved per-class counts independent snapshots; retaining tracking state when a frame is rejected for invalid LiDAR input; matching LiDAR centres by global nearest pair; retaining small nonzero velocities in collision calculations; and validating Waymo enums, excluded-label references, and empty image buffers.

The synthetic stress and test-split replays in the validation report run after these fixes. The stress pool contains 100,000 generated scenarios with 12 frames each. The test split is a subset of that same pool, not another independent dataset. Replaying the subset after the full pool is acceptable for deterministic software regression checks; it does not turn the subset into a newly blinded empirical study.

## What you can legitimately describe

These are supported descriptions of the implemented project and its current verification:

- Implemented a camera-primary blind-spot TTC prototype with ego-motion compensation, object tracking, footprint-based collision prediction, configurable warning severity, and optional LiDAR-centre fusion.
- Verified collision geometry against 10,000 randomized reference cases and tested ego-motion invariance across 1,000 coordinate transforms.
- Built and exercised a synthetic replay evaluation harness on 100,000 generated scenarios, reporting detection matching metrics, TTC error, and missing-estimate coverage.
- Added ROS 2 camera/rosbag adapters and a Waymo Perception input reader with automated contract tests.

The camera detector is an adapter for pretrained/local YOLO weights. Severity uses explicit rules; this project has not trained a separate severity classifier. Core tests inject observations, and detector-adapter tests use fake outputs. Neither establishes learned detection accuracy.

Do not replace the synthetic metric names with “real detection accuracy,” call generated scenarios “pre-recorded scenarios,” or describe mocked ROS tests as completed native ROS validation.

| Proposed claim | Still needed |
|---|---|
| 89% detection accuracy | Run actual image inference on a frozen, independently labeled sequence split; specify precision, recall, F1 or mAP instead of ambiguous accuracy |
| 150 ms TTC error | Independent time-aligned reference TTC, measured MAE, coverage, missed collisions, and false collision estimates on real data |
| Full ROS 2 pipeline validated | Execute camera-to-warning transport and rosbag playback in a ROS installation, including timing and dropped-message checks |
| 100,000 pre-recorded scenarios | An auditable dataset containing that many independent recordings; images, camera views, crops and repeated replays do not each count as scenarios |
| Suitable for Indian commercial vehicles | Recordings with the intended vehicle geometry, camera placement, traffic conditions, and a measured hardware/compute budget |

Until those measurements exist, omit the proposed 89% and 150 ms figures. The saved report records the measurements actually performed and lists real-data evaluation and native ROS execution as not evaluated.
