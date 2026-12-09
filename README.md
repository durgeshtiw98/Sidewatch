# Sidewatch

A simulated blind-spot collision-warning system for large vehicles, with a **C++17 tracking/TTC core**, a Python reference backend, ROS 2 adapters, and an interactive Chart.js dashboard.

Sidewatch combines object detections with vehicle position, signed speed and heading to estimate time to collision. It tracks pedestrians, vehicles and other objects, optionally fuses time-registered LiDAR cluster centres, and produces graded warnings.

**Scope:** a research prototype evaluated on synthetic observations and automated fixtures. No real-camera accuracy, native ROS runtime performance, Indian-road performance, or deployment suitability has been established. The project does not claim 89% detection accuracy or 150 ms TTC error.

## Dashboard screenshots

![Sidewatch dashboard showing a simulated pedestrian crossing and a collision warning](docs/screenshots/sidewatch-dashboard-overview.png)

Simulated pedestrian crossing with scenario controls, a top-down surround view and a time-to-collision warning.

![Sidewatch time-to-collision chart comparing the estimate with the simulated reference](docs/screenshots/sidewatch-ttc-analysis.png)

Estimated TTC compared with the simulated reference, alongside tracked-object details and the validation snapshot.

## Run the dashboard

Python 3.10+ is required. The default Python path needs no extra packages:

```bash
python3 -m blindspot.dashboard --repository-url https://github.com/durgeshtiw98/Sidewatch
python3 -m http.server 8765 --bind 127.0.0.1 --directory dashboard/dist
```

Open **http://127.0.0.1:8765/**. Select a scenario, a TTC algorithm and optional LiDAR fusion. Play/pause or scrub the replay to inspect the warning and the estimated/reference TTC plot.

The dashboard uses precomputed outputs from the actual pipeline. Its camera observations are simulated; it does not run live camera inference or ROS transport. Generated dashboard JSON, models and recordings are intentionally excluded from Git; regenerate the bundle after cloning.

## Build and use C++

Requires a C++17 compiler and CMake 3.20+:

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release --output-on-failure
python3 -m blindspot.dashboard --backend cpp --repository-url https://github.com/durgeshtiw98/Sidewatch
```

The C++ backend implements tracking, ego-motion compensation, LiDAR-centre association, TTC and warning severity. Python retains detection adapters, evaluation, dashboard export and ROS transport. The C ABI is accessed through Python's standard-library ctypes module.

The measured 24-object benchmark on the development Mac processed frames approximately **4.5× faster** through the C++ backend, including Python conversion and result construction. This is a synthetic tracking/TTC workload, not full camera-to-warning latency. See the [recorded benchmark](reports/example-cpp-benchmark.json) and [C++ build, parity and performance notes](docs/cpp.md).

## Test and evaluate

Install optional Waymo fixture dependencies to run every Python test, then build the native library as above:

```bash
python3 -m pip install -r requirements-test.txt
python3 -m unittest discover -s tests -v
python3 -m blindspot.validate --backend cpp --require-all --stress --output reports/validation.json
```

The saved [validation evidence](reports/example-validation.json) records exact test outcomes and source fingerprints. Tests include 10,000 independent geometry-reference comparisons, coordinate invariance, tracking/metric regressions, C++/Python parity, ROS transport fixtures, and real Parquet/JPEG serialization of artificial Waymo fixtures. Standalone native tests also run under AddressSanitizer and UndefinedBehaviorSanitizer.

The synthetic stress pool contains **100,000 generated scenarios / 1.2 million frames**. Its test subset contains **20,018 scenarios**. Frames and repeated replays are not additional independent scenarios.

## Replay a chosen backend and algorithm

```bash
python3 -m blindspot.replay --manifest examples/synthetic.json --backend cpp --algorithm footprint --split test --output reports/replay.json
python3 -m blindspot.benchmark --frames 2000 --objects 24 --repeats 5 --output reports/cpp-benchmark.json
```

| Estimator | Behavior |
|---|---|
| Smoothed footprint TTC | Smoothed relative velocity; entry into the expanded truck rectangle |
| Raw-velocity footprint TTC | Latest two observations; same collision geometry |
| Radial TTC baseline | Distance/closing-rate approximation; can warn on geometric near misses |

All estimators use the same severity thresholds and pedestrian margin. See [algorithm assumptions](docs/algorithms.md).

## ROS 2 and real data

Sidewatch exposes the existing Python module as `blindspot` and the ROS package as `blindspot_collision`. In a ROS environment, add `backend:=cpp` to the launch command to select the C++ core. ROS message transport remains Python; this is not a native rclcpp node.

- [ROS 2 setup and topics](docs/ros2.md)
- [Waymo Perception input and pilot detection evaluation](docs/waymo.md)
- [Validation scope and supported project claims](docs/validation.md)

Real-data evaluation requires local model weights, calibrated and synchronized recordings, independent object/TTC labels, and an untouched sequence split. The Waymo reader is implemented and fixture-tested; no actual Waymo detector benchmark has run here.

## Code map

| Location | Responsibility |
|---|---|
| native/ | Dependency-free C++17 library, C ABI and native tests |
| blindspot/ | Python reference, native binding, replay/evaluation and ROS adapters |
| dashboard/dist/ | Static dashboard and locally vendored Chart.js |
| tests/ | Software, adapter and cross-backend parity tests |
| reports/example-*.json | Recorded test, performance and audit evidence |
| docs/ | Setup instructions and measurement limits |

The dashboard's Chart.js dependency is included with its [MIT license](dashboard/dist/assets/vendor/Chart.js-LICENSE.md). Model weights and third-party datasets are not bundled.
