# Sidewatch C++ backend

Sidewatch has a C++17 implementation of tracking, ego-motion compensation, one-to-one LiDAR-centre association, the three TTC estimators, and warning severity. Python remains the reference implementation and supplies detection adapters, ROS transport, evaluation, and dashboard export. Both backends use the same frame/result contract.

The native library has no external C++ dependencies. Python calls it through a versioned C ABI using the standard-library `ctypes` module. The interface checks structure sizes and configuration field order, catches C++ exceptions, and reports errors as Python exceptions. Native failures never silently switch execution back to Python.

## Build and verify

Install a C++17 compiler and CMake 3.20 or newer, then run from the repository root:

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release --parallel
ctest --test-dir build/native -C Release --output-on-failure
python3 -m unittest discover -s tests -v
```

On macOS the library is `build/native/libblindspot_core.dylib`; on Linux it is `build/native/libblindspot_core.so`. To use an installed library or run the ROS package outside the source checkout, set `BLINDSPOT_CPP_LIBRARY` to its absolute path. Windows library lookup is included but has not been exercised here.

For additional native memory/undefined-behavior checks with Clang or GCC:

```bash
cmake -S native -B build/native-sanitized -DCMAKE_BUILD_TYPE=Debug -DBLINDSPOT_SANITIZERS=ON
cmake --build build/native-sanitized --parallel
ctest --test-dir build/native-sanitized --output-on-failure
```

Use the normal Release library with Python. The sanitized build is for the standalone C++ tests and is not the performance build.

## Use C++ in the project

```bash
python3 -m blindspot.replay --manifest examples/synthetic.json --split test --backend cpp --output reports/native-replay.json
python3 -m blindspot.dashboard --backend cpp --repository-url https://github.com/durgeshtiw98/Sidewatch
python3 -m http.server 8765 --bind 127.0.0.1 --directory dashboard/dist
```

Open `http://127.0.0.1:8765/`. The dashboard footer identifies the backend that produced the replay. The browser reads precomputed results; it does not load or execute native code.

Python callers can use:

```python
from blindspot.backends import pipeline_context
from blindspot.types import Detection, EgoState

with pipeline_context(backend="cpp", algorithm="footprint") as pipeline:
    first = pipeline.process(
        0.0,
        [Detection("pedestrian", 0.9, (0, 0, 20, 40), 10.0, 0.0)],
        EgoState(0.0, 0.0, 0.0, 0.0, 5.0),
    )
```

Each pipeline owns independent tracks. Close native instances or use the context manager. The Python wrapper serializes calls to one instance because `ctypes` releases the GIL while C++ runs. Direct C++ and C-ABI callers must provide their own synchronization and valid array buffers.

In a ROS 2 environment, select the native core with `backend:=cpp` and optionally `algorithm:=raw_footprint` on the existing launch command. The fusion node still uses `rclpy` and JSON topic transport. This does not create a native `rclcpp` transport node or accelerate YOLO inference. Native ROS runtime behavior remains untested in this workspace.

## Correctness and performance evidence

The standalone C++ test program compares 10,000 random geometry cases against a separate boundary-event reference and checks tracking, input rejection, LiDAR association, and the C ABI. Python parity tests compare thousands of frames across all algorithms, changing headings, forward/reverse speeds, intermittent observations, LiDAR modes, custom configuration, all six dashboard scenes, and replay metrics.

Measure the public Python API, including input marshaling and result-dictionary construction:

```bash
python3 -m blindspot.benchmark --frames 2000 --objects 24 --repeats 5 --output reports/cpp-benchmark.json
```

The benchmark prepares observations before timing, warms both backends, alternates execution order, disables garbage collection equally, checks result checksums, and reports median/p95 frame latency and observed speedup. The [saved benchmark](../reports/example-cpp-benchmark.json) records the actual host, compiler, Release-library hash, source hashes, and scope. It excludes detector inference, ROS/DDS, disk I/O and browser rendering. These measurements cannot establish a full vehicle-system latency improvement or performance on other hardware.

To regenerate complete software/synthetic evidence with native replay:

```bash
python3 -m blindspot.validate --backend cpp --require-all --stress --output reports/example-validation.json
```

Build the native library before using `--require-all`. Native parity tests explicitly skip when the library is absent, and strict validation rejects skipped tests.
