"""Compare Python and C++ process() latency on identical prepared observations.

Includes ctypes conversion and result-dictionary construction. Excludes camera
inference, ROS transport, scenario generation, and dashboard rendering.
"""

import argparse
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import time

from .backends import pipeline_context
from .native import NativePipeline
from .types import Detection, EgoState
from .validate import source_fingerprint


def workload(frame_count, object_count):
    rows = []
    for i in range(frame_count):
        t = i*.05
        ego = EgoState(t, 4*t, 0, math.sin(t*.01)*.1, 4)
        detections = [Detection(("pedestrian","vehicle","other")[j%3], .9, (0,0,20,40),
                      4+(j//5)*3.2+math.sin(t*.2+j)*.1, (j%5-2)*2+math.cos(t*.15+j)*.05)
                      for j in range(object_count)]
        points = [[d.x+.01,d.y-.01] for d in detections]
        rows.append((t,detections,ego,points,t))
    return rows


def percentile(values, quantile):
    ordered = sorted(values)
    index = (len(ordered)-1)*quantile
    lower = math.floor(index)
    return ordered[lower]+(ordered[math.ceil(index)]-ordered[lower])*(index-lower)


def measure(rows, backend):
    samples, checksum = [], 0.0
    with pipeline_context(backend=backend) as pipeline:
        for args in rows:
            started = time.perf_counter_ns()
            result = pipeline.process(*args)
            samples.append(time.perf_counter_ns()-started)
            checksum += sum(obj["track_id"]+(obj["ttc_s"] or 0) for obj in result["objects"])
    return samples, checksum


def benchmark(frame_count=2000, object_count=24, repeats=5):
    if any(isinstance(v,bool) or not isinstance(v,int) or v <= 0 for v in (frame_count,object_count,repeats)):
        raise ValueError("Frames, objects and repeats must be positive integers")
    rows = workload(frame_count,object_count)
    with NativePipeline() as native:
        build = native.build_info()
    if build["build_type"] != "Release":
        raise ValueError("Build the C++ backend in Release mode before measuring performance")
    samples = {backend: [] for backend in ("python","cpp")}
    totals = {backend: [] for backend in samples}
    checksums = {backend: [] for backend in samples}
    gc_enabled = gc.isenabled()
    try:
        gc.disable()
        for backend in samples:
            measure(rows[:min(200,frame_count)],backend)
        for repeat in range(repeats):
            # Alternate order to reduce simple warm-cache / run-order bias.
            for backend in (("python","cpp") if repeat%2 == 0 else ("cpp","python")):
                latency, checksum = measure(rows,backend)
                samples[backend].extend(latency)
                totals[backend].append(sum(latency))
                checksums[backend].append(checksum)
    finally:
        if gc_enabled:
            gc.enable()
    if not all(math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-7) for a,b in zip(checksums["python"],checksums["cpp"])):
        raise RuntimeError("Backend workload checksums differ; investigate parity before reporting speedup")
    metrics = {backend: {"median_frame_us": statistics.median(latency)/1000,
                         "p95_frame_us": percentile(latency,.95)/1000,
                         "median_run_ms": statistics.median(totals[backend])/1e6,
                         "frames_per_second": frame_count/(statistics.median(totals[backend])/1e9),
                         "timed_frames": len(latency)} for backend,latency in samples.items()}
    root = Path(__file__).resolve().parents[1]
    public_build = {**build,"library":Path(build["library"]).name}
    return {"schema_version":1,"scope":"Tracking, ego compensation, LiDAR-centre fusion, TTC and Python result marshaling",
            "simulation_only":True,"frames_per_repeat":frame_count,"objects_per_frame":object_count,"repeats":repeats,
            "algorithm":"footprint","warmup_frames":min(200,frame_count),"garbage_collection_during_timing":"disabled for both",
            "python_version":platform.python_version(),"platform":platform.platform(),"native_build":public_build,
            "native_library_sha256":hashlib.sha256(Path(build["library"]).read_bytes()).hexdigest(),
            "source_fingerprint":source_fingerprint(root),"metrics":metrics,
            "speedup":statistics.median(totals["python"])/statistics.median(totals["cpp"]),
            "workload_checksums_match":True,
            "limitations":["One synthetic multi-object workload on this host; no guarantee for other hardware or workloads.",
                           "Includes Python-to-C++ conversion overhead; does not measure a pure native ROS node.",
                           "Excludes object detection, camera processing, ROS/DDS, disk I/O and dashboard rendering."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames",type=int,default=2000)
    parser.add_argument("--objects",type=int,default=24)
    parser.add_argument("--repeats",type=int,default=5)
    parser.add_argument("--output",default="reports/cpp-benchmark.json")
    args = parser.parse_args(argv)
    try:
        report = benchmark(args.frames,args.objects,args.repeats)
        target = Path(args.output)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    except (OSError,ValueError,RuntimeError) as exc:
        parser.exit(2,f"Benchmark failed: {exc}\n")
    print(json.dumps({"speedup":report["speedup"],"metrics":report["metrics"]},indent=2))


if __name__ == "__main__":
    main()
