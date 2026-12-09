"""C++ pipeline through a checked C ABI; Python remains the reference backend."""

import ctypes as ct
from dataclasses import asdict, fields
from functools import lru_cache
import os
from pathlib import Path
import sys
from threading import RLock
import weakref

from .algorithms import get_algorithm
from .config import Config
from .types import CLASSES, finite


class _Config(ct.Structure):
    _fields_ = [(field.name, ct.c_double) for field in fields(Config)]


class _Ego(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("timestamp", "x", "y", "yaw", "speed")]


class _Point(ct.Structure):
    _fields_ = [("x", ct.c_double), ("y", ct.c_double)]


class _Detection(ct.Structure):
    _fields_ = [("label", ct.c_int32), ("confidence", ct.c_double), ("bbox", ct.c_double*4),
                ("x", ct.c_double), ("y", ct.c_double)]


class _Object(ct.Structure):
    _fields_ = [("track_id", ct.c_uint64), ("label", ct.c_int32), ("confidence", ct.c_double),
                ("bbox", ct.c_double*4)] + [(name, ct.c_double) for name in
                ("x", "y", "relative_vx", "relative_vy", "ttc_s")] + [(name, ct.c_int32) for name in
                ("velocity_valid", "ttc_valid", "severity", "in_region", "tracked", "fused")]


class _Result(ct.Structure):
    _fields_ = [("status", ct.c_int32), ("object_count", ct.c_size_t)]


def library_path():
    explicit = os.environ.get("BLINDSPOT_CPP_LIBRARY")
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"BLINDSPOT_CPP_LIBRARY does not exist: {path}")
        return path
    name = "blindspot_core.dll" if sys.platform == "win32" else (
        "libblindspot_core.dylib" if sys.platform == "darwin" else "libblindspot_core.so")
    root = Path(__file__).resolve().parents[1]/"build/native"
    for path in (root/name, root/"Release"/name):
        if path.is_file():
            return path
    raise FileNotFoundError("C++ backend is not built. Run cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release, "
                            "then cmake --build build/native --config Release. See docs/cpp.md.")


@lru_cache(maxsize=4)
def _load(path):
    lib = ct.CDLL(str(path))
    lib.bs_api_version.argtypes = []
    lib.bs_api_version.restype = ct.c_int32
    lib.bs_abi_size.argtypes = [ct.c_int32]
    lib.bs_abi_size.restype = ct.c_size_t
    if lib.bs_api_version() != 1:
        raise RuntimeError("Incompatible C++ backend ABI; rebuild the native library")
    for index, structure in enumerate((_Config, _Ego, _Point, _Detection, _Object, _Result)):
        if lib.bs_abi_size(index) != ct.sizeof(structure):
            raise RuntimeError(f"C++ ABI size mismatch for {structure.__name__}; rebuild the native library")
    for name in ("bs_build_type", "bs_compiler", "bs_config_layout"):
        getattr(lib, name).argtypes = []
        getattr(lib, name).restype = ct.c_char_p
    if lib.bs_config_layout().decode().split(",") != [field.name for field in fields(Config)]:
        raise RuntimeError("C++ configuration field order differs; rebuild/update the native interface")
    if CLASSES != ("pedestrian", "vehicle", "other"):
        raise RuntimeError("Python object classes differ from the native ABI")
    lib.bs_create.argtypes = [ct.POINTER(_Config), ct.c_int32, ct.POINTER(ct.c_char), ct.c_size_t]
    lib.bs_create.restype = ct.c_void_p
    lib.bs_destroy.argtypes = [ct.c_void_p]
    lib.bs_destroy.restype = None
    lib.bs_process.argtypes = [ct.c_void_p, ct.c_double, ct.POINTER(_Ego), ct.POINTER(_Detection), ct.c_size_t,
                              ct.POINTER(_Point), ct.c_size_t, ct.c_int32, ct.c_double, ct.POINTER(_Object),
                              ct.c_size_t, ct.POINTER(_Result), ct.POINTER(ct.c_char), ct.c_size_t]
    lib.bs_process.restype = ct.c_int32
    return lib


class NativePipeline:
    """Same frame/result contract as Pipeline; calls on one instance are serialized."""
    def __init__(self, config=None, algorithm="footprint"):
        self.config = config or Config()
        self.algorithm = get_algorithm(algorithm)
        self.library_path = library_path()
        self._lib = _load(self.library_path)
        self._lock = RLock()
        self._error = ct.create_string_buffer(1024)
        native_config = _Config(**asdict(self.config))
        identifier = {"footprint": 0, "raw_footprint": 1, "radial": 2}[algorithm]
        self._handle = self._lib.bs_create(ct.byref(native_config), identifier, self._error, len(self._error))
        if not self._handle:
            raise ValueError(self._error.value.decode("utf-8", errors="replace"))
        self._finalizer = weakref.finalize(self, self._lib.bs_destroy, self._handle)

    def close(self):
        with self._lock:
            self._finalizer()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def build_info(self):
        return {"library": str(self.library_path), "build_type": self._lib.bs_build_type().decode(),
                "compiler": self._lib.bs_compiler().decode(), "abi_version": self._lib.bs_api_version()}

    def process(self, timestamp, detections, ego, lidar_points=None, lidar_timestamp=None):
        finite(timestamp)
        # Input objects are the same validated Python data classes used by replay.
        native_ego = _Ego(ego.timestamp, ego.x, ego.y, ego.yaw, ego.speed)
        # Match the reference's early stale-ego return without touching unused
        # sensor inputs. Native code still checks frame ordering before that return.
        age = timestamp-ego.timestamp
        stale = age < -1e-6 or age > self.config.max_ego_age_s
        if stale:
            detections, lidar_points, lidar_timestamp = [], None, None
        native_detections = (_Detection*len(detections))()
        for i, detection in enumerate(detections):
            native_detections[i] = _Detection(CLASSES.index(detection.label), detection.confidence,
                                             (ct.c_double*4)(*detection.bbox), detection.x, detection.y)
        has_lidar = lidar_points is not None and lidar_timestamp is not None
        points = lidar_points if has_lidar else []
        if has_lidar:
            finite(lidar_timestamp)
        native_points = (_Point*len(points))()
        for i, point in enumerate(points):
            if len(point) != 2:
                raise ValueError("LiDAR points must be [x, y] in base_link")
            finite(*point)
            native_points[i] = _Point(*point)
        output = (_Object*len(detections))()
        result = _Result()
        with self._lock:
            if not self._finalizer.alive:
                raise RuntimeError("C++ pipeline is closed")
            code = self._lib.bs_process(self._handle, timestamp, ct.byref(native_ego), native_detections,
                len(detections), native_points, len(points), int(has_lidar), lidar_timestamp if has_lidar else 0.0,
                output, len(detections), ct.byref(result), self._error, len(self._error))
            if code != 0:
                raise ValueError(self._error.value.decode("utf-8", errors="replace"))
            objects = [{"track_id": obj.track_id, "label": CLASSES[obj.label], "confidence": obj.confidence,
                        "bbox": list(obj.bbox), "x": obj.x, "y": obj.y,
                        "relative_vx": obj.relative_vx if obj.velocity_valid else None,
                        "relative_vy": obj.relative_vy if obj.velocity_valid else None,
                        "ttc_s": obj.ttc_s if obj.ttc_valid else None,
                        "severity": ("clear", "caution", "warning", "critical")[obj.severity],
                        "in_region": bool(obj.in_region), "track_status": "tracked" if obj.tracked else "warming_up",
                        "range_source": "camera+lidar" if obj.fused else "camera"}
                       for obj in output[:result.object_count]]
        return {"timestamp": timestamp, "algorithm": self.algorithm.id,
                "status": "stale_ego" if result.status else "ok", "objects": objects}
