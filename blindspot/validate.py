"""Run the software test suite and save reproducible evidence of its scope.

Optional stress runs use synthetic observations; no real-data accuracy is inferred
from test success. Run from a source checkout containing tests and examples.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
import json
import os
from pathlib import Path
import platform
import time
import unittest

from .config import Config
from .replay import run_manifest


class RecordingResult(unittest.TextTestResult):
    """Record parent test outcomes accurately even with many failed subtests."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.outcomes = {}

    def addSuccess(self, test):
        super().addSuccess(test)
        self.outcomes.setdefault(test.id(), {"outcome": "passed"})

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.outcomes[test.id()] = {"outcome": "failed"}

    def addError(self, test, err):
        super().addError(test, err)
        self.outcomes[test.id()] = {"outcome": "error"}

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.outcomes[test.id()] = {"outcome": "skipped", "reason": reason}

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.outcomes[test.id()] = {"outcome": "expected_failure"}

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.outcomes[test.id()] = {"outcome": "unexpected_success"}

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.outcomes[test.id()] = {"outcome": "failed" if issubclass(err[0], test.failureException) else "error"}


def source_fingerprint(root):
    paths = {p for folder in ("blindspot", "tests", "launch") for p in (root/folder).glob("*.py")}
    paths.update((root/"config").glob("*.json"))
    paths.update((root/"examples").glob("*.json"))
    paths.update(root.glob("requirements*.txt"))
    paths.update(p for p in (root/"native").rglob("*") if p.is_file() and p.suffix in (".cpp", ".hpp", ".h", ".txt"))
    # Cover dashboard source and local libraries, but exclude generated JSON to
    # avoid a validation-report -> export -> report fingerprint cycle.
    paths.update(p for p in (root/"dashboard/dist").rglob("*") if p.is_file() and p.suffix in (".js", ".css", ".html"))
    paths.update(root/name for name in ("setup.py", "setup.cfg", "package.xml", "pyproject.toml") if (root/name).is_file())
    files = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, "files": files}


def summarize(result):
    counts = Counter(row["outcome"] for row in result.outcomes.values())
    return {"discovered_test_cases": result.testsRun,
            **{name: counts[name] for name in ("passed", "failed", "error", "skipped", "expected_failure", "unexpected_success")},
            "suite_successful": result.wasSuccessful(),
            "tests": [{"id": name, **row} for name, row in sorted(result.outcomes.items())]}


def run(root, stress=False, require_all=False, backend="python"):
    started = time.perf_counter()
    fingerprint = source_fingerprint(root)
    output = StringIO()
    # Older fixture tests use repository-relative paths. Restore the caller's cwd.
    previous = Path.cwd()
    try:
        os.chdir(root)
        suite = unittest.defaultTestLoader.discover(str(root/"tests"))
        result = unittest.TextTestRunner(stream=output, verbosity=2, resultclass=RecordingResult).run(suite)
        summary = summarize(result)
        success = result.wasSuccessful() and (not require_all or not result.skipped)
        replays = {}
        if success:
            print("Tests passed; evaluating synthetic observations...", flush=True)
            replays["small_test_split"] = run_manifest(root/"examples/synthetic.json", Config(), "test", backend=backend)
            if stress:
                print("Processing 100,000 synthetic scenarios, followed by the test subset...", flush=True)
                replays["stress_all"] = run_manifest(root/"examples/stress-100k.json", Config(), "all", backend=backend)
                replays["heldout_synthetic"] = run_manifest(root/"examples/stress-100k.json", Config(), "test", backend=backend)
        packages = {}
        for name in ("pyarrow", "opencv-python", "opencv-python-headless", "numpy", "ultralytics"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                packages[name] = None
        source_unchanged = source_fingerprint(root) == fingerprint
        return {"schema_version": 1, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "success": success and source_unchanged, "require_all_tests": require_all,
                "source_unchanged_during_run": source_unchanged, "source_fingerprint": fingerprint,
                "environment": {"python": platform.python_version(), "platform": platform.platform(), "packages": packages},
                "test_results": summary, "test_log": output.getvalue(), "replays": replays,
                "replay_backend": backend,
                "elapsed_s": time.perf_counter()-started,
                "not_evaluated": ["Real camera detection accuracy or inference latency", "Real Waymo dataset performance",
                                  "Native ROS 2 runtime / DDS / rosbag transport", "Real-world TTC accuracy", "Hardware cost or vehicle deployment"],
                "coverage_percent": None,
                "evidence_note": "Software and fixture tests plus synthetic observation replays only. Test counts are not coverage or real-data accuracy."}
    finally:
        os.chdir(previous)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stress", action="store_true", help="Also run the 100,000-scenario synthetic pool and its test split")
    parser.add_argument("--require-all", action="store_true", help="Fail if any test is skipped")
    parser.add_argument("--backend", choices=("python", "cpp"), default="python", help="Backend for synthetic replay evaluation")
    parser.add_argument("--output", default="reports/validation.json")
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if not (root/"tests").is_dir():
        parser.error("Run validation from a source checkout containing tests/")
    target = Path(args.output).resolve()
    result = run(root, args.stress, args.require_all, args.backend)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    counts = result["test_results"]
    print(f"{counts['passed']} passed, {counts['skipped']} skipped, {counts['failed']} failed, {counts['error']} errors. Report: {target}")
    if not result["success"]:
        print(result["test_log"])
        parser.exit(1)


if __name__ == "__main__":
    main()
