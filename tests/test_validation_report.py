"""Check that saved evidence distinguishes passing, skipped, and failed tests."""

from io import StringIO
from pathlib import Path
import tempfile
import unittest

from blindspot.validate import RecordingResult, source_fingerprint, summarize


class ValidationReportTests(unittest.TestCase):
    def test_multiple_failed_subtests_count_as_one_failed_test_case(self):
        class Example(unittest.TestCase):
            def test_example(self):
                for i in range(3):
                    with self.subTest(case=i):
                        self.assertEqual(i, 20)
        result = unittest.TextTestRunner(stream=StringIO(), resultclass=RecordingResult).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Example))
        summary = summarize(result)
        self.assertEqual(summary["discovered_test_cases"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["passed"], 0)
        self.assertFalse(summary["suite_successful"])

    def test_skips_are_recorded_with_reason_and_never_counted_as_passes(self):
        class Example(unittest.TestCase):
            @unittest.skip("dependency absent")
            def test_optional(self):
                pass
            def test_core(self):
                pass
        result = unittest.TextTestRunner(stream=StringIO(), resultclass=RecordingResult).run(
            unittest.defaultTestLoader.loadTestsFromTestCase(Example))
        summary = summarize(result)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual(next(t for t in summary["tests"] if t["outcome"] == "skipped")["reason"], "dependency absent")

    def test_source_change_changes_the_evidence_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("setup.py", "setup.cfg", "package.xml"):
                (root/name).write_text("")
            (root/"blindspot").mkdir()
            source = root/"blindspot/core.py"
            source.write_text("value = 1\n")
            before = source_fingerprint(root)
            self.assertEqual(before, source_fingerprint(root))
            source.write_text("value = 2\n")
            self.assertNotEqual(before["sha256"], source_fingerprint(root)["sha256"])
