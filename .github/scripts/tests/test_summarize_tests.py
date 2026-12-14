"""Verify summary parsing and missing-report behavior using temporary XML."""
import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import summarize_tests as summary


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def write(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def test_missing_reports(self):
        path = self.root / "missing.xml"
        self.assertEqual(summary.read_test_results(path), ["N/A"] * 5)
        self.assertEqual(summary.read_coverage(path), ["N/A"] * 2)

    def test_junit_outcomes(self):
        path = self.write("junit.xml", """<testsuites><testsuite>
            <testcase name="pass" />
            <testcase name="fail"><failure /></testcase>
            <testcase name="error"><error /></testcase>
            <testcase name="skip"><skipped /></testcase>
        </testsuite></testsuites>""")
        self.assertEqual(summary.read_test_results(path), [4, 1, 1, 1, 1])

    def test_coverage_columns(self):
        path = self.write("coverage.xml", '<coverage lines-valid="10" lines-covered="8" branches-valid="4" branches-covered="3" />')
        self.assertEqual(summary.read_coverage(path), ["80.00%", "75.00%"])

    def test_no_branches(self):
        path = self.write("coverage.xml", '<coverage lines-valid="2" lines-covered="2" branches-valid="0" branches-covered="0" />')
        self.assertEqual(summary.read_coverage(path), ["100.00%", "N/A"])

    def test_summary_written_to_actions_file(self):
        self.write("panel/junit.xml", '<testsuite><testcase name="pass" /></testsuite>')
        self.write("panel/coverage.xml", '<coverage lines-valid="4" lines-covered="3" branches-valid="2" branches-covered="1" />')
        output = self.root / "summary.md"
        with patch.object(summary, "REPORT_DIR", self.root), patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(output)}), contextlib.redirect_stdout(io.StringIO()):
            summary.main()
        result = output.read_text(encoding="utf-8")
        self.assertIn("| Panel | 1 | 1 | 0 | 0 | 0 | 75.00% | 50.00% |", result)
        self.assertIn("| Data Pipeline | N/A | N/A | N/A | N/A | N/A | N/A | N/A |", result)
        self.assertNotIn("Combined", result)
        for line in result.splitlines():
            if line.startswith("|"):
                self.assertEqual(line.count("|"), 9)


if __name__ == "__main__":
    unittest.main()
