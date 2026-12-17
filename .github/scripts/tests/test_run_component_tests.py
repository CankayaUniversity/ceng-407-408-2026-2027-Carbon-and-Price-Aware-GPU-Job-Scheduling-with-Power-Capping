"""Check command construction and the real coverage gate in an isolated fixture."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_component_tests as runner


class ComponentRunnerTests(unittest.TestCase):
    def test_component_commands(self):
        expected = {
            "data-pipeline": ("src/data_pipeline", ".", 80, ()),
            "panel": ("src/panel", ".", 80, ()),
            "simulation": ("src/simulation", ".", 60, ()),
            "job-profiler": (".", "src/job_profiler", 60, ("src/job_profiler/tests",)),
            "job-benchmark": ("src/job_benchmark", ".", 80, ()),
            "measurement": ("test/shelly-plug-test", "scripts", 30, ()),
        }
        self.assertEqual(set(runner.COMPONENTS), set(expected))
        with tempfile.TemporaryDirectory(prefix="repo with spaces ") as temp:
            root = Path(temp)
            for name, (directory, source, floor, paths) in expected.items():
                with self.subTest(component=name):
                    command, cwd = runner.build_command(name, root)
                    report = root / "test-reports" / name
                    self.assertEqual(cwd, root / directory)
                    self.assertEqual(command, [
                        sys.executable, "-m", "pytest", "-q", *paths,
                        f"--cov={source}",
                        f"--cov-config={root / '.coveragerc'}",
                        f"--cov-fail-under={floor}",
                        "--cov-report=term-missing",
                        f"--cov-report=html:{report / 'html'}",
                        f"--cov-report=xml:{report / 'coverage.xml'}",
                        f"--junitxml={report / 'junit.xml'}",
                    ])

    def test_propagates_pytest_exit_status(self):
        command, cwd = runner.build_command("panel")
        with patch.object(runner.subprocess, "run") as execute:
            for code in (0, 1, 2, 5):
                with self.subTest(code=code):
                    execute.reset_mock()
                    execute.return_value = subprocess.CompletedProcess(command, code)
                    self.assertEqual(runner.main(["panel"]), code)
                    execute.assert_called_once_with(command, cwd=cwd, check=False)

    def test_coverage_gate_includes_subprocesses(self):
        with tempfile.TemporaryDirectory(prefix="coverage gate ") as temp:
            root = Path(temp)
            (root / ".coveragerc").write_bytes((runner.ROOT / ".coveragerc").read_bytes())
            command, cwd = runner.build_command("panel", root)
            cwd.mkdir(parents=True)
            (cwd / "example.py").write_text(
                "def choose(flag):\n    if flag:\n        return 1\n    return 0\n",
                encoding="utf-8",
            )
            test_dir = cwd / "tests"
            test_dir.mkdir()
            test_path = test_dir / "test_example.py"

            def run(expression):
                test_path.write_text(
                    "import subprocess, sys\n"
                    "def test_cli():\n"
                    f"    subprocess.run([sys.executable, '-c', {expression!r}], check=True)\n",
                    encoding="utf-8",
                )
                return subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False)

            passing = run("from example import choose; assert choose(True) == 1; assert choose(False) == 0")
            self.assertEqual(passing.returncode, 0, passing.stdout + passing.stderr)
            failing = run("from example import choose; assert choose(True) == 1")
            self.assertEqual(failing.returncode, 1, failing.stdout + failing.stderr)
            self.assertIn("FAIL Required test coverage", failing.stdout)
            self.assertIn("1 passed", failing.stdout)
            report = root / "test-reports" / "panel"
            for filename in ("coverage.xml", "junit.xml", "html/index.html"):
                self.assertTrue((report / filename).is_file(), filename)

    def test_rejects_unknown_component(self):
        with patch.object(runner.subprocess, "run") as execute:
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    runner.main(["unknown"])
            self.assertEqual(error.exception.code, 2)
            execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
