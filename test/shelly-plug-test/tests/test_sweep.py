"""Tests for how sweep.py handles battery-affected and unfinished runs; no GPU or plug needed."""

import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import sweep


def plan_rows(*labels):
    return [{"order": i + 1, "label": label, "clock": "900", "repeat": 1, "status": "pending", "run_id": ""}
            for i, label in enumerate(labels)]


def fake_row(label):
    return {"run_id": f"pc-1_x_{label}", "label": label, "avg_clock_mhz": "900",
            "duration_s": "10", "wall_energy_wh": "1.0"}


class RunOneTest(unittest.TestCase):
    def run_with_exit_code(self, code):
        done = subprocess.CompletedProcess(args=[], returncode=code)
        with mock.patch.object(sweep, "lock_clock", return_value=(0, "")), \
                mock.patch.object(sweep, "nvidia_smi", return_value=(0, "")), \
                mock.patch.object(sweep.subprocess, "run", return_value=done), \
                mock.patch.object(sweep, "last_run_row", return_value=fake_row("f900_r1")), \
                mock.patch("builtins.print"):
            return sweep.run_one("f900_r1", "900", 10, "<plug>")

    def test_normal_run(self):
        row, battery = self.run_with_exit_code(0)
        self.assertEqual(row["label"], "f900_r1")
        self.assertFalse(battery)

    def test_battery_exit_code_is_reported_not_raised(self):
        _, battery = self.run_with_exit_code(sweep.BATTERY_EXIT_CODE)
        self.assertTrue(battery)

    def test_unfinished_job_stops_the_sweep(self):
        with self.assertRaisesRegex(RuntimeError, "did not finish"):
            self.run_with_exit_code(sweep.FAILED_EXIT_CODE)

    def test_exit_codes_match_measure_run(self):
        import measure_run
        self.assertEqual(sweep.BATTERY_EXIT_CODE, measure_run.BATTERY_EXIT_CODE)
        self.assertEqual(sweep.FAILED_EXIT_CODE, measure_run.FAILED_EXIT_CODE)

    def test_other_exit_codes_still_stop_the_sweep(self):
        with self.assertRaises(RuntimeError):
            self.run_with_exit_code(1)


class RunPlanTest(unittest.TestCase):
    def run_plan(self, battery_flags, labels):
        """Run the plan loop with run_one returning the given battery flags in order."""
        plan = plan_rows(*labels)
        results = iter([(fake_row(p["label"]), flag) for p, flag in zip(plan, battery_flags)])
        args = types.SimpleNamespace(reference=4.74, tolerance=5.0, plug_ip="<plug>", force=False,
                                     command=None, work=10)
        with tempfile.TemporaryDirectory() as folder:
            args.plan = str(Path(folder) / "plan.csv")
            with mock.patch.object(sweep, "control_run", return_value=True), \
                    mock.patch.object(sweep, "run_one", side_effect=lambda *a, **k: next(results)), \
                    mock.patch.object(sweep, "nvidia_smi", return_value=(0, "")), \
                    mock.patch("builtins.print"):
                sweep.run_plan(args, plan, list(plan))
        return plan

    def test_battery_run_stays_pending_and_the_sweep_continues(self):
        plan = self.run_plan([False, True, False], ["a", "b", "c"])
        self.assertEqual([p["status"] for p in plan], ["done", "pending", "done"])
        self.assertEqual(plan[1]["run_id"], "")

    def test_unfinished_job_stays_pending(self):
        plan = plan_rows("a", "b", "c")
        results = iter([(fake_row("a"), False), RuntimeError("Run b: the job did not finish")])

        def next_result(*args, **kwargs):
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result

        args = types.SimpleNamespace(reference=4.74, tolerance=5.0, plug_ip="<plug>", force=False,
                                     command="job", work=10)
        with tempfile.TemporaryDirectory() as folder:
            args.plan = str(Path(folder) / "plan.csv")
            with mock.patch.object(sweep, "control_run", return_value=True), \
                    mock.patch.object(sweep, "run_one", side_effect=next_result), \
                    mock.patch.object(sweep, "nvidia_smi", return_value=(0, "")), \
                    mock.patch("builtins.print"), \
                    self.assertRaises(RuntimeError):
                sweep.run_plan(args, plan, list(plan[1:]))
        self.assertEqual([p["status"] for p in plan], ["pending", "pending", "pending"])

    def test_two_battery_runs_in_a_row_stop_the_sweep(self):
        plan = self.run_plan([True, True, False], ["a", "b", "c"])
        self.assertEqual([p["status"] for p in plan], ["pending", "pending", "pending"])

    def test_control_run_with_battery_does_not_pass(self):
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(sweep, "CONTROL_HISTORY", str(Path(folder) / "history.csv")), \
                mock.patch.object(sweep, "run_one", return_value=(
                    {"run_id": "c", "start_utc": "", "duration_s": "60", "idle_w": "26", "wall_energy_wh": "4.74"},
                    True)), \
                mock.patch("builtins.print"):
            self.assertFalse(sweep.control_run(4.74, 5.0, "<plug>"))


if __name__ == "__main__":
    unittest.main()
