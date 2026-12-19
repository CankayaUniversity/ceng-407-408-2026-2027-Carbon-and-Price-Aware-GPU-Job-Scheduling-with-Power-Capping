"""Tests for the battery columns and the sleep blocking in measure_run.py; no GPU, plug or battery needed."""

import csv
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
RAW_RUN = Path(__file__).resolve().parents[1] / "data" / "raw" / "sweeps" / "run_pc-1_20261028_141040_tam.csv"
sys.path.insert(0, str(SCRIPTS))
import measure_run
from analyze_sweep import read_run

BATTERY_COLUMNS = ["batt_status", "batt_charge_mw", "batt_discharge_mw"]
LAST_COLUMNS = BATTERY_COLUMNS + ["gpu_energy_mj"]


def fake_pynvml(counter=True):
    nvml = types.ModuleType("pynvml")
    nvml.NVMLError = Exception
    nvml.NVML_TEMPERATURE_GPU = nvml.NVML_CLOCK_GRAPHICS = 0
    nvml.nvmlInit = nvml.nvmlShutdown = lambda: None
    nvml.nvmlDeviceGetHandleByIndex = lambda index: "gpu"
    nvml.nvmlDeviceGetName = lambda handle: "Test GPU"
    nvml.nvmlDeviceGetEnforcedPowerLimit = lambda handle: 80000
    nvml.nvmlDeviceGetPowerUsage = lambda handle: 12500
    nvml.nvmlDeviceGetUtilizationRates = lambda handle: types.SimpleNamespace(gpu=3)
    nvml.nvmlDeviceGetTemperature = lambda handle, sensor: 45
    nvml.nvmlDeviceGetClockInfo = lambda handle, clock: 1500
    if counter:
        nvml.nvmlDeviceGetTotalEnergyConsumption = lambda handle: 5_000_000
    else:
        def not_supported(handle):
            raise nvml.NVMLError("Not Supported")
        nvml.nvmlDeviceGetTotalEnergyConsumption = not_supported
    return nvml


def log_for(seconds, battery, read_battery=None, counter=True):
    """Run the logger thread for a few seconds and return the rows of its CSV file and the run state."""
    state = measure_run.RunState()
    stop = threading.Event()
    with tempfile.TemporaryDirectory() as folder, \
            mock.patch.dict(sys.modules, {"pynvml": fake_pynvml(counter)}), \
            mock.patch.object(measure_run, "open_battery", return_value=battery), \
            mock.patch.object(measure_run, "read_battery", read_battery, create=True), \
            mock.patch("builtins.print"):
        path = Path(folder) / "run_test.csv"
        thread = threading.Thread(target=measure_run.logger, args=(path, "test", None, stop, state))
        thread.start()
        time.sleep(seconds)
        stop.set()
        thread.join(timeout=3)
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return rows, state


class BatteryColumnsTest(unittest.TestCase):
    def test_battery_readings_are_logged_every_second(self):
        rows, state = log_for(1.5, battery="battery", read_battery=lambda b: ("Discharging", 0.0, 1200.0))
        self.assertGreaterEqual(len(rows), 2)
        self.assertEqual(list(rows[0])[-4:], LAST_COLUMNS)
        self.assertEqual(rows[0]["batt_status"], "Discharging")
        self.assertEqual(float(rows[0]["batt_discharge_mw"]), 1200.0)
        self.assertEqual(state.battery_active_s, len(rows))

    def test_small_battery_currents_do_not_count_as_active(self):
        rows, state = log_for(1.5, battery="battery", read_battery=lambda b: ("Idle", 0.0, 300.0))
        self.assertEqual(rows[0]["batt_status"], "Idle")
        self.assertEqual(state.battery_active_s, 0)

    def test_columns_stay_blank_without_a_battery(self):
        rows, state = log_for(1.5, battery=None)
        self.assertEqual(list(rows[0])[-4:], LAST_COLUMNS)
        self.assertEqual([rows[0][c] for c in BATTERY_COLUMNS], ["", "", ""])
        self.assertEqual(rows[0]["gpu_power_w"], "12.5")

    def test_a_failed_battery_read_leaves_the_row_blank(self):
        def broken(battery):
            raise OSError("WMI not responding")
        rows, _ = log_for(1.5, battery="battery", read_battery=broken)
        self.assertEqual([rows[0][c] for c in BATTERY_COLUMNS], ["", "", ""])


class EnergyCounterTest(unittest.TestCase):
    def test_counter_is_logged_in_mj(self):
        rows, _ = log_for(1.5, battery=None)
        self.assertEqual(rows[0]["gpu_energy_mj"], "5000000")

    def test_column_stays_blank_if_the_gpu_has_no_counter(self):
        rows, _ = log_for(1.5, battery=None, counter=False)
        self.assertEqual(rows[0]["gpu_energy_mj"], "")
        self.assertEqual(rows[0]["gpu_power_w"], "12.5")

    def test_load_energy_from_counter_covers_the_same_interval_as_power_times_time(self):
        # 50 W during 3 s of load; samples once per second, counter rises 50 J (50,000 mJ) per second
        samples = []
        counter = 0
        for t, phase in enumerate(["idle1", "load", "load", "load", "idle2", "idle2"]):
            samples.append((phase, float(t), 100.0, 50.0, 60, 1500, 0, counter))
            counter += 50_000  # mJ per second at 50 W
        gpu_wh, seconds = measure_run.energy_wh(samples, "load", measure_run.GPU)
        self.assertEqual(seconds, 3.0)
        self.assertAlmostEqual(measure_run.counter_wh(samples, "load"), gpu_wh)
        self.assertAlmostEqual(gpu_wh, 50 * 3 / 3600)

    def test_missing_counter_gives_nan(self):
        samples = [(p, float(t), 100.0, 50.0, 60, 1500, 0, None)
                   for t, p in enumerate(["idle1", "load", "load", "idle2"])]
        self.assertTrue(measure_run.math.isnan(measure_run.counter_wh(samples, "load")))


class AnalysisUnchangedTest(unittest.TestCase):
    def test_extra_battery_and_counter_columns_do_not_change_the_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            data = pd.read_csv(RAW_RUN)
            data["batt_status"], data["batt_charge_mw"], data["batt_discharge_mw"] = "Idle", 0.0, 0.0
            data["gpu_energy_mj"] = 5_000_000
            path = Path(folder) / "with_battery.csv"
            data.to_csv(path, index=False)
            self.assertEqual(read_run(path), read_run(RAW_RUN))


class JobFinishedTest(unittest.TestCase):
    def args(self, command=None, work=None):
        return types.SimpleNamespace(command=command, work=work)

    def run_command_with_exit_code(self, code):
        state = measure_run.RunState()
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            log = str(Path(folder) / "command.log")
            measure_run.run_command(state, f'"{sys.executable}" -c "import sys; sys.exit({code})"', log)
        return state

    def test_a_failed_command_is_not_a_finished_job(self):
        state = self.run_command_with_exit_code(7)
        self.assertFalse(measure_run.job_finished(self.args(command="job"), state))

    def test_a_successful_command_is_a_finished_job(self):
        state = self.run_command_with_exit_code(0)
        self.assertTrue(measure_run.job_finished(self.args(command="job"), state))

    def test_matrix_job_must_reach_its_work_target(self):
        state = measure_run.RunState()
        state.load_ended = True
        state.work_done = 990
        self.assertFalse(measure_run.job_finished(self.args(work=1000), state))
        state.work_done = 1000
        self.assertTrue(measure_run.job_finished(self.args(work=1000), state))

    def timed_load(self, temp_c):
        """Runs gpu_load for a timed load with a fake CuPy, the GPU at `temp_c`."""
        state = measure_run.RunState()
        state.last_temp_c = temp_c
        with mock.patch.dict(sys.modules, {"cupy": mock.MagicMock()}), mock.patch("builtins.print"):
            measure_run.gpu_load(state, duration=0.2, target_work=None, fp16=False)
        return state

    def test_a_timed_load_that_runs_its_duration_finishes(self):
        state = self.timed_load(temp_c=60)
        self.assertGreater(state.work_done, 0)
        self.assertTrue(measure_run.job_finished(self.args(), state))

    def test_a_load_interrupted_with_ctrl_c_is_not_finished(self):
        args = types.SimpleNamespace(command=None, work=None, duration=60, cool_below=0, idle=0, cpu=False,
                                     fp16=False, label="full_r1")
        state = measure_run.RunState()
        with mock.patch.object(measure_run, "gpu_load", side_effect=KeyboardInterrupt), \
                mock.patch("builtins.print"):
            elapsed = measure_run.run_phases(args, state, "x")[0]
        self.assertIsNone(elapsed)
        self.assertFalse(measure_run.job_finished(args, state))
        with mock.patch("builtins.print"):
            code = measure_run.record_run(args, state, "run_x.csv", "x", elapsed, None, None, {})
        self.assertEqual(code, measure_run.FAILED_EXIT_CODE)

    def test_a_timed_load_stopped_by_the_temperature_limit_is_not_finished(self):
        state = self.timed_load(temp_c=measure_run.TEMP_LIMIT_C)
        self.assertTrue(state.stopped_hot)
        self.assertFalse(measure_run.job_finished(self.args(), state))


class RecordRunTest(unittest.TestCase):
    RESULT = {"idle_w": 25.0, "wall_wh": 5.0, "above_idle_wh": 2.0, "gpu_wh": 3.0, "max_temp_c": 70}

    def record(self, work_done):
        """Calls record_run in an empty folder (runs.csv is written to the working folder)."""
        state = measure_run.RunState()
        state.work_done = work_done
        state.load_ended = True
        args = types.SimpleNamespace(command="job", work=None, label="full_r1", cpu=False)
        start = measure_run.datetime.now(measure_run.timezone.utc)
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as folder, mock.patch("builtins.print"):
            os.chdir(folder)
            try:
                code = measure_run.record_run(args, state, "run_x.csv", "x", 120.0, start, start, self.RESULT)
                runs = Path("runs.csv")
                rows = list(csv.DictReader(runs.open(encoding="utf-8"))) if runs.exists() else []
            finally:
                os.chdir(here)
        return code, rows

    def test_an_unfinished_job_is_not_added_to_runs_csv(self):
        code, rows = self.record(work_done=0)
        self.assertEqual(code, measure_run.FAILED_EXIT_CODE)
        self.assertEqual(rows, [])

    def test_a_finished_job_is_added_to_runs_csv(self):
        code, rows = self.record(work_done=1)
        self.assertEqual(code, 0)
        self.assertEqual([row["run_id"] for row in rows], ["x"])


class KeepAwakeTest(unittest.TestCase):
    def test_does_nothing_outside_windows(self):
        with mock.patch.object(measure_run.os, "name", "posix"):
            self.assertIsNone(measure_run.keep_awake())

    def test_asks_windows_to_stay_awake_with_the_screen_on(self):
        kernel32 = mock.Mock()
        fake_ctypes = types.SimpleNamespace(windll=types.SimpleNamespace(kernel32=kernel32))
        with mock.patch.object(measure_run.os, "name", "nt"), mock.patch.dict(sys.modules, {"ctypes": fake_ctypes}):
            measure_run.keep_awake()
        kernel32.SetThreadExecutionState.assert_called_once_with(0x80000003)


if __name__ == "__main__":
    unittest.main()
