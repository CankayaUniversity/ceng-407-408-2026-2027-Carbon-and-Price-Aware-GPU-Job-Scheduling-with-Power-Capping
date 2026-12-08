"""Tests for the battery columns and the sleep blocking in measure_run.py; no GPU, plug or battery needed."""

import csv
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


def fake_pynvml():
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
    return nvml


def log_for(seconds, battery, read_battery=None):
    """Run the logger thread for a few seconds and return the rows of its CSV file and the run state."""
    state = measure_run.RunState()
    stop = threading.Event()
    with tempfile.TemporaryDirectory() as folder, \
            mock.patch.dict(sys.modules, {"pynvml": fake_pynvml()}), \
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
        self.assertEqual(list(rows[0])[-3:], BATTERY_COLUMNS)
        self.assertEqual(rows[0]["batt_status"], "Discharging")
        self.assertEqual(float(rows[0]["batt_discharge_mw"]), 1200.0)
        self.assertEqual(state.battery_active_s, len(rows))

    def test_small_battery_currents_do_not_count_as_active(self):
        rows, state = log_for(1.5, battery="battery", read_battery=lambda b: ("Idle", 0.0, 300.0))
        self.assertEqual(rows[0]["batt_status"], "Idle")
        self.assertEqual(state.battery_active_s, 0)

    def test_columns_stay_blank_without_a_battery(self):
        rows, state = log_for(1.5, battery=None)
        self.assertEqual(list(rows[0])[-3:], BATTERY_COLUMNS)
        self.assertEqual([rows[0][c] for c in BATTERY_COLUMNS], ["", "", ""])
        self.assertEqual(rows[0]["gpu_power_w"], "12.5")

    def test_a_failed_battery_read_leaves_the_row_blank(self):
        def broken(battery):
            raise OSError("WMI not responding")
        rows, _ = log_for(1.5, battery="battery", read_battery=broken)
        self.assertEqual([rows[0][c] for c in BATTERY_COLUMNS], ["", "", ""])


class AnalysisUnchangedTest(unittest.TestCase):
    def test_extra_battery_columns_do_not_change_the_analysis(self):
        with tempfile.TemporaryDirectory() as folder:
            data = pd.read_csv(RAW_RUN)
            data["batt_status"], data["batt_charge_mw"], data["batt_discharge_mw"] = "Idle", 0.0, 0.0
            path = Path(folder) / "with_battery.csv"
            data.to_csv(path, index=False)
            self.assertEqual(read_run(path), read_run(RAW_RUN))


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
