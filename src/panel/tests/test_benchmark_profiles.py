"""Offline import contract and shared simulation integration."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

PANEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANEL_DIR))
from benchmark_profiles import (  # noqa: E402
    MAX_UPLOAD_BYTES, benchmark_export, benchmark_provenance, benchmark_schedule_profile, read_benchmark,
)
from simulation_adapter import run_comparison  # noqa: E402


def producer_result(setting="1200", method="tokens"):
    """Use the actual estimator and transfer code without a server or GPU.

    Keep the producer in a subprocess because the profiler's script-local
    imports and the panel's package import use different module namespaces.
    """
    code = """
import json
import sys
import pandas as pd
from estimate import estimate_job
from transfer import estimate_all_settings, load_hardware, load_power
sample = pd.DataFrame({
    'id': ['private-id-1', 'private-id-2'],
    'prompt_tokens': [100, 800], 'output_tokens': [10, 120],
    'prompt_s': [0.1, 0.8], 'output_s': [0.2, 2.4],
    'wall_s': [0.4, 3.3], 'finish_reason': ['stop', 'length'],
})
setting, method = sys.argv[1:]
tokens = [100, 200, 800, 500] * 30 if method == 'tokens' else [0] * 120
estimate = estimate_job(sample, tokens, method=method)
rows = estimate_all_settings(sample, tokens, setting, load_hardware(), method=method,
                            ratio_prompt_tokens=sample.prompt_tokens.tolist() if method == 'mean' else None,
                            run_to_run=0.02, power=load_power())
print(json.dumps({**estimate, 'settings': rows, 'unavailable_settings': {},
                  'task': 'summarize', 'benchmark_setting': setting,
                  'benchmark_elapsed_s': 6.0, 'measured_utc': '2026-12-19T12:00:00Z',
                  'warmup_requests': 1, 'capped_in_sample': 1,
                  'input': 'private/path.jsonl', 'request_parameters': {'model': 'private-model'},
                  'sample': sample.to_dict('records')}))
"""
    output = subprocess.check_output([sys.executable, "-c", code, setting, method],
                                     cwd=PANEL_DIR.parent / "job_benchmark", text=True)
    return json.loads(output)


def encode(data):
    return json.dumps(data).encode("utf-8")


def remove_energy(row, *, wall=False):
    row.update(above_idle_wh=None, above_idle_low_wh=None, above_idle_high_wh=None, idle_w=None)
    if wall:
        row.update(energy_wh=None, energy_low_wh=None, energy_high_wh=None, power_tasks=None, power_w=None)


class BenchmarkImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = producer_result()

    def setUp(self):
        self.data = copy.deepcopy(self.original)

    def test_actual_producer_output_and_units(self):
        raw = encode(self.data)
        parsed = read_benchmark(raw)
        self.assertEqual(parsed["benchmark_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(parsed["request_count"], 120)
        self.assertEqual(parsed["benchmark_sample_requests"], 2)
        self.assertEqual(len(parsed["benchmark_rows"]), 6)
        self.assertEqual(parsed["benchmark_capped_in_sample"], 1)
        self.assertNotIn("private", json.dumps(parsed))
        self.assertNotIn("model_sha256", parsed)
        self.assertFalse(parsed["benchmark_overhead_included"])
        self.assertFalse(parsed["benchmark_intervals_used_for_scheduling"])
        for basis, col in (("wall", "energy_wh"), ("marginal", "above_idle_wh")):
            profile = benchmark_schedule_profile(parsed["benchmark_rows"], basis)
            for row in self.data["settings"]:
                self.assertAlmostEqual(profile.loc["full" if row["setting"] == "full" else f'lgc_{row["setting"]}', "duration_s"], row["duration_s"])
                self.assertAlmostEqual(profile.loc["full" if row["setting"] == "full" else f'lgc_{row["setting"]}', "energy_kwh"], row[col] / 1000)

    def test_partial_data_and_missing_energy(self):
        self.data["settings"] = [row for row in self.data["settings"] if row["setting"] != "900"]
        self.data["unavailable_settings"] = {"900": "no ratio"}
        remove_energy(next(row for row in self.data["settings"] if row["setting"] == "1500"))
        remove_energy(next(row for row in self.data["settings"] if row["setting"] == "1800"), wall=True)
        parsed = read_benchmark(encode(self.data))
        self.assertEqual(parsed["benchmark_unavailable_settings"], ["lgc_900"])
        self.assertEqual(set(benchmark_schedule_profile(parsed["benchmark_rows"], "wall").index),
                         {"full", "lgc_1200", "lgc_1500", "lgc_2100"})
        self.assertEqual(set(benchmark_schedule_profile(parsed["benchmark_rows"], "marginal").index),
                         {"full", "lgc_1200", "lgc_2100"})
        metadata = benchmark_provenance(parsed, "marginal")
        self.assertEqual(set(metadata["benchmark_excluded_settings"]), {"lgc_900", "lgc_1500", "lgc_1800"})
        self.assertEqual(benchmark_export(metadata)["benchmark_excluded_settings"], "lgc_900;lgc_1500;lgc_1800")

    def test_full_wall_only_is_usable(self):
        remove_energy(next(row for row in self.data["settings"] if row["setting"] == "full"))
        parsed = read_benchmark(encode(self.data))
        self.assertIn("full", benchmark_schedule_profile(parsed["benchmark_rows"], "wall").index)
        with self.assertRaisesRegex(ValueError, "Full-speed energy"):
            benchmark_schedule_profile(parsed["benchmark_rows"], "marginal")

    def test_negative_interval_bounds_are_not_clipped_or_used(self):
        for row in self.data["settings"]:
            for key in ("low_s", "energy_low_wh", "above_idle_low_wh"):
                row[key] = -1
        parsed = read_benchmark(encode(self.data))
        self.assertTrue(all(row["low_s"] == -1 for row in parsed["benchmark_rows"]))
        self.assertTrue((benchmark_schedule_profile(parsed["benchmark_rows"], "wall").duration_s > 0).all())

    def test_mean_method_and_full_speed_benchmark(self):
        parsed = read_benchmark(encode(producer_result("full", "mean")))
        self.assertEqual(parsed["benchmark_method"], "mean")
        self.assertEqual(parsed["benchmark_setting"], "full")
        self.assertEqual(next(row for row in parsed["benchmark_rows"] if row["setting"] == "full")["ratio_tasks"], 0)

    def test_sample_record_consistency(self):
        for key, value in (("wall_s", 10), ("prompt_tokens", -1), ("output_s", True),
                           ("finish_reason", "length")):
            data = copy.deepcopy(self.data)
            data["sample"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_benchmark(encode(data))

    def test_reference_power_consistency(self):
        for key, value in (("power_w", 1), ("idle_w", 10000), ("power_w", float("inf"))):
            data = copy.deepcopy(self.data)
            data["settings"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_benchmark(encode(data))

    def test_malformed_documents_rejected(self):
        for raw in (b"", b"{", b"[]", b"\xff", b'{"task":1,"task":2}',
                    b'{"a":NaN}', b'{"a":Infinity}', b"[" * 2000, b" " * (MAX_UPLOAD_BYTES + 1)):
            with self.subTest(length=len(raw), prefix=raw[:20]), self.assertRaises(ValueError):
                read_benchmark(raw)

    def test_invalid_metadata_rejected(self):
        cases = {
            "task": "unknown", "benchmark_setting": None, "method": {},
            "requests": True, "sample_requests": 121, "warmup_requests": -1,
            "capped_in_sample": 3, "sample": [], "confidence": 1,
            "sample_s": 10, "benchmark_elapsed_s": -1, "measured_utc": "bad",
            "settings": [], "unavailable_settings": {"full": "missing"}, "duration_s": 0,
        }
        for key, value in cases.items():
            data = {**self.data, key: value}
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_benchmark(encode(data))

    def test_invalid_rows_rejected(self):
        cases = {"setting": "unknown", "duration_s": 0, "low_s": 1e9, "high_s": "0",
                 "energy_wh": -1, "above_idle_wh": 1e9, "ratio_tasks": -1,
                 "requests": 4, "sample_requests": 3, "sample_s": 0,
                 "measured_at": "full", "confidence": 0.4, "method": "mean",
                 "power_tasks": None, "energy_high_wh": None, "above_idle_low_wh": True}
        for key, value in cases.items():
            data = copy.deepcopy(self.data)
            data["settings"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_benchmark(encode(data))
        for missing in ("full", "1200"):
            data = copy.deepcopy(self.data)
            data["settings"] = [row for row in data["settings"] if row["setting"] != missing]
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                read_benchmark(encode(data))
        self.data["settings"][-1] = self.data["settings"][0]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_benchmark(encode(self.data))

    def test_six_strategy_engine_and_full_only(self):
        parsed = read_benchmark(encode(self.data))
        market = pd.DataFrame(
            {"price": np.tile(np.linspace(1, 3, 24), 4), "ci": 0.5, "ci_licensed_only": 0.5},
            index=pd.date_range("2026-10-01", periods=96, freq="h", tz="Europe/Istanbul"),
        )
        for rows in (parsed["benchmark_rows"], [row for row in parsed["benchmark_rows"] if row["setting"] == "full"]):
            for energy in ("wall", "marginal"):
                profile = benchmark_schedule_profile(rows, energy)
                days, summary = run_comparison(market, profile, first_day="2026-10-02", last_day="2026-10-02")
                self.assertEqual(len(summary), 6)
                self.assertTrue(set(days.setting) <= set(profile.index))
                full = days.loc[days.strategy == "immediate"].iloc[0]
                self.assertAlmostEqual(full.duration_s, profile.loc["full", "duration_s"])
                self.assertAlmostEqual(full.energy_kwh, profile.loc["full", "energy_kwh"])
