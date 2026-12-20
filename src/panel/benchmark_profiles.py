"""Read offline job_benchmark results and adapt them to the shared scheduler."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime

import pandas as pd

from estimated_profiles import PROFILE_SETTINGS, TASK_LABELS, profile_fingerprint
from simulation_adapter import ENERGY_COLUMNS, profile_from_rows

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
ENERGY_INTERVALS = {
    "wall": ("energy_wh", "energy_low_wh", "energy_high_wh"),
    "marginal": ("above_idle_wh", "above_idle_low_wh", "above_idle_high_wh"),
}
SETTING_ORDER = ("full", *sorted(PROFILE_SETTINGS - {"full"}, key=lambda name: int(name[4:])))
# The producer/profiler use "900", etc.; simulation uses "lgc_900".
BENCHMARK_SETTINGS = {name.removeprefix("lgc_"): name for name in SETTING_ORDER}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate field in benchmark JSON.")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}.")


def _number(data, key, minimum=None):
    value = data.get(key)
    if type(value) not in (int, float):
        raise ValueError(f"Invalid benchmark field: {key}.")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite or (minimum is not None and value < minimum):
        raise ValueError(f"Invalid benchmark field: {key}.")
    return float(value)


def _integer(data, key, minimum=0):
    value = data.get(key)
    # Counts are also exported as JSON numbers; keep them exactly representable.
    if type(value) is not int or not minimum <= value <= 2**53 - 1:
        raise ValueError(f"Invalid benchmark field: {key}.")
    return value


def _interval(data, fields, *, optional=False):
    point, low, high = fields
    if optional and all(key in data and data[key] is None for key in fields):
        return dict.fromkeys(fields)
    values = {point: _number(data, point, 0), low: _number(data, low), high: _number(data, high)}
    if not values[low] <= values[point] <= values[high]:
        raise ValueError(f"Invalid benchmark interval: {point}.")
    # The producer's statistical intervals are not clipped at zero.
    return values


def read_benchmark(raw: bytes) -> dict:
    """Validate the current run_benchmark.py output; keep only scheduler-relevant data.

    This format has no version, device/model fingerprint or proof of measurement.
    The upload hash identifies the file, not the hardware used to produce it.
    """
    if not raw or len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Upload a non-empty benchmark JSON file of at most 5 MiB.")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object,
                          parse_constant=_invalid_constant)
    except (UnicodeError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid benchmark JSON.") from exc
    if not isinstance(data, dict):
        raise ValueError("Expected a benchmark JSON object.")
    task, setting, method = (data.get(key) for key in ("task", "benchmark_setting", "method"))
    if not isinstance(task, str) or task not in TASK_LABELS:
        raise ValueError("Unsupported benchmark task.")
    if not isinstance(setting, str) or setting not in BENCHMARK_SETTINGS:
        raise ValueError("Use a benchmark generated with --setting for PC-1.")
    if method not in ("mean", "tokens"):
        raise ValueError("Unknown benchmark estimation method.")
    count = _integer(data, "requests", 2)
    sample_count = _integer(data, "sample_requests", 2)
    warmup = _integer(data, "warmup_requests")
    capped = _integer(data, "capped_in_sample")
    if sample_count > count or warmup > count or capped > sample_count:
        raise ValueError("Inconsistent benchmark request counts.")
    sample = data.get("sample")
    if not isinstance(sample, list) or len(sample) != sample_count or not all(isinstance(row, dict) for row in sample):
        raise ValueError("Missing or inconsistent benchmark sample records.")
    confidence = _number(data, "confidence")
    if not 0 < confidence < 1:
        raise ValueError("Benchmark confidence must lie between zero and one.")
    sample_s = _number(data, "sample_s", 0)
    elapsed_s = _number(data, "benchmark_elapsed_s", 0)
    if elapsed_s < sample_s:
        raise ValueError("Benchmark elapsed time cannot be shorter than its sample time.")
    sample_times = []
    for record in sample:
        for field in ("prompt_tokens", "output_tokens", "prompt_s", "output_s"):
            _number(record, field, 0)
        sample_times.append(_number(record, "wall_s", 0))
    if (not math.isclose(sum(sample_times), sample_s, rel_tol=1e-9, abs_tol=1e-12)
            or sum(row.get("finish_reason") == "length" for row in sample) != capped):
        raise ValueError("Benchmark sample records do not match the reported totals.")
    measured_utc = data.get("measured_utc")
    try:
        if not isinstance(measured_utc, str) or len(measured_utc) != 20:
            raise ValueError
        datetime.strptime(measured_utc, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError as exc:
        raise ValueError("Missing or invalid benchmark UTC timestamp.") from exc
    local = _interval(data, ("duration_s", "low_s", "high_s"))
    if local["duration_s"] <= 0:
        raise ValueError("Benchmark duration must be positive.")

    settings = data.get("settings")
    if not isinstance(settings, list) or not 1 <= len(settings) <= len(PROFILE_SETTINGS):
        raise ValueError("No usable GPU setting estimates. Generate a benchmark with --setting.")
    rows = {}
    for row in settings:
        if not isinstance(row, dict):
            raise ValueError("Invalid benchmark setting row.")
        name = row.get("setting")
        if not isinstance(name, str) or name not in BENCHMARK_SETTINGS or name in rows:
            raise ValueError("Unknown or duplicate PC-1 GPU setting.")
        if (row.get("measured_at") != setting or row.get("method") != method
                or _integer(row, "requests", 2) != count
                or _integer(row, "sample_requests", 2) != sample_count
                or _number(row, "confidence") != confidence
                or _number(row, "sample_s", 0) != sample_s):
            raise ValueError("Benchmark setting metadata does not match the run.")
        duration = _interval(row, ("duration_s", "low_s", "high_s"))
        if duration["duration_s"] <= 0:
            raise ValueError("Benchmark duration must be positive at every setting.")
        ratios = _integer(row, "ratio_tasks")
        if (name == setting) != (ratios == 0):
            raise ValueError("Inconsistent benchmark ratio task count.")
        if name == setting and not math.isclose(duration["duration_s"], local["duration_s"], rel_tol=1e-10):
            raise ValueError("Benchmark-setting duration does not match the sampled estimate.")
        wall = _interval(row, ENERGY_INTERVALS["wall"], optional=True)
        marginal = _interval(row, ENERGY_INTERVALS["marginal"], optional=True)
        power_tasks = row.get("power_tasks")
        if wall["energy_wh"] is None:
            if marginal["above_idle_wh"] is not None or power_tasks is not None:
                raise ValueError("Inconsistent unavailable benchmark energy.")
        else:
            power_tasks = _integer(row, "power_tasks", 1)
            above = marginal["above_idle_wh"]
            if above is not None and above > wall["energy_wh"]:
                raise ValueError("Above-idle energy cannot exceed wall energy.")
        power_w, idle_w = row.get("power_w"), row.get("idle_w")
        if wall["energy_wh"] is None:
            if power_w is not None or idle_w is not None:
                raise ValueError("Inconsistent unavailable benchmark power.")
        else:
            power_w = _number(row, "power_w", 0)
            if power_w <= 0 or not math.isclose(power_w * duration["duration_s"] / 3600,
                                                wall["energy_wh"], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("Wall energy does not match benchmark reference power and duration.")
            if marginal["above_idle_wh"] is None:
                if idle_w is not None:
                    raise ValueError("Inconsistent unavailable above-idle energy.")
            else:
                idle_w = _number(row, "idle_w", 0)
                if idle_w > power_w or not math.isclose((power_w - idle_w) * duration["duration_s"] / 3600,
                                                        marginal["above_idle_wh"], rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError("Above-idle energy does not match benchmark reference power and duration.")
        rows[name] = {"setting": BENCHMARK_SETTINGS[name], **duration, **wall, **marginal,
                      "power_w": power_w, "idle_w": idle_w, "ratio_tasks": ratios, "power_tasks": power_tasks}
    if setting not in rows or "full" not in rows:
        raise ValueError("The benchmark and full-speed settings must both be available.")
    if rows["full"]["energy_wh"] is None:
        raise ValueError("Full-speed wall energy is unavailable; the comparison needs a full-speed baseline.")
    unavailable = data.get("unavailable_settings")
    if (not isinstance(unavailable, dict)
            or not set(unavailable) <= BENCHMARK_SETTINGS.keys() - set(rows)
            or not all(isinstance(reason, str) for reason in unavailable.values())):
        raise ValueError("Inconsistent unavailable benchmark settings.")
    # Do not export the input path, server parameters, request IDs or sample records.
    return {
        "benchmark_sha256": hashlib.sha256(raw).hexdigest(),
        "benchmark_task": task, "benchmark_setting": BENCHMARK_SETTINGS[setting],
        "benchmark_source_setting": setting,
        "benchmark_method": method, "request_count": count,
        "benchmark_sample_requests": sample_count, "benchmark_confidence": confidence,
        "benchmark_sample_s": sample_s, "benchmark_elapsed_s": elapsed_s,
        "benchmark_warmup_requests": warmup, "benchmark_capped_in_sample": capped,
        "benchmark_measured_utc": measured_utc,
        "benchmark_rows": [rows[name] for name in BENCHMARK_SETTINGS if name in rows],
        "benchmark_unavailable_settings": [normalized for name, normalized in BENCHMARK_SETTINGS.items() if name not in rows],
        "benchmark_configuration_basis": "user_confirmed_not_verified_by_file",
        "benchmark_overhead_included": False,
        "benchmark_intervals_used_for_scheduling": False,
    }


def selected_rows(rows, energy):
    """Use only settings with an estimate in the requested energy basis."""
    if energy not in ENERGY_COLUMNS:
        raise ValueError("Unknown energy basis.")
    field = ENERGY_COLUMNS[energy]
    usable = [row for row in rows if row[field] is not None]
    if not any(row["setting"] == "full" for row in usable):
        raise ValueError("Full-speed energy is unavailable for this basis. Select wall energy or regenerate the benchmark.")
    return usable


def benchmark_schedule_profile(rows, energy):
    """Use point estimates in seconds and Wh; shared converter returns kWh."""
    return profile_from_rows(pd.DataFrame(selected_rows(rows, energy)), energy)


def benchmark_provenance(benchmark, energy):
    usable = selected_rows(benchmark["benchmark_rows"], energy)
    return {**benchmark, "profile_sha256": profile_fingerprint(usable),
            "benchmark_excluded_settings": [name for name in SETTING_ORDER
                                            if name not in {row["setting"] for row in usable}]}


def benchmark_export(metadata):
    """Flat provenance for CSVs; full validated rows are in the run JSON."""
    keys = ("benchmark_sha256", "benchmark_task", "benchmark_setting", "benchmark_source_setting", "benchmark_method",
            "request_count", "benchmark_sample_requests", "benchmark_confidence",
            "benchmark_sample_s", "benchmark_elapsed_s", "benchmark_measured_utc",
            "benchmark_warmup_requests", "benchmark_capped_in_sample", "profile_sha256",
            "benchmark_configuration_basis", "benchmark_overhead_included",
            "benchmark_intervals_used_for_scheduling")
    return {**{key: metadata[key] for key in keys},
            "benchmark_excluded_settings": ";".join(metadata["benchmark_excluded_settings"])}
