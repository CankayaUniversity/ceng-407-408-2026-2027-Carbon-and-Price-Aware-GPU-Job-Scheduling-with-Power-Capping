"""Can a benchmark at one GPU setting predict a new task's duration at every setting?

Leave-one-task-out replay of the measured LLM task runs: each task in turn is treated as new. The
speed ratios and the run-to-run variation come from the other two tasks only; a sample of k requests is
drawn from the new task's run at the benchmark setting, and the estimate for every setting is
compared with the measured run (same repeat number) at that setting. Incomplete runs (missing or
failed requests) are used for the fits but neither as a sample nor as a target; a task with no runs
at a setting has no fit there and is left out of that setting's ratios and baseline. The methods are
compared on the same estimates: an estimate that one method cannot make (no usable task in the
other tasks' profile) is left out for all of them and counted as unavailable. The energy of every
estimate (duration x the other tasks' mean wall power at the setting) is compared with the wall
energy the plug measured for the run (data/raw/sweeps). Two baselines:

* no_transfer: the benchmark's estimate is used unchanged at every setting;
* profile_only: the other tasks' fits and overheads with the new task's prompt tokens and the
  sample's mean output length, without the sample's timings.

Example (from the repository root):
    python src/job_benchmark/evaluate_transfer.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "job_profiler"))
import job_profiler  # noqa: E402
from estimate import estimate_job  # noqa: E402
from transfer import (_part, energy_estimate, estimate_all_settings, run_to_run_sd, settings_of,  # noqa: E402
                      speed_ratios)

REQUEST_DIR = job_profiler.SHELLY / "data" / "raw" / "requests"
METER_DIR = job_profiler.SHELLY / "data" / "raw" / "sweeps"
OUT_FILE = HERE / "results" / "transfer_accuracy.csv"


def fits_without(groups, tasks, new_task):
    """Hardware fits ({task: {setting: (read, write)}}) and mean overheads ({task: {setting: s}}) of every
    task but `new_task`. A task with no runs at a setting has no fit there; a task whose runs at a
    setting are all incomplete has a fit but no overhead there."""
    known = [task for task in tasks if task != new_task]
    hardware, overhead = {task: {} for task in known}, {task: {} for task in known}
    for setting in job_profiler.CLOCKS:
        rows = {task: [row for run in groups.get((task, setting), []) for row in run["rows"]] for task in known}
        rows = {task: task_rows for task, task_rows in rows.items() if task_rows}
        if not rows:
            continue
        fits = job_profiler.shared_fits(rows)
        for task in rows:
            hardware[task][setting] = tuple(fits[task])
            # Incomplete runs (missing or failed requests) have no wall time, hence no overhead.
            overheads = [run["overhead"] for run in groups[task, setting] if run["overhead"] is not None]
            if overheads:
                overhead[task][setting] = float(np.mean(overheads))
    return hardware, overhead


def meter_readings(groups, meter_dir: Path = METER_DIR) -> dict:
    """{run_id: (mean wall watts, idle watts, seconds)} of every measured run with a plug file,
    read with the job profiler's raw_power()."""
    readings = {}
    for runs in groups.values():
        for run in runs:
            path = Path(meter_dir) / f"run_{run['run_id']}.csv"
            if path.is_file():
                readings[run["run_id"]] = job_profiler.raw_power(path)
    return readings


def power_without(groups, tasks, new_task, readings) -> dict:
    """{task: {setting: (wall_w, idle_w)}} of every task but `new_task`: the mean over its runs with a
    plug file, as in the job profiler's model."""
    power = {}
    for task in tasks:
        if task == new_task:
            continue
        power[task] = {}
        for setting in job_profiler.CLOCKS:
            measured = [readings[run["run_id"]] for run in groups.get((task, setting), []) if run["run_id"] in readings]
            if measured:
                idle = [reading[1] for reading in measured if reading[1] is not None]
                power[task][setting] = (float(np.mean([reading[0] for reading in measured])),
                                        float(np.mean(idle)) if idle else None)
    return power


def complete_runs(groups, task, setting):
    return {run["repeat"]: run for run in groups.get((task, setting), []) if run["wall"] is not None}


def missing_runs(groups, tasks) -> list[tuple]:
    """(task, setting, repeat) of the measured runs that are missing or incomplete."""
    return [(task, setting, repeat) for task in tasks for setting in job_profiler.CLOCKS for repeat in (1, 2, 3)
            if repeat not in complete_runs(groups, task, setting)]


def replay(groups, tasks, k: int, draws: int, seed: int, readings=None) -> pd.DataFrame:
    """One record per method and estimate; `comparison` numbers the estimates, `available` is False
    when the method cannot make that estimate (its error is then NaN). `readings` (meter_readings)
    adds the energy errors; without them, or without a plug file or power, they are NaN."""
    rng = np.random.default_rng(seed)
    records, comparison = [], 0
    readings = readings or {}
    for new_task in tasks:
        hardware, overhead = fits_without(groups, tasks, new_task)
        power = power_without(groups, tasks, new_task, readings)
        hardware = {task: fits for task, fits in hardware.items() if fits}
        run_to_run = run_to_run_sd([task for task in tasks if task != new_task])
        for measured_at in job_profiler.CLOCKS:
            for repeat, run in complete_runs(groups, new_task, measured_at).items():
                rows = np.array([row[1:] for row in run["rows"]], dtype=float)  # prompt, output, prompt_s, output_s
                prompt_all = rows[:, 0]
                targets = {s: complete_runs(groups, new_task, s).get(repeat) for s in job_profiler.CLOCKS}
                # If no other task has a fit at the benchmark setting, the transfer method has no
                # estimate from it (counted as unavailable), while the baselines still have one.
                ratios = (speed_ratios(hardware, prompt_all, measured_at)
                          if measured_at in settings_of(hardware) else {})
                # The profile_only baseline uses the other tasks that have a fit and an overhead at the setting.
                baseline_tasks = {s: [t for t in hardware if s in hardware[t] and s in overhead[t]]
                                  for s in job_profiler.CLOCKS}
                prompt_parts = {s: np.mean([_part(hardware[t][s][0], prompt_all) for t in baseline_tasks[s]])
                                for s in job_profiler.CLOCKS if baseline_tasks[s]}
                for _ in range(draws):
                    pick = rows[rng.choice(len(rows), size=k, replace=False)]
                    sample = pd.DataFrame({"prompt_tokens": pick[:, 0], "output_tokens": pick[:, 1],
                                           "prompt_s": pick[:, 2], "output_s": pick[:, 3],
                                           "wall_s": pick[:, 2] + pick[:, 3] + run["overhead"]})
                    same = estimate_job(sample, prompt_all)
                    mean_output = float(sample.output_tokens.mean())
                    estimates = ({row["setting"]: row for row in estimate_all_settings(
                        sample, prompt_all, measured_at, hardware, run_to_run, ratios=ratios)} if ratios else {})
                    for setting, target in targets.items():
                        if target is None:
                            continue  # no complete run to compare with (see missing_runs)
                        comparison += 1
                        estimate = estimates.get(setting)
                        profile_only = None
                        if baseline_tasks[setting]:
                            profile_only = prompt_parts[setting] + np.mean([
                                len(prompt_all) * (_part(hardware[t][setting][1], [mean_output]) + overhead[t][setting])
                                for t in baseline_tasks[setting]])
                        reading = readings.get(target["run_id"])
                        measured_wh = reading[0] * reading[2] / 3600 if reading else None
                        for method, value, low, high in (
                                ("transfer", *((estimate["duration_s"], estimate["low_s"], estimate["high_s"])
                                               if estimate else (None, np.nan, np.nan))),
                                ("no_transfer", same["duration_s"], same["low_s"], same["high_s"]),
                                ("profile_only", profile_only, np.nan, np.nan)):
                            available = value is not None
                            energy = (energy_estimate(value, low if method == "transfer" else value,
                                                      high if method == "transfer" else value, power, setting)
                                      if available and measured_wh else None)
                            records.append({"task": new_task, "measured_at": measured_at, "setting": setting,
                                            "same_setting": setting == measured_at, "method": method,
                                            "comparison": comparison, "available": available,
                                            "error_pct": 100 * (value / target["wall"] - 1) if available else np.nan,
                                            "covered": available and low - 1e-9 <= target["wall"] <= high + 1e-9,
                                            "energy_error_pct": (100 * (energy["energy_wh"] / measured_wh - 1)
                                                                 if energy else np.nan),
                                            "energy_covered": (energy["energy_low_wh"] - 1e-9 <= measured_wh
                                                               <= energy["energy_high_wh"] + 1e-9
                                                               if energy and method == "transfer" else np.nan)})
    return pd.DataFrame(records)


def summarize(errors: pd.DataFrame) -> pd.DataFrame:
    """Errors at settings other than the benchmark's, on the estimates every method could make.

    `comparisons` counts those shared estimates; `unavailable` counts the estimates this method could
    not make (they are left out for every method). A task with no shared estimate keeps its rows, with
    0 comparisons and no errors, so its unavailable counts stay visible."""
    other = errors[~errors.same_setting]
    shared = other.groupby("comparison").available.transform("all")
    unavailable = (~other.available).groupby([other.task, other.method]).sum()
    table = other[shared].assign(abs_error=other.error_pct.abs()).groupby(["task", "method"]).agg(
        median_abs_error_pct=("abs_error", "median"), p90_abs_error_pct=("abs_error", lambda e: e.quantile(0.9)),
        mean_error_pct=("error_pct", "mean"), interval_coverage_pct=("covered", lambda c: 100 * c.mean()),
        comparisons=("comparison", "size")).reindex(unavailable.index)
    table["comparisons"] = table.comparisons.fillna(0).astype(int)
    table["unavailable"] = unavailable.astype(int)
    table.loc[table.index.get_level_values("method") == "profile_only", "interval_coverage_pct"] = np.nan
    if "energy_error_pct" in other:
        energy = other[shared & other.energy_error_pct.notna()]
        energy_table = energy.assign(abs_energy=energy.energy_error_pct.abs()).groupby(["task", "method"]).agg(
            energy_median_abs_error_pct=("abs_energy", "median"),
            energy_p90_abs_error_pct=("abs_energy", lambda e: e.quantile(0.9)),
            energy_interval_coverage_pct=("energy_covered", lambda c: 100 * c.astype(float).mean()),
            energy_comparisons=("comparison", "size"))
        table = table.join(energy_table)
        table["energy_comparisons"] = table.energy_comparisons.fillna(0).astype(int)
    return table.round(2).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--request-dir", type=Path, default=REQUEST_DIR)
    parser.add_argument("--meter-dir", type=Path, default=METER_DIR, help="plug files (run_<run id>.csv)")
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    args = parser.parse_args()
    groups, _, caps = job_profiler.read_request_csv(args.request_dir)
    errors = replay(groups, sorted(caps), args.sample_size, args.draws, args.seed,
                    readings=meter_readings(groups, args.meter_dir))
    table = summarize(errors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print("Estimates at settings other than the benchmark's; each task treated as new:")
    print(table.to_string(index=False))
    missing = missing_runs(groups, sorted(caps))
    if missing:
        print("\nNot used (missing or incomplete runs, so no sample or target for any method): "
              + ", ".join(f"{task} {setting} r{repeat}" for task, setting, repeat in missing))
    if table.unavailable.any():
        print("Estimates a method could not make are left out for every method ('unavailable' column).")
    by_setting = errors[~errors.same_setting & (errors.method == "transfer")]
    print("\nTransfer, median |error| % by benchmark setting (rows) and target setting (columns):")
    print(by_setting.assign(abs_error=by_setting.error_pct.abs()).pivot_table(
        index="measured_at", columns="setting", values="abs_error", aggfunc="median").round(1).to_string())
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
