"""Can a benchmark at one GPU setting predict a new task's duration at every setting?

Leave-one-task-out replay of the measured LLM task runs: each task in turn is treated as new. The
speed ratios and the run-to-run variation come from the other two tasks only; a sample of k requests is
drawn from the new task's run at the benchmark setting, and the estimate for every setting is
compared with the measured run (same repeat number) at that setting. Incomplete runs (missing or
failed requests) are used for the fits but neither as a sample nor as a target. Two baselines:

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
from transfer import _part, estimate_all_settings, run_to_run_sd, speed_ratios  # noqa: E402

REQUEST_DIR = job_profiler.SHELLY / "data" / "raw" / "requests"
OUT_FILE = HERE / "results" / "transfer_accuracy.csv"


def fits_without(groups, tasks, new_task):
    """Hardware fits ({task: {setting: (read, write)}}) and mean overheads of every task but `new_task`."""
    known = [task for task in tasks if task != new_task]
    hardware, overhead = {task: {} for task in known}, {task: {} for task in known}
    for setting in job_profiler.CLOCKS:
        fits = job_profiler.shared_fits({task: [row for run in groups[task, setting] for row in run["rows"]]
                                         for task in known})
        for task in known:
            hardware[task][setting] = tuple(fits[task])
            # Incomplete runs (missing or failed requests) have no wall time, hence no overhead.
            overheads = [run["overhead"] for run in groups[task, setting] if run["overhead"] is not None]
            overhead[task][setting] = float(np.mean(overheads)) if overheads else float("nan")
    return hardware, overhead


def complete_runs(groups, task, setting):
    return {run["repeat"]: run for run in groups[task, setting] if run["wall"] is not None}


def replay(groups, tasks, k: int, draws: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for new_task in tasks:
        hardware, overhead = fits_without(groups, tasks, new_task)
        run_to_run = run_to_run_sd([task for task in tasks if task != new_task])
        for measured_at in job_profiler.CLOCKS:
            for repeat, run in complete_runs(groups, new_task, measured_at).items():
                rows = np.array([row[1:] for row in run["rows"]], dtype=float)  # prompt, output, prompt_s, output_s
                prompt_all = rows[:, 0]
                targets = {s: complete_runs(groups, new_task, s).get(repeat) for s in job_profiler.CLOCKS}
                ratios = speed_ratios(hardware, prompt_all, measured_at)  # depends on the job, not the sample
                prompt_parts = {s: np.mean([_part(hardware[t][s][0], prompt_all) for t in hardware])
                                for s in job_profiler.CLOCKS}
                for _ in range(draws):
                    pick = rows[rng.choice(len(rows), size=k, replace=False)]
                    sample = pd.DataFrame({"prompt_tokens": pick[:, 0], "output_tokens": pick[:, 1],
                                           "prompt_s": pick[:, 2], "output_s": pick[:, 3],
                                           "wall_s": pick[:, 2] + pick[:, 3] + run["overhead"]})
                    same = estimate_job(sample, prompt_all)
                    mean_output = float(sample.output_tokens.mean())
                    for estimate in estimate_all_settings(sample, prompt_all, measured_at, hardware, run_to_run,
                                                          ratios=ratios):
                        target = targets[estimate["setting"]]
                        if target is None:
                            continue
                        setting = estimate["setting"]
                        profile_only = prompt_parts[setting] + np.mean([
                            len(prompt_all) * (_part(hardware[t][setting][1], [mean_output]) + overhead[t][setting])
                            for t in hardware])
                        for method, value, low, high in (
                                ("transfer", estimate["duration_s"], estimate["low_s"], estimate["high_s"]),
                                ("no_transfer", same["duration_s"], same["low_s"], same["high_s"]),
                                ("profile_only", profile_only, np.nan, np.nan)):
                            records.append({"task": new_task, "measured_at": measured_at, "setting": setting,
                                            "same_setting": setting == measured_at, "method": method,
                                            "error_pct": 100 * (value / target["wall"] - 1),
                                            "covered": low - 1e-9 <= target["wall"] <= high + 1e-9})
    return pd.DataFrame(records)


def summarize(errors: pd.DataFrame) -> pd.DataFrame:
    other = errors[~errors.same_setting]
    table = other.assign(abs_error=other.error_pct.abs()).groupby(["task", "method"]).agg(
        median_abs_error_pct=("abs_error", "median"), p90_abs_error_pct=("abs_error", lambda e: e.quantile(0.9)),
        mean_error_pct=("error_pct", "mean"), interval_coverage_pct=("covered", lambda c: 100 * c.mean()))
    table.loc[table.index.get_level_values("method") == "profile_only", "interval_coverage_pct"] = np.nan
    return table.round(2).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--request-dir", type=Path, default=REQUEST_DIR)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    args = parser.parse_args()
    groups, _, caps = job_profiler.read_request_csv(args.request_dir)
    errors = replay(groups, sorted(caps), args.sample_size, args.draws, args.seed)
    table = summarize(errors)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print("Estimates at settings other than the benchmark's; each task treated as new:")
    print(table.to_string(index=False))
    by_setting = errors[~errors.same_setting & (errors.method == "transfer")]
    print("\nTransfer, median |error| % by benchmark setting (rows) and target setting (columns):")
    print(by_setting.assign(abs_error=by_setting.error_pct.abs()).pivot_table(
        index="measured_at", columns="setting", values="abs_error", aggfunc="median").round(1).to_string())
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
