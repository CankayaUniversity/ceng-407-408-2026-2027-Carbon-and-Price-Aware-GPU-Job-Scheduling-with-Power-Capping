"""How well does a short benchmark of k random requests predict a whole job's duration?

Replays the measured LLM task runs: for every run, draws k random requests many times, estimates the
run's wall time from the sample alone and compares it with the measured wall time. No GPU needed.

Example (from the repository root):
    python src/job_benchmark/evaluate_sampling.py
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

REQUEST_DIR = job_profiler.SHELLY / "data" / "raw" / "requests"
OUT_FILE = HERE / "results" / "sampling_accuracy.csv"


def load_runs(request_dir: Path = REQUEST_DIR) -> list[dict]:
    """One dict per complete measured run (read with the job profiler's reader), in the run table's order."""
    groups, _, _ = job_profiler.read_request_csv(request_dir)
    runs = {run["run_id"]: (task, clock, run) for (task, clock), group in groups.items()
            for run in group if run["wall"] is not None}  # incomplete runs have no wall time
    # Keep the order of llm_request_runs.csv, so the random samples do not depend on the reader.
    order = pd.read_csv(request_dir / "llm_request_runs.csv", usecols=["run_id"]).run_id
    out = []
    for run_id in order:
        if run_id not in runs:
            continue
        task, clock, run = runs.pop(run_id)
        rows = np.array([row[1:] for row in run["rows"]], dtype=float)  # prompt, output, prompt_s, output_s
        out.append({"task": task, "clock": clock, "run_id": run_id,
                    "prompt_tokens": rows[:, 0], "output_tokens": rows[:, 1],
                    "prompt_s": rows[:, 2], "output_s": rows[:, 3],
                    "overhead_s": run["overhead"], "wall_s": run["wall"]})
    return out


def replay(runs: list[dict], sizes, draws: int, seed: int) -> pd.DataFrame:
    """Error of the estimate (in % of the measured wall time) for every run, sample size and draw."""
    rng = np.random.default_rng(seed)
    records = []
    for run in runs:
        n = len(run["prompt_tokens"])
        for k in sizes:
            if k >= n:
                continue
            for _ in range(draws):
                pick = rng.choice(n, size=k, replace=False)
                sample = pd.DataFrame({
                    "prompt_tokens": run["prompt_tokens"][pick], "output_tokens": run["output_tokens"][pick],
                    "prompt_s": run["prompt_s"][pick], "output_s": run["output_s"][pick],
                    # The sample runs in the same session just before the job, so it sees the job's
                    # per-request overhead; the logs have no per-request wall time to add its noise.
                    "wall_s": run["prompt_s"][pick] + run["output_s"][pick] + run["overhead_s"],
                })
                for method in ("mean", "tokens"):
                    result = estimate_job(sample, run["prompt_tokens"], method=method)
                    records.append({
                        "task": run["task"], "clock": run["clock"], "run_id": run["run_id"], "k": k,
                        "method": method, "error_pct": 100 * (result["duration_s"] / run["wall_s"] - 1),
                        "covered": result["low_s"] - 1e-9 <= run["wall_s"] <= result["high_s"] + 1e-9,
                    })
    return pd.DataFrame(records)


def summarize(errors: pd.DataFrame) -> pd.DataFrame:
    table = errors.assign(abs_error=errors.error_pct.abs()).groupby(["task", "method", "k"]).agg(
        runs=("run_id", "nunique"), median_abs_error_pct=("abs_error", "median"),
        p90_abs_error_pct=("abs_error", lambda e: e.quantile(0.9)),
        mean_error_pct=("error_pct", "mean"), interval_coverage_pct=("covered", lambda c: 100 * c.mean()))
    return table.round(2).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--request-dir", type=Path, default=REQUEST_DIR)
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 40, 80])
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=OUT_FILE)
    args = parser.parse_args()
    table = summarize(replay(load_runs(args.request_dir), args.sizes, args.draws, args.seed))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
