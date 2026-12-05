"""Historical simulation: compare scheduling strategies for one nightly GPU job.

Every day of the evaluation period the same job arrives at a fixed hour and must finish
within a fixed window. Each strategy chooses a start time and a GPU setting from what it
knows at arrival; every decision is then scored with the actual hourly price and carbon
intensity, and the deadline is checked.

Example (from the repository root):
    python src/simulation/simulate.py --job llm_summarize_120 --size 10 --objective combined --carbon-price 5
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from model import (MARKET_FILE, PLAN_PUBLISH_HOUR, PROFILE_FILE, REPO_ROOT, TIMEZONE, View, Job, Objective,
                   Signal, forecast_view, load_market, load_profile, score, to_seconds)
from strategies import STRATEGIES

OUT_DIR = REPO_ROOT / "src" / "simulation" / "results"


def simulate(market: pd.DataFrame, profile: pd.DataFrame, objective: Objective, first_day: str,
             last_day: str, arrival_hour: int = 18, window_hours: float = 14, step_min: float = 15,
             carbon_info: str = "naive", strategies: dict = STRATEGIES,
             plan_publish_hour: int = PLAN_PUBLISH_HOUR, duration_margin: float = 0.0) -> pd.DataFrame:
    """One row per day and strategy: the decision, its actual cost and carbon, and whether it met the deadline.

    Strategies plan with durations `duration_margin` longer than the profile (a safety buffer for an
    uncertain duration); decisions are scored, and deadlines checked, with the profile's durations.
    """
    if duration_margin < 0:
        raise ValueError("duration_margin must not be negative")
    planning_profile = profile.assign(duration_s=profile.duration_s * (1 + duration_margin))
    actual = View(Signal(market.price), Signal(market.ci))
    data_end = market.index[-1] + pd.Timedelta(hours=1)
    step_s = step_min * 60.0
    rows = []
    for day in pd.date_range(first_day, last_day, freq="D", tz=TIMEZONE):
        arrival = day + pd.Timedelta(hours=arrival_hour)
        deadline = arrival + pd.Timedelta(hours=window_hours)
        if deadline > data_end:
            break
        job = Job(arrival, deadline, planning_profile)
        forecast = forecast_view(market, job, carbon_info, plan_publish_hour)
        for name, (strategy, information) in strategies.items():
            start, setting = strategy(job, actual if information == "actual" else forecast, objective, step_s)
            option = profile.loc[setting]
            end = start + pd.Timedelta(seconds=float(option.duration_s))
            cost, carbon = score(to_seconds(start), option.duration_s, option.energy_kwh, actual)
            rows.append({
                "day": day.date(), "strategy": name, "start": start, "end": end, "setting": setting,
                "duration_s": option.duration_s, "energy_kwh": option.energy_kwh,
                "cost_tl": float(cost[0]), "carbon_kg": float(carbon[0]),
                "objective": float(objective.value(cost[0], carbon[0])), "deadline_met": end <= deadline,
            })
    return pd.DataFrame(rows)


def summarize(days: pd.DataFrame, baseline: str = "immediate") -> pd.DataFrame:
    """Totals per strategy and the saving against the baseline strategy (in %)."""
    summary = days.groupby("strategy", sort=False).agg(
        days=("day", "size"), missed=("deadline_met", lambda met: int((~met).sum())),
        energy_kwh=("energy_kwh", "sum"), cost_tl=("cost_tl", "sum"),
        carbon_kg=("carbon_kg", "sum"), objective=("objective", "sum"),
    )
    if baseline in summary.index:
        for column in ["energy_kwh", "cost_tl", "carbon_kg", "objective"]:
            summary[f"{column}_saving_pct"] = 100 * (1 - summary[column] / summary.loc[baseline, column])
    return summary


def run_name(args) -> str:
    """A file name that differs for every combination of parameters."""
    objective = args.objective + (f"{args.carbon_price:g}" if args.objective == "combined" else "")
    plan = f"p{args.plan_publish_hour}" if args.carbon_info == "planned" else ""
    return (f"{args.job}_x{args.size:g}_{args.energy}_{objective}_{args.carbon_info}{plan}"
            f"_a{args.arrival_hour}w{args.window_hours:g}s{args.step_min:g}m{args.duration_margin:g}"
            f"_{args.first_day}_{args.last_day}")


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_params(args) -> dict:
    """Every parameter of the run and the SHA-256 of its input files, saved next to the results."""
    params = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    params["market_sha256"] = file_sha256(args.market)
    params["profile_sha256"] = file_sha256(args.profile)
    return params


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--job", default="llm_summarize_120", help="job name in job_profile.csv")
    parser.add_argument("--size", type=float, default=1.0, help="number of copies of the job in one batch")
    parser.add_argument("--energy", choices=["wall", "marginal"], default="marginal",
                        help="marginal: computer on anyway (energy above idle); wall: computer on only for the job")
    parser.add_argument("--objective", choices=["cost", "carbon", "combined"], default="cost")
    parser.add_argument("--carbon-price", type=float, default=0.0, help="TL per kg CO2 (combined objective)")
    parser.add_argument("--first-day", default="2025-10-01")
    parser.add_argument("--last-day", default="2026-09-30")
    parser.add_argument("--arrival-hour", type=int, default=18)
    parser.add_argument("--window-hours", type=float, default=14, help="deadline = arrival + window")
    parser.add_argument("--step-min", type=float, default=15, help="spacing of candidate start times")
    parser.add_argument("--carbon-info", choices=["naive", "planned", "actual"], default="naive",
                        help="what forecast strategies know about carbon intensity")
    parser.add_argument("--plan-publish-hour", type=int, default=PLAN_PUBLISH_HOUR,
                        help="local hour by which the next day's KGÜP plan is published (carbon info planned)")
    parser.add_argument("--duration-margin", type=float, default=0.0,
                        help="safety buffer: strategies plan with durations this fraction longer (0.1 = 10%%)")
    parser.add_argument("--market", type=Path, default=MARKET_FILE)
    parser.add_argument("--profile", type=Path, default=PROFILE_FILE)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    market = load_market(args.market)
    profile = load_profile(args.job, args.energy, args.size, args.profile)
    objective = Objective(args.objective, args.carbon_price)
    days = simulate(market, profile, objective, args.first_day, args.last_day, args.arrival_hour,
                    args.window_hours, args.step_min, args.carbon_info,
                    plan_publish_hour=args.plan_publish_hour, duration_margin=args.duration_margin)
    summary = summarize(days)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    name = run_name(args)
    days.to_csv(args.out_dir / f"{name}_days.csv", index=False)
    summary.round(4).to_csv(args.out_dir / f"{name}_summary.csv")
    (args.out_dir / f"{name}_params.json").write_text(json.dumps(run_params(args), indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    print(f"Job {args.job} x{args.size:g} ({args.energy} energy), objective {args.objective}"
          f"{f' (carbon price {args.carbon_price:g} TL/kg)' if args.objective == 'combined' else ''}, "
          f"arrival {args.arrival_hour}:00, window {args.window_hours:g} h, carbon info {args.carbon_info}")
    print(f"Full speed: {profile.loc['full', 'duration_s'] / 60:.1f} min, {profile.loc['full', 'energy_kwh']:.4f} kWh\n")
    print(summary.round(2).to_string())
    print(f"\nSaved: {name}_days.csv, _summary.csv, _params.json in {args.out_dir}")


if __name__ == "__main__":
    main()
