"""Data, signals and scoring for the CO2RE historical simulation."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
MARKET_FILE = REPO_ROOT / "data" / "processed" / "hourly.parquet"
PROFILE_FILE = REPO_ROOT / "test" / "shelly-plug-test" / "results" / "job_profile.csv"

TIMEZONE = "Europe/Istanbul"
FULL = "full"
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)

# Which job_profile column is the energy of a job:
# "wall": everything the computer draws while the job runs (the computer is on only for the job);
# "marginal": only what the job adds above idle (the computer is on anyway).
ENERGY_COLUMNS = {"wall": "energy_wh", "marginal": "above_idle_wh"}

# EPİAŞ publishes the day-ahead price (PTF) of the next day at about this local hour.
PRICE_PUBLISH_HOUR = 14


def to_seconds(times) -> np.ndarray:
    """Seconds since 1970-01-01 UTC for timezone-aware timestamps."""
    index = pd.DatetimeIndex(np.atleast_1d(times))
    return np.asarray((index - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1), dtype=float)


def from_seconds(seconds: float) -> pd.Timestamp:
    return pd.Timestamp(seconds, unit="s", tz="UTC").tz_convert(TIMEZONE)


def load_market(path: Path = MARKET_FILE) -> pd.DataFrame:
    """Hourly price (TL/kWh) and carbon intensity (kg CO2/kWh), indexed by the start of each hour."""
    df = pd.read_parquet(path)
    if "timestamp" in df.columns:
        df = df.set_index("timestamp")
    index = pd.DatetimeIndex(df.index)
    index = index.tz_localize(TIMEZONE) if index.tz is None else index.tz_convert(TIMEZONE)
    market = pd.DataFrame(
        {"price": df["ptf_try"].to_numpy() / 1000.0, "ci": df["ci"].to_numpy()}, index=index
    ).sort_index()
    if market.index.has_duplicates:
        raise ValueError("Market data has duplicate hours")
    if market.isna().any().any():
        raise ValueError("Market data has missing values in ptf_try or ci")
    if len(pd.date_range(market.index[0], market.index[-1], freq="h")) != len(market):
        raise ValueError("Market data is not a continuous hourly series")
    return market


def load_profile(job: str, energy: str = "wall", size: float = 1.0, path: Path = PROFILE_FILE) -> pd.DataFrame:
    """Duration (s) and energy (kWh) of one job at every GPU setting, indexed by setting.

    `size` repeats the job: a batch of `size` copies takes `size` times the duration and energy.
    """
    if energy not in ENERGY_COLUMNS:
        raise ValueError(f"energy must be one of {sorted(ENERGY_COLUMNS)}")
    if size <= 0:
        raise ValueError("size must be positive")
    table = pd.read_csv(path)
    rows = table[table.job == job]
    if rows.empty:
        raise ValueError(f"Unknown job {job!r}; known jobs: {', '.join(table.job.unique())}")
    profile = pd.DataFrame(
        {
            "duration_s": rows.duration_s.to_numpy() * size,
            "energy_kwh": rows[ENERGY_COLUMNS[energy]].to_numpy() / 1000.0 * size,
        },
        index=pd.Index(rows.setting.to_numpy(), name="setting"),
    )
    if FULL not in profile.index:
        raise ValueError(f"Job {job!r} has no '{FULL}' setting")
    return profile


class Signal:
    """An hourly, piecewise-constant series that can be averaged over any time interval."""

    def __init__(self, series: pd.Series):
        if series.isna().any():
            raise ValueError("Signal has missing values")
        starts = to_seconds(series.index)
        if np.any(np.diff(starts) != 3600.0):
            raise ValueError("Signal must be a continuous hourly series")
        self.edges = np.append(starts, starts[-1] + 3600.0)
        self.cumulative = np.concatenate([[0.0], np.cumsum(series.to_numpy(dtype=float) * 3600.0)])

    def mean(self, start_s, end_s):
        start_s, end_s = np.asarray(start_s, dtype=float), np.asarray(end_s, dtype=float)
        if np.any(start_s < self.edges[0]) or np.any(end_s > self.edges[-1]):
            raise ValueError("Interval outside the signal")
        if np.any(end_s <= start_s):
            raise ValueError("Interval must have a positive length")
        total = np.interp(end_s, self.edges, self.cumulative) - np.interp(start_s, self.edges, self.cumulative)
        return total / (end_s - start_s)


@dataclass(frozen=True)
class View:
    """Price and carbon intensity as one party sees them: the actual values, or a forecast."""

    price: Signal
    ci: Signal


@dataclass(frozen=True)
class Objective:
    """What a strategy minimises: cost (TL), carbon (kg CO2), or cost + carbon_price × carbon."""

    name: str = "cost"
    carbon_price: float = 0.0  # TL per kg CO2, used by "combined"

    def __post_init__(self):
        if self.name not in ("cost", "carbon", "combined"):
            raise ValueError("objective must be cost, carbon or combined")

    def value(self, cost_tl, carbon_kg):
        if self.name == "cost":
            return cost_tl
        if self.name == "carbon":
            return carbon_kg
        return cost_tl + self.carbon_price * carbon_kg


@dataclass(frozen=True)
class Job:
    """One job: it may start at `arrival` and must end by `deadline`."""

    arrival: pd.Timestamp
    deadline: pd.Timestamp
    options: pd.DataFrame  # index: setting; columns: duration_s, energy_kwh


def score(start_s, duration_s, energy_kwh, view: View):
    """Cost (TL) and carbon (kg) of running a job, with its energy spread evenly over its duration.

    Returns two arrays, one value per start time.
    """
    start_s = np.atleast_1d(np.asarray(start_s, dtype=float))
    end_s = start_s + duration_s
    return energy_kwh * view.price.mean(start_s, end_s), energy_kwh * view.ci.mean(start_s, end_s)


def persistence_forecast(series: pd.Series, start: pd.Timestamp, end: pd.Timestamp,
                         known_until: pd.Timestamp) -> pd.Series:
    """Hourly values for [start, end): actual before `known_until`, else the same hour on the latest known day."""
    hours = pd.date_range(start.floor("h"), end.ceil("h"), freq="h", inclusive="left")
    lag_days = np.where(hours < known_until, 0, (hours - known_until) // DAY + 1)
    values = series.reindex(hours - pd.to_timedelta(lag_days, unit="D")).to_numpy()
    if np.isnan(values).any():
        raise ValueError("Forecast needs data from before the start of the market data")
    return pd.Series(values, index=hours)


def price_known_until(arrival: pd.Timestamp) -> pd.Timestamp:
    """End of the last day whose day-ahead price is published at `arrival`."""
    days_ahead = 2 if arrival.hour >= PRICE_PUBLISH_HOUR else 1
    return arrival.normalize() + days_ahead * DAY


def forecast_view(market: pd.DataFrame, job: Job, carbon_info: str) -> View:
    """What a strategy knows at the job's arrival.

    Price: the published day-ahead price, and a same-hour persistence forecast beyond it.
    Carbon: actual values ("actual", hindsight) or a same-hour persistence forecast ("naive").
    """
    price = persistence_forecast(market.price, job.arrival, job.deadline, price_known_until(job.arrival))
    if carbon_info == "actual":
        ci = market.ci.loc[price.index]
    elif carbon_info == "naive":
        ci = persistence_forecast(market.ci, job.arrival, job.deadline, job.arrival.floor("h"))
    else:
        raise ValueError("carbon_info must be naive or actual")
    return View(Signal(price), Signal(ci))


def candidates(job: Job, view: View, objective: Objective, step_s: float,
               settings=None, starts=None) -> pd.DataFrame:
    """Every feasible (start, setting) pair with its expected cost, carbon and objective value.

    Starts are `arrival + k × step_s`; `settings` and `starts` restrict the search.
    """
    arrival_s, deadline_s = to_seconds(job.arrival)[0], to_seconds(job.deadline)[0]
    frames = []
    for setting, option in job.options.iterrows():
        if settings is not None and setting not in settings:
            continue
        latest_s = deadline_s - option.duration_s
        if latest_s < arrival_s:
            continue
        grid = np.arange(arrival_s, latest_s + 1e-6, step_s) if starts is None else np.asarray(starts, dtype=float)
        grid = grid[(grid >= arrival_s) & (grid <= latest_s + 1e-6)]
        if grid.size == 0:
            continue
        cost, carbon = score(grid, option.duration_s, option.energy_kwh, view)
        frames.append(pd.DataFrame({"start_s": grid, "setting": setting, "cost_tl": cost, "carbon_kg": carbon}))
    if not frames:
        return pd.DataFrame(columns=["start_s", "setting", "cost_tl", "carbon_kg", "objective"])
    table = pd.concat(frames, ignore_index=True)
    table["objective"] = objective.value(table.cost_tl, table.carbon_kg)
    return table
