"""Thin UI adapter for the team's shared historical simulation engine."""
from __future__ import annotations
import math
import sys
from pathlib import Path
import pandas as pd

# The existing engine uses script-local imports (from model, from strategies).
# Match its CLI/test import convention without changing the shared code.
_SIM_DIR = Path(__file__).resolve().parents[1] / "simulation"
if str(_SIM_DIR) not in sys.path:
    sys.path.insert(0, str(_SIM_DIR))
from model import (ENERGY_COLUMNS, Job, Objective, forecast_view, load_market,
                   load_profile, profile_from_rows, to_seconds, TIMEZONE)
from simulate import simulate, summarize


def run_comparison(market: pd.DataFrame, profile: pd.DataFrame, *, first_day, last_day,
                   arrival_hour=18, window_hours=14, step_min=15, objective="cost",
                   carbon_price=0.0, carbon_info="naive", plan_publish_hour=23,
                   duration_margin=0.0):
    """Validate UI inputs, then delegate all decisions and scoring to the engine."""
    first = pd.Timestamp(first_day).normalize()
    last = pd.Timestamp(last_day).normalize()
    if first > last:
        raise ValueError("Start date must not be after end date")
    if not 0 <= arrival_hour <= 23 or not 0 <= plan_publish_hour <= 23:
        raise ValueError("Hours must be between 0 and 23")
    if not all(math.isfinite(float(x)) for x in (window_hours, step_min, carbon_price, duration_margin)) or window_hours <= 0 or step_min <= 0 or carbon_price < 0 or duration_margin < 0:
        raise ValueError("Invalid simulation parameters")
    if carbon_info not in ("naive", "planned"):
        raise ValueError("Select naive or planned information; oracle is separate")
    if profile.empty or profile.index.has_duplicates or "full" not in profile.index:
        raise ValueError("A unique full-speed profile is required")
    if (profile.duration_s <= 0).any() or (profile.energy_kwh < 0).any() or not profile[["duration_s", "energy_kwh"]].map(math.isfinite).all().all():
        raise ValueError("Invalid measured profile")
    if market.empty:
        raise ValueError("Market data is empty")
    arrival = first.tz_localize(TIMEZONE) + pd.Timedelta(hours=arrival_hour)
    if arrival - pd.Timedelta(days=1) < market.index[0]:
        raise ValueError("Choose a later date to provide the previous-day forecast history")
    final_arrival = last.tz_localize(TIMEZONE) + pd.Timedelta(hours=arrival_hour)
    # The engine scores fallback full-speed runs even if the deadline is missed.
    last_required = final_arrival + pd.Timedelta(seconds=max(window_hours * 3600, float(profile.loc['full', 'duration_s'])))
    if last_required > market.index[-1] + pd.Timedelta(hours=1):
        raise ValueError("Choose an earlier end date or a smaller workload/window; market coverage ends too soon")
    if carbon_info == "planned" and first.date() < pd.Timestamp("2023-01-01").date():
        raise ValueError("KGÜP planned intensity is only available from 2023")
    days = simulate(market, profile, Objective(objective, carbon_price), str(first.date()), str(last.date()),
                    arrival_hour=arrival_hour, window_hours=window_hours, step_min=step_min,
                    carbon_info=carbon_info, plan_publish_hour=plan_publish_hour, duration_margin=duration_margin)
    if days.empty:
        raise ValueError("No simulation days returned")
    summary = summarize(days).replace([float('inf'), -float('inf')], float('nan'))
    return days, summary


def decision_context(market: pd.DataFrame, profile: pd.DataFrame, *, day, arrival_hour,
                     window_hours, carbon_info, plan_publish_hour) -> pd.DataFrame:
    """Reconstruct the engine's arrival-time signals alongside hindsight values.

    Values are hourly; the final hour may only partially overlap the deadline window.
    This is an explanatory view, not an additional scheduler.
    """
    arrival = pd.Timestamp(day).normalize().tz_localize(TIMEZONE) + pd.Timedelta(hours=arrival_hour)
    deadline = arrival + pd.Timedelta(hours=window_hours)
    view = forecast_view(market, Job(arrival, deadline, profile), carbon_info, plan_publish_hour)
    hours = pd.date_range(arrival.floor("h"), deadline.ceil("h"), freq="h", inclusive="left")
    starts = to_seconds(hours)
    actual = market.loc[hours]
    return pd.DataFrame({
        "timestamp": hours,
        "hours_after_arrival": (hours - arrival).total_seconds() / 3600,
        "price_at_arrival": view.price.mean(starts, starts + 3600),
        "price_actual": actual.price.to_numpy(),
        "carbon_at_arrival": view.ci.mean(starts, starts + 3600),
        "carbon_actual": actual.ci.to_numpy(),
    })
