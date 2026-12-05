import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model import (FULL, Job, Objective, Signal, View, candidates, forecast_view, load_profile,
                   persistence_forecast, planned_forecast, price_known_until, score, to_seconds)
from simulate import simulate, summarize
from strategies import STRATEGIES

TZ = "Europe/Istanbul"


def hourly(values, start="2026-01-01 00:00"):
    index = pd.date_range(start, periods=len(values), freq="h", tz=TZ)
    return pd.Series(np.asarray(values, dtype=float), index=index)


def market(days=5, seed=0):
    rng = np.random.default_rng(seed)
    n = days * 24
    ci = rng.uniform(0.2, 0.6, n)
    return pd.DataFrame({"price": rng.uniform(1, 4, n), "ci": ci, "ci_licensed_only": ci * 1.2,
                         "ci_planned": ci * 0.9},
                        index=pd.date_range("2026-01-01", periods=n, freq="h", tz=TZ))


PROFILE = pd.DataFrame({"duration_s": [5400.0, 3600.0], "energy_kwh": [0.08, 0.10]},
                       index=pd.Index(["lgc_1200", FULL], name="setting"))


def test_signal_mean_within_and_across_hours():
    signal = Signal(hourly([10, 20, 30]))
    t0 = to_seconds(pd.Timestamp("2026-01-01 00:00", tz=TZ))[0]
    assert signal.mean(t0, t0 + 1800) == pytest.approx(10)
    assert signal.mean(t0 + 1800, t0 + 5400) == pytest.approx(15)
    assert signal.mean(t0, t0 + 3 * 3600) == pytest.approx(20)
    with pytest.raises(ValueError):
        signal.mean(t0, t0 + 4 * 3600)


def test_score_spreads_energy_evenly():
    view = View(Signal(hourly([1.0, 3.0])), Signal(hourly([0.5, 0.1])))
    t0 = to_seconds(pd.Timestamp("2026-01-01 00:30", tz=TZ))[0]
    cost, carbon = score(t0, 3600.0, 2.0, view)
    assert cost[0] == pytest.approx(2.0 * 2.0)
    assert carbon[0] == pytest.approx(2.0 * 0.3)


def test_persistence_forecast_uses_latest_known_day():
    series = hourly(np.arange(72))
    start = pd.Timestamp("2026-01-02 22:00", tz=TZ)
    forecast = persistence_forecast(series, start, start + pd.Timedelta(hours=4),
                                    known_until=pd.Timestamp("2026-01-03 00:00", tz=TZ))
    # 22:00 and 23:00 are known; 00:00 and 01:00 of 3 Jan repeat 2 Jan
    assert forecast.tolist() == [46, 47, 24, 25]


def test_price_publication():
    assert price_known_until(pd.Timestamp("2026-01-02 18:00", tz=TZ)) == pd.Timestamp("2026-01-04", tz=TZ)
    assert price_known_until(pd.Timestamp("2026-01-02 10:00", tz=TZ)) == pd.Timestamp("2026-01-03", tz=TZ)


def test_candidates_respect_the_deadline():
    m = market()
    view = View(Signal(m.price), Signal(m.ci))
    arrival = pd.Timestamp("2026-01-02 18:00", tz=TZ)
    job = Job(arrival, arrival + pd.Timedelta(hours=3), PROFILE)
    table = candidates(job, view, Objective(), 900.0)
    ends = table.start_s + PROFILE.loc[table.setting, "duration_s"].to_numpy()
    assert (ends <= to_seconds(job.deadline)[0] + 1e-6).all()
    assert set(table.setting) == {"lgc_1200", FULL}


@pytest.mark.parametrize("objective", [Objective("cost"), Objective("carbon"), Objective("combined", 5.0)])
def test_strategies_meet_deadlines_and_oracle_is_best(objective):
    days = simulate(market(), PROFILE, objective, "2026-01-02", "2026-01-04", window_hours=6)
    assert days.deadline_met.all()
    per_day = days.pivot(index="day", columns="strategy", values="objective")
    assert (per_day["oracle"].to_numpy()[:, None] <= per_day.to_numpy() + 1e-12).all()


def test_actual_information_makes_joint_equal_oracle():
    days = simulate(market(), PROFILE, Objective("carbon"), "2026-01-02", "2026-01-04",
                    window_hours=6, carbon_info="actual")
    per_day = days.pivot(index="day", columns="strategy", values="objective")
    assert per_day["joint"].to_numpy() == pytest.approx(per_day["oracle"].to_numpy())


def test_job_that_cannot_fit_is_reported_as_missed():
    days = simulate(market(), PROFILE, Objective(), "2026-01-02", "2026-01-02", window_hours=0.5)
    assert not days.deadline_met.any()
    assert summarize(days).missed.eq(1).all()


def test_load_profile_scales_and_selects_energy(tmp_path):
    path = tmp_path / "job_profile.csv"
    pd.DataFrame({"job": ["a", "a"], "setting": ["lgc_900", FULL], "duration_s": [100.0, 80.0],
                  "energy_wh": [2.0, 3.0], "above_idle_wh": [1.0, 2.0]}).to_csv(path, index=False)
    wall = load_profile("a", "wall", 10, path)
    marginal = load_profile("a", "marginal", 1, path)
    assert wall.loc[FULL].tolist() == pytest.approx([800.0, 0.03])
    assert marginal.loc["lgc_900", "energy_kwh"] == pytest.approx(0.001)
    with pytest.raises(ValueError):
        load_profile("b", "wall", 1, path)


def test_every_registered_strategy_returns_a_known_setting():
    m = market()
    arrival = pd.Timestamp("2026-01-02 18:00", tz=TZ)
    job = Job(arrival, arrival + pd.Timedelta(hours=6), PROFILE)
    view = forecast_view(m, job, "naive")
    for strategy, _ in STRATEGIES.values():
        start, setting = strategy(job, view, Objective(), 900.0)
        assert setting in PROFILE.index and start >= arrival


def test_planned_forecast_uses_published_plans_only():
    m = market(days=4)
    m["ci_planned"] = np.arange(len(m), dtype=float)
    start = pd.Timestamp("2026-01-02 18:00", tz=TZ)
    end = start + pd.Timedelta(hours=14)
    # at 18:00 the plan of 2 Jan is published, the plan of 3 Jan (out at 23:00) is not:
    # its hours repeat the same hours of 2 Jan
    early = planned_forecast(m, start, end, arrival=start, publish_hour=23)
    assert early["2026-01-02 18:00"] == m.ci_planned["2026-01-02 18:00"]
    assert early["2026-01-03 03:00"] == m.ci_planned["2026-01-02 03:00"]
    # at 23:30 the plan of 3 Jan is out
    late = planned_forecast(m, start, end, arrival=pd.Timestamp("2026-01-02 23:30", tz=TZ), publish_hour=23)
    assert late["2026-01-03 03:00"] == m.ci_planned["2026-01-03 03:00"]


def test_missing_plan_raises_instead_of_falling_back():
    m = market(days=4)
    m.loc["2026-01-02 20:00":"2026-01-02 20:59", "ci_planned"] = np.nan
    start = pd.Timestamp("2026-01-02 18:00", tz=TZ)
    with pytest.raises(ValueError):
        planned_forecast(m, start, start + pd.Timedelta(hours=6), arrival=start, publish_hour=23)


def test_naive_forecast_does_not_use_actual_carbon_intensity():
    m = market()
    arrival = pd.Timestamp("2026-01-03 18:00", tz=TZ)
    job = Job(arrival, arrival + pd.Timedelta(hours=6), PROFILE)
    m_changed = m.copy()
    m_changed["ci"] = 99.0  # the actual values must not change what a forecast strategy sees
    t0 = to_seconds(arrival)[0]
    assert forecast_view(m, job, "naive").ci.mean(t0, t0 + 3600) == \
        forecast_view(m_changed, job, "naive").ci.mean(t0, t0 + 3600)
    assert forecast_view(m, job, "planned").ci.mean(t0, t0 + 3600) == \
        forecast_view(m_changed, job, "planned").ci.mean(t0, t0 + 3600)


def test_planned_information_runs_in_the_simulation():
    days = simulate(market(), PROFILE, Objective("carbon"), "2026-01-02", "2026-01-03", window_hours=6,
                    carbon_info="planned")
    assert days.deadline_met.all() and len(days) == 2 * len(STRATEGIES)


def test_duration_margin_keeps_a_buffer_before_the_deadline():
    days = simulate(market(), PROFILE, Objective("cost"), "2026-01-02", "2026-01-04", window_hours=3,
                    duration_margin=0.2)
    planned_end = days.start + pd.to_timedelta(days.duration_s * 1.2, unit="s")
    deadline = pd.to_datetime(days.day.astype(str)).dt.tz_localize(TZ) + pd.Timedelta(hours=21)
    scheduled = days.strategy.isin(["time_only", "clock_only", "joint", "oracle"])
    assert (planned_end[scheduled] <= deadline[scheduled]).all()
    with pytest.raises(ValueError):
        simulate(market(), PROFILE, Objective(), "2026-01-02", "2026-01-02", duration_margin=-0.1)
