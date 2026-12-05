import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulation_adapter import run_comparison, Objective, simulate, summarize


def fixtures():
    index = pd.date_range("2026-01-01", periods=120, freq="h", tz="Europe/Istanbul")
    market = pd.DataFrame({"price": [1 + i%24/24 for i in range(120)], "ci": .4, "ci_licensed_only": .45, "ci_planned": .35}, index=index)
    profile = pd.DataFrame({"duration_s": [3600., 5400.], "energy_kwh": [.1, .08]}, index=pd.Index(["full", "lgc_900"], name="setting"))
    return market, profile

@pytest.mark.parametrize("info", ["naive", "planned"])
def test_shared_engine_parity(info):
    market, profile = fixtures()
    args = dict(first_day="2026-01-02", last_day="2026-01-03", carbon_info=info)
    days, summary = run_comparison(market, profile, **args)
    expected = simulate(market, profile, Objective(), **args)
    pd.testing.assert_frame_equal(days, expected)
    pd.testing.assert_frame_equal(summary, summarize(expected))
    assert len(days) == 12 and days.deadline_met.all()
    assert (days.end.dt.date >= days.start.dt.date).all()


def test_infeasible_reported():
    market, profile = fixtures()
    days, summary = run_comparison(market, profile, first_day="2026-01-02", last_day="2026-01-02", window_hours=.5)
    assert not days.deadline_met.any()
    assert summary.missed.eq(1).all()


def test_missing_plan():
    market, profile = fixtures()
    market.loc[:, "ci_planned"] = float('nan')
    with pytest.raises(ValueError):
        run_comparison(market, profile, first_day="2026-01-02", last_day="2026-01-02", carbon_info="planned")


def test_insufficient_coverage():
    market, profile = fixtures()
    with pytest.raises(ValueError):
        run_comparison(market, profile, first_day="2026-01-05", last_day="2026-01-05")
