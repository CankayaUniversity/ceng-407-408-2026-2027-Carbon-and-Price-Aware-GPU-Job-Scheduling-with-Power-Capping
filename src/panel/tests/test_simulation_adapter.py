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


@pytest.mark.parametrize("info", ["naive", "planned"])
def test_decision_context_is_arrival_information_not_hindsight(info):
    from simulation_adapter import decision_context
    market, profile = fixtures()
    # Distinct daily signals make persistence and hindsight distinguishable.
    market["price"] = [1 + i / 24 for i in range(len(market))]
    market["ci_licensed_only"] = [.2 + i / 1000 for i in range(len(market))]
    market["ci_planned"] = [.3 + i / 1000 for i in range(len(market))]
    market["ci"] = .8
    arrival = pd.Timestamp("2026-01-02 18:00", tz="Europe/Istanbul")
    context = decision_context(market, profile, day=arrival.date(), arrival_hour=18,
                               window_hours=14.25, carbon_info=info, plan_publish_hour=23)
    assert len(context) == 15
    assert context.timestamp.iloc[0] == arrival
    assert context.hours_after_arrival.tolist() == list(range(15))
    next_day = context.iloc[6]
    assert next_day.price_at_arrival == pytest.approx(market.loc[next_day.timestamp, "price"])
    assert next_day.price_actual == pytest.approx(next_day.price_at_arrival)
    signal = "ci_planned" if info == "planned" else "ci_licensed_only"
    assert next_day.carbon_at_arrival == pytest.approx(market.loc[next_day.timestamp - pd.Timedelta(days=1), signal])
    assert next_day.carbon_actual == pytest.approx(.8)
    assert context.carbon_at_arrival.ne(context.carbon_actual).all()
