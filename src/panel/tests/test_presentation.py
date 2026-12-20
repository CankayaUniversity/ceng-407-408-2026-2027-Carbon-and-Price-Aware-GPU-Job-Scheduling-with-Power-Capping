"""Regression checks for display-only conversions and result summaries."""
from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from presentation import (CARBON_LABELS, JOB_LABELS, best_feasible_strategy,
                          job_label, market_day, savings_phrase)


def test_market_day_uses_local_hours_and_preserves_engine_data():
    index = pd.date_range("2026-01-01 20:00", periods=5, freq="h", tz="UTC")
    market = pd.DataFrame({"price": [1.25, 2.5, 3.5, 4.5, 5.5],
                           "ci": [.4, .5, .6, .7, .8],
                           "ci_licensed_only": [.3, .4, .5, .6, .7],
                           "ci_planned": [np.nan, .3, np.nan, .5, .6]}, index=index)
    original = market.copy(deep=True)
    selected = market_day(market, date(2026, 1, 2))
    assert selected.timestamp.tolist() == list(pd.date_range("2026-01-02", periods=4, freq="h"))
    assert selected.timestamp.dt.tz is None
    np.testing.assert_allclose(selected.ptf_try, [2500, 3500, 4500, 5500])
    np.testing.assert_allclose(selected.ci, [.5, .6, .7, .8])
    assert selected.ci_planned.isna().tolist() == [False, True, False, False]
    assert "price" not in selected.columns
    pd.testing.assert_frame_equal(market, original)


def test_market_day_with_no_observations():
    index = pd.date_range("2026-01-01", periods=2, freq="h", tz="Europe/Istanbul")
    market = pd.DataFrame({"price": [1, 2], "ci": [.4, .5]}, index=index)
    assert market_day(market, date(2026, 1, 2)).empty


@pytest.mark.parametrize("job", list(JOB_LABELS))
def test_measured_job_labels_are_human_readable(job):
    assert job_label(job) != job
    assert "_" not in job_label(job)


def test_carbon_labels_do_not_expose_internal_codes():
    assert set(CARBON_LABELS) == {"naive", "planned"}
    assert "naive" not in CARBON_LABELS["naive"].lower()
    assert "KGÜP" in CARBON_LABELS["planned"]


def test_best_result_excludes_oracle_and_missed_deadlines():
    frame = pd.DataFrame({"strategy": ["oracle", "time_only", "joint", "immediate"],
                          "objective": [1., 2., 3., 4.], "missed": [0, 1, 0, 0]})
    assert best_feasible_strategy(frame).strategy == "joint"
    frame.loc[frame.strategy != "oracle", "missed"] = 1
    assert best_feasible_strategy(frame) is None


@pytest.mark.parametrize("value,expected", [
    (5.0, "5.0% lower energy use"),
    (-2.5, "2.5% higher energy use"),
    (0.0, "energy use: no change at displayed precision"),
    (-0.01, "energy use: no change at displayed precision"),
    (np.nan, "energy use: comparison unavailable"),
])
def test_result_headlines_distinguish_direction_and_missing_baselines(value, expected):
    assert savings_phrase(value, "energy use") == expected


def test_annual_hourly_means_use_local_year_and_available_observations():
    from presentation import annual_hourly_market
    index = pd.to_datetime(["2025-12-31 20:00Z", "2025-12-31 21:00Z",
                            "2026-01-01 21:00Z", "2026-01-01 22:00Z"])
    market = pd.DataFrame({"price": [9., 1., 3., 5.],
                           "ci": [.9, .2, np.nan, .4]}, index=index)
    original = market.copy(deep=True)
    frame = annual_hourly_market(market, 2026).set_index("hour")
    assert frame.loc[0, "price"] == 2000
    assert frame.loc[0, "carbon"] == .2
    assert frame.loc[0, "price_count"] == 2
    assert frame.loc[0, "carbon_count"] == 1
    assert frame.loc[2, "price_count"] == 0
    assert pd.isna(frame.loc[2, "price"])
    pd.testing.assert_frame_equal(market, original)


@pytest.mark.parametrize("metric,values,factor,unit", [
    ("cost", [.02, .04], 100, "kuruş"),
    ("cost", [0, 2], 1, "TRY"),
    ("cost", [-2, .04], 1, "TRY"),
    ("carbon", [.002, .004], 1000, "g CO₂"),
    ("carbon", [.2, 1.], 1, "kg CO₂"),
    ("energy", [.01, .04], 1000, "Wh"),
    ("energy", [1., 2.], 1, "kWh"),
])
def test_result_scale_uses_consistent_display_units(metric, values, factor, unit):
    from presentation import result_scale
    series = pd.Series(values)
    assert result_scale(series, metric) == (factor, unit)
    assert series.tolist() == values


def test_quantity_does_not_hide_nonzero_small_difference():
    from presentation import quantity
    assert float(quantity(.0000001)) > 0
    assert quantity(np.nan) == "N/A"


@pytest.mark.parametrize("value,reference,unit,expected", [
    (15.79, 37.99, "kuruş", ("58.4% lower", "green", "22.2 kuruş less")),
    (120, 100, "s", ("20.0% higher", "red", "20 s more")),
    (0, 100, "Wh", ("100.0% lower", "green", "100 Wh less")),
    (100, 100, "Wh", ("No change", "off", "Same as reference")),
    (1, 0, "TRY", ("1 TRY more", "red", "Percentage unavailable for this comparison.")),
    (-2, -1, "TRY", ("1 TRY less", "green", "Percentage unavailable for this comparison.")),
    (np.nan, 1, "Wh", ("Comparison unavailable", "off", "Comparison unavailable")),
    (np.inf, 1, "Wh", ("Comparison unavailable", "off", "Comparison unavailable")),
])
def test_comparison_change_highlights_gains_and_losses(value, reference, unit, expected):
    from presentation import comparison_change
    assert comparison_change(value, reference, unit) == expected


def test_hourly_carbon_error_pairs_only_finite_values():
    from presentation import hourly_carbon_error
    context = pd.DataFrame({"carbon_at_arrival": [.4, .3, .1, np.inf, np.nan],
                            "carbon_actual": [.5, .1, np.nan, .1, .2]})
    mae, pairs = hourly_carbon_error(context)
    assert mae == pytest.approx(150)
    assert pairs == 2
    assert np.isnan(hourly_carbon_error(context.iloc[2:])[0])
    assert hourly_carbon_error(context.iloc[2:])[1] == 0
    assert hourly_carbon_error(context.iloc[:0])[1] == 0
