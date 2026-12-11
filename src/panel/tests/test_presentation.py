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
