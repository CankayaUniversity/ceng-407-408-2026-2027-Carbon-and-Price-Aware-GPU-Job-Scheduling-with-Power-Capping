"""Integration parity against both measured CSVs checked into the repository."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_sources import PROFILE_SOURCES, load_measured_profiles
from profile_analysis import compare_profiles
from simulation_adapter import load_profile


@pytest.mark.parametrize("source_id", list(PROFILE_SOURCES))
@pytest.mark.parametrize("energy", ["wall", "marginal"])
def test_selected_profile_matches_shared_engine(source_id, energy):
    source = PROFILE_SOURCES[source_id]
    profiles = load_measured_profiles(source.path)
    for job, rows in profiles.groupby("job"):
        measured = compare_profiles(rows, energy).set_index("setting")
        engine = load_profile(job, energy, size=2, path=source.path).reindex(measured.index)
        np.testing.assert_allclose(engine.duration_s, measured.duration_s * 2)
        np.testing.assert_allclose(engine.energy_kwh, measured.selected_energy_wh * 2 / 1000)


def test_workloads_remain_source_specific():
    one = load_measured_profiles(PROFILE_SOURCES["pc-1"].path)
    two = load_measured_profiles(PROFILE_SOURCES["pc-2"].path)
    assert {"llm_classify_480", "llm_summarize_120", "llm_synth_32"} <= (set(one.job) & set(two.job))
    assert set(one.job) == set(pd.read_csv(PROFILE_SOURCES["pc-1"].path).job)
    assert set(two.job) == set(pd.read_csv(PROFILE_SOURCES["pc-2"].path).job)


@pytest.mark.parametrize("source_id", list(PROFILE_SOURCES))
@pytest.mark.parametrize("energy", ["wall", "marginal"])
def test_full_scheduling_uses_selected_measured_source(source_id, energy):
    from simulation_adapter import run_comparison
    source = PROFILE_SOURCES[source_id]
    job = "llm_classify_480"
    profile = load_profile(job, energy, size=2, path=source.path)
    index = pd.date_range("2026-01-01", periods=120, freq="h", tz="Europe/Istanbul")
    market = pd.DataFrame({"price": [1 + i % 24 / 24 for i in range(120)],
                           "ci": .4, "ci_licensed_only": .45, "ci_planned": .35}, index=index)
    days, summary = run_comparison(market, profile, first_day="2026-01-02", last_day="2026-01-03")
    assert len(days) == 12 and len(summary) == 6
    assert days.deadline_met.all()
    assert set(days.setting) <= set(profile.index)
    immediate = days.loc[days.strategy == "immediate"]
    assert immediate.setting.eq("full").all()
    np.testing.assert_allclose(immediate.duration_s, profile.loc["full", "duration_s"])
    np.testing.assert_allclose(immediate.energy_kwh, profile.loc["full", "energy_kwh"])
