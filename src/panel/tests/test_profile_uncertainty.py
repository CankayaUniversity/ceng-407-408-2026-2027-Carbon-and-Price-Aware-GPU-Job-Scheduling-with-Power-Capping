"""Check that error bars follow the selected energy accounting basis."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_analysis import compare_profiles
from profile_sources import PROFILE_SOURCES, add_profile_uncertainty, load_measured_profiles, pareto_mask


@pytest.fixture
def example(tmp_path):
    # PC-2 classification example from the review: the above-idle means are
    # almost equal, but full speed is faster and the SDs are different.
    rows = pd.DataFrame({
        "job": ["llm_classify_480"] * 2,
        "setting": ["lgc_1200", "full"],
        "n_runs": [3, 3], "duration_s": [139.7, 127.3],
        "duration_sd_s": [1.2, .6], "energy_wh": [5.231, 5.144],
        "energy_sd_wh": [.050, .173], "above_idle_wh": [4.205, 4.209],
    })
    runs = pd.DataFrame({"clock": ["1200"] * 3 + ["full"] * 3,
                         "repeat": [1, 2, 3] * 2,
                         "above_idle_wh": [4.175, 4.1879, 4.2526, 4.3925, 4.0396, 4.1945]})
    path = tmp_path / "classify_runs.csv"
    runs.to_csv(path, index=False)
    return rows, runs, path


@pytest.mark.parametrize("energy", ["wall", "marginal"])
def test_error_bounds_and_energy_basis(example, energy):
    rows, runs, path = example
    comparison = compare_profiles(rows, energy)
    result = add_profile_uncertainty(comparison, path, energy)
    expected_sd = [0.041581766837561714, 0.17688810964373308]
    np.testing.assert_allclose(result.above_idle_sd_wh, expected_sd)
    selected = expected_sd if energy == "marginal" else [.050, .173]
    np.testing.assert_allclose(result.selected_energy_sd_wh, selected)
    for field, sd in (("duration_s", "duration_sd_s"), ("selected_energy_wh", "selected_energy_sd_wh")):
        np.testing.assert_allclose(result[f"{field}_lower"], result[field] - result[sd])
        np.testing.assert_allclose(result[f"{field}_upper"], result[field] + result[sd])
    # The Pareto calculation remains explicitly mean-based.
    assert pareto_mask(result).tolist() == pareto_mask(comparison).tolist()
    if energy == "marginal":
        assert pareto_mask(result).tolist() == [True, True]
        assert result.iloc[0].selected_energy_wh_upper > result.iloc[1].selected_energy_wh_lower


@pytest.mark.parametrize("defect", ["duplicate", "missing_run", "wrong_setting", "wrong_mean", "invalid_value", "invalid_sd"])
def test_reject_inconsistent_uncertainty_data(example, defect):
    rows, runs, path = example
    if defect == "duplicate":
        runs = pd.concat([runs, runs.iloc[[0]]])
    elif defect == "missing_run":
        runs = runs.iloc[1:]
    elif defect == "wrong_setting":
        runs.loc[0, "clock"] = "1500"
    elif defect == "wrong_mean":
        runs.loc[0, "above_idle_wh"] += 1
    elif defect == "invalid_value":
        runs.loc[0, "above_idle_wh"] = float("inf")
    else:
        rows.loc[0, "energy_sd_wh"] = -1
    runs.to_csv(path, index=False)
    with pytest.raises(ValueError):
        add_profile_uncertainty(compare_profiles(rows, "marginal"), path, "marginal")


@pytest.mark.parametrize("source_id", list(PROFILE_SOURCES))
@pytest.mark.parametrize("energy", ["wall", "marginal"])
def test_repository_uncertainty_coverage(source_id, energy):
    source = PROFILE_SOURCES[source_id]
    for job, rows in load_measured_profiles(source.path).groupby("job"):
        comparison = compare_profiles(rows, energy)
        result = add_profile_uncertainty(comparison, source.runs_path(job), energy)
        assert len(result) == len(comparison)
        assert np.isfinite(result[["duration_sd_s", "selected_energy_sd_wh", "above_idle_sd_wh"]]).all().all()
        assert (result[["duration_sd_s", "selected_energy_sd_wh", "above_idle_sd_wh"]] >= 0).all().all()
        np.testing.assert_array_equal(result.setting, comparison.setting)
        np.testing.assert_allclose(result.selected_energy_wh, comparison.selected_energy_wh)
