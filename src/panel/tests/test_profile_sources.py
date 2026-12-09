"""Deterministic checks for the measured configuration selector."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_sources import (
    PROFILE_SOURCES, file_version, load_measured_profiles,
    pareto_mask,
)
from profile_analysis import compare_profiles


def profile_table(factor=1):
    return pd.DataFrame({
        "job": ["llm_classify_480"] * 3,
        "setting": ["full", "lgc_900", "lgc_1200"],
        "duration_s": [100 * factor, 130 * factor, 140 * factor],
        "energy_wh": [10 * factor, 8 * factor, 9 * factor],
        "above_idle_wh": [8 * factor, 5 * factor, 6 * factor],
        "energy_kwh": [.010 * factor, .008 * factor, .009 * factor],
    })


def test_sources_have_distinct_paths_and_model_metadata():
    pc1, pc2 = PROFILE_SOURCES.values()
    assert pc1.path != pc2.path
    assert pc1.metadata("llm_classify_480")["llm_model"] == "Qwen3.5-9B Q4_K_M"
    assert pc2.metadata("llm_classify_480")["llm_model"] == "Qwen3.5-4B Q4_K_M"
    assert pc1.metadata("matmul_1990")["llm_model"] is None
    assert pc2.metadata("llm_classify_480")["profile_file"].endswith("job_profile_pc-2.csv")


def test_distinct_files_and_configuration_baselines(tmp_path):
    a, b = tmp_path / "pc1.csv", tmp_path / "pc2.csv"
    profile_table().to_csv(a, index=False)
    profile_table(2).to_csv(b, index=False)
    first, second = load_measured_profiles(a), load_measured_profiles(b)
    assert first.loc[first.setting == "full", "duration_s"].item() == 100
    assert second.loc[second.setting == "full", "duration_s"].item() == 200
    one = compare_profiles(first, "marginal").set_index("setting")
    two = compare_profiles(second, "marginal").set_index("setting")
    assert one.loc["full", "selected_energy_wh"] == 8
    assert two.loc["full", "selected_energy_wh"] == 16
    assert one.loc["lgc_900", "energy_saving_pct"] == pytest.approx(37.5)
    assert two.loc["lgc_900", "energy_saving_pct"] == pytest.approx(37.5)
    assert one.loc["lgc_900", "runtime_change_pct"] == pytest.approx(30)


@pytest.mark.parametrize("defect", ["duplicate", "missing_full", "missing_marginal", "negative", "invalid_duration"])
def test_reject_invalid_configuration(tmp_path, defect):
    table = profile_table()
    if defect == "duplicate":
        table = pd.concat([table, table.iloc[[0]]], ignore_index=True)
    elif defect == "missing_full":
        table = table.iloc[1:]
    elif defect == "missing_marginal":
        table = table.drop(columns="above_idle_wh")
    elif defect == "negative":
        table.loc[0, "above_idle_wh"] = -1
    else:
        table.loc[0, "duration_s"] = 0
    path = tmp_path / "invalid.csv"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError):
        load_measured_profiles(path)


def test_pareto_tradeoff_and_ties():
    comparison = compare_profiles(profile_table(), "marginal")
    mask = pareto_mask(comparison)
    assert comparison.loc[mask, "setting"].tolist() == ["full", "lgc_900"]
    tied = pd.DataFrame({"duration_s": [1, 1, 1, 2, 3], "selected_energy_wh": [5, 5, 6, 4, 4]})
    assert pareto_mask(tied).tolist() == [True, True, False, True, False]


def test_file_version_changes_with_file_size(tmp_path):
    path = tmp_path / "profile.csv"
    path.write_text("a")
    before = file_version(path)
    path.write_text("abcd")
    assert before != file_version(path)


def test_run_identifier_distinguishes_sources_and_parameters():
    from profile_sources import run_identifier
    metadata = {"profile_source_id": "pc-1", "job": "llm_classify_480",
                "size": 1, "profile_sha256": "abc", "market_sha256": "def"}
    baseline = run_identifier(metadata)
    assert baseline == run_identifier(dict(reversed(list(metadata.items()))))
    assert baseline != run_identifier(dict(metadata, profile_source_id="pc-2"))
    assert baseline != run_identifier(dict(metadata, size=2))
    assert baseline != run_identifier(dict(metadata, profile_sha256="ghi"))
