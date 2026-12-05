import sys
from pathlib import Path
import pandas as pd
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from profile_analysis import compare_profiles


def rows():
    return pd.DataFrame({"job": ["a", "a"], "setting": ["full", "lgc_900"], "duration_s": [100, 150], "energy_wh": [10, 8], "above_idle_wh": [5, 3]})

@pytest.mark.parametrize("mode,saving", [("wall", 20), ("marginal", 40)])
def test_comparison(mode, saving):
    result = compare_profiles(rows(), mode).set_index("setting")
    assert result.loc["full", "energy_saving_pct"] == 0
    assert result.loc["lgc_900", "energy_saving_pct"] == pytest.approx(saving)
    assert result.loc["lgc_900", "runtime_change_pct"] == pytest.approx(50)


def test_missing_baseline():
    with pytest.raises(ValueError):
        compare_profiles(rows().iloc[1:])


def test_zero_baseline():
    data = rows()
    data.loc[0, "above_idle_wh"] = 0
    assert compare_profiles(data).energy_saving_pct.isna().all()


def test_mixed_jobs():
    data = rows()
    data.loc[1, "job"] = "b"
    with pytest.raises(ValueError):
        compare_profiles(data)
