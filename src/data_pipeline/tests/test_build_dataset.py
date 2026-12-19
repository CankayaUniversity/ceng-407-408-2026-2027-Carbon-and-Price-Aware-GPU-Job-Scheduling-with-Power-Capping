import numpy as np
import pandas as pd

import build_dataset
from config import EMISSION_FACTORS, KGUP_TO_RTGEN

HOURS = pd.date_range("2026-09-01", periods=48, freq="h", tz="Europe/Istanbul")


def gen_frame(seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.uniform(0, 5000, (len(HOURS), len(EMISSION_FACTORS))),
                        index=HOURS, columns=list(EMISSION_FACTORS))


def build(gen):
    ul = pd.DataFrame({"toplam": 1000.0}, index=HOURS)
    ptf = pd.DataFrame({"price": 1.0, "priceEur": 1.0}, index=HOURS)
    return build_dataset.build_hourly(ptf, gen, ul, pd.Series(np.nan, index=HOURS), HOURS)


def test_one_empty_fuel_makes_the_hour_nan():
    gen = gen_frame()
    gen.loc[HOURS[3], "naturalGas"] = np.nan
    hourly = build(gen)
    assert hourly.loc[HOURS[3], ["gen_licensed_mwh", "ci", "ci_licensed_only"]].isna().all()
    assert hourly.drop(HOURS[3])[["gen_licensed_mwh", "ci"]].notna().all().all()


def test_complete_data_gives_the_same_result_as_before():
    gen = gen_frame()
    hourly = build(gen)
    emission_t = (gen * pd.Series(EMISSION_FACTORS)).sum(axis=1, min_count=1)
    gen_licensed = gen.sum(axis=1, min_count=1)
    pd.testing.assert_series_equal(hourly["gen_licensed_mwh"], gen_licensed, check_names=False)
    pd.testing.assert_series_equal(hourly["ci"], emission_t / (gen_licensed + 1000.0),
                                   check_names=False)


def test_one_empty_fuel_makes_the_planned_hour_nan():
    rng = np.random.default_rng(0)
    kgup = pd.DataFrame(rng.uniform(0, 5000, (len(HOURS), len(KGUP_TO_RTGEN))),
                        index=HOURS, columns=list(KGUP_TO_RTGEN))
    kgup.loc[HOURS[3], "dogalgaz"] = np.nan
    ci_planned = build_dataset.compute_planned_ci(kgup)
    assert np.isnan(ci_planned[HOURS[3]])
    assert ci_planned.drop(HOURS[3]).notna().all()
