from datetime import date

import pandas as pd
import pytest

from checks import data_end
from raw_store import (call_months, expected_rows, istanbul_today, last_complete_month,
                       months_to_fetch)
from update import retry_wait

TODAY = date(2026, 12, 9)


def periods(*months):
    return [pd.Period(m, freq="M") for m in months]


def full(months):
    """Rows on disk for months that are all complete."""
    return {m: expected_rows(m) for m in months}


def manifest(rows):
    df = pd.DataFrame(rows, columns=["call", "month", "rows"])
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    df["expected_rows"] = [expected_rows(m) for m in df["month"]]
    return df


def test_last_complete_month_is_the_previous_month():
    assert last_complete_month(TODAY) == pd.Period("2026-11", freq="M")
    assert last_complete_month(date(2027, 1, 1)) == pd.Period("2026-12", freq="M")


def test_call_months_start_per_call():
    assert call_months("ptf", TODAY)[0] == pd.Period("2021-01", freq="M")
    assert call_months("kgup-v1", TODAY)[0] == pd.Period("2023-01", freq="M")
    assert call_months("ptf", TODAY)[-1] == pd.Period("2026-11", freq="M")


def test_up_to_date_call_fetches_only_the_revision_window():
    on_disk = full(call_months("ptf", TODAY))
    assert months_to_fetch("ptf", on_disk, TODAY) == periods("2026-09", "2026-10", "2026-11")


def test_missing_months_are_fetched_with_the_revision_window():
    on_disk = full(set(call_months("ren-ul-gen", TODAY)) - set(periods("2022-05", "2026-11")))
    assert months_to_fetch("ren-ul-gen", on_disk, TODAY) == periods(
        "2022-05", "2026-09", "2026-10", "2026-11")


def test_empty_store_and_full_fetch_everything():
    everything = call_months("kgup-v1", TODAY)
    assert months_to_fetch("kgup-v1", {}, TODAY) == everything
    assert months_to_fetch("kgup-v1", full(everything), TODAY, full=True) == everything
    assert len(everything) == 47   # 2023-01 .. 2026-11


def test_incomplete_months_are_fetched_again():
    on_disk = full(call_months("ptf", TODAY))
    on_disk[pd.Period("2023-03", freq="M")] = 100
    assert months_to_fetch("ptf", on_disk, TODAY) == periods(
        "2023-03", "2026-09", "2026-10", "2026-11")


def test_last_complete_month_uses_istanbul_time():
    # 22:30 UTC on 30 November is already 1 December in Istanbul (UTC+3)
    assert istanbul_today(pd.Timestamp("2026-11-30 22:30", tz="UTC")) == date(2026, 12, 1)


def test_expected_rows():
    assert expected_rows(pd.Period("2024-02", freq="M")) == 29 * 24
    assert expected_rows(pd.Period("2026-10", freq="M")) == 31 * 24


def test_data_end_follows_the_slowest_call():
    m = manifest([
        ("ptf", "2026-11", 720), ("rt-gen", "2026-11", 720),
        ("ren-ul-gen", "2026-09", 720), ("ren-ul-gen", "2026-10", 744),
        ("kgup-v1", "2026-11", 720),
    ])
    assert data_end(m) == pd.Period("2026-10", freq="M")


def test_data_end_skips_incomplete_months():
    m = manifest([
        ("ptf", "2026-11", 720), ("rt-gen", "2026-11", 720), ("kgup-v1", "2026-11", 720),
        ("ren-ul-gen", "2026-10", 744), ("ren-ul-gen", "2026-11", 300),
    ])
    assert data_end(m) == pd.Period("2026-10", freq="M")


def test_data_end_requires_every_call():
    with pytest.raises(SystemExit, match="No complete month"):
        data_end(manifest([("ptf", "2026-11", 720)]))


@pytest.mark.parametrize("exc, retry", [
    (Exception("Request failed with status code: 429\n"), True),
    (Exception("Request failed with status code: 503\n"), True),
    (TimeoutError(), True),
    (Exception("Request failed with status code: 400\n"), False),
    (ValueError("bad parameter"), False),
])
def test_retry_wait(exc, retry):
    assert (retry_wait(exc, 1) is not None) == retry
