import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raw_store import (call_months, data_end, expected_rows, last_complete_month,
                       months_to_fetch)
from update import retry_wait

TODAY = date(2026, 12, 9)


def periods(*months):
    return [pd.Period(m, freq="M") for m in months]


def manifest(rows):
    return pd.DataFrame(rows, columns=["call", "month", "rows"])


def test_last_complete_month_is_the_previous_month():
    assert last_complete_month(TODAY) == pd.Period("2026-11", freq="M")
    assert last_complete_month(date(2027, 1, 1)) == pd.Period("2026-12", freq="M")


def test_call_months_start_per_call():
    assert call_months("ptf", TODAY)[0] == pd.Period("2021-01", freq="M")
    assert call_months("kgup-v1", TODAY)[0] == pd.Period("2023-01", freq="M")
    assert call_months("ptf", TODAY)[-1] == pd.Period("2026-11", freq="M")


def test_up_to_date_call_fetches_only_the_revision_window():
    existing = set(call_months("ptf", TODAY))
    assert months_to_fetch("ptf", existing, TODAY) == periods("2026-09", "2026-10", "2026-11")


def test_missing_months_are_fetched_with_the_revision_window():
    existing = set(call_months("ren-ul-gen", TODAY)) - set(periods("2022-05", "2026-11"))
    assert months_to_fetch("ren-ul-gen", existing, TODAY) == periods(
        "2022-05", "2026-09", "2026-10", "2026-11")


def test_empty_store_and_full_fetch_everything():
    everything = call_months("kgup-v1", TODAY)
    assert months_to_fetch("kgup-v1", set(), TODAY) == everything
    assert months_to_fetch("kgup-v1", set(everything), TODAY, full=True) == everything
    assert len(everything) == 47   # 2023-01 .. 2026-11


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


def test_data_end_requires_every_call():
    with pytest.raises(SystemExit, match="no months for"):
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
