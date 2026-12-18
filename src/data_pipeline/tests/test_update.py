from datetime import date

import pandas as pd
import pytest

import build_dataset
import raw_store
import update
from config import CALLS, MAX_ATTEMPTS
from fakes import FakeEptr, month_frame

TODAY = date(2026, 12, 9)   # months 2026-08 .. 2026-11


@pytest.fixture(autouse=True)
def no_sleep(raw_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(update.time, "sleep", lambda s: None)
    monkeypatch.setattr(build_dataset, "HOURLY_PATH", tmp_path / "hourly.parquet")


def run(responses=None):
    eptr = FakeEptr(responses)
    failed, not_saved = update.update(eptr, today=TODAY)
    return eptr, failed, not_saved


def manifest_row(call, month):
    m = raw_store.read_manifest()
    return m[(m["call"] == call) & (m["month"] == pd.Period(month, freq="M"))].iloc[0]


def test_full_run_saves_every_month_and_builds():
    eptr, failed, not_saved = run()
    assert failed == [] and not_saved == []
    assert len(eptr.calls) == 4 * len(CALLS)
    build_dataset.main()
    hourly = pd.read_parquet(build_dataset.HOURLY_PATH)
    assert str(hourly.index.max()) == "2026-11-30 23:00:00+03:00"


def test_partial_month_is_saved_but_not_in_the_table():
    partial = month_frame("ren-ul-gen", "2026-11", rows=100)
    run({("ren-ul-gen", "2026-11"): partial})
    assert manifest_row("ren-ul-gen", "2026-11")["rows"] == 100
    build_dataset.main()
    hourly = pd.read_parquet(build_dataset.HOURLY_PATH)
    assert str(hourly.index.max()) == "2026-10-31 23:00:00+03:00"
    assert hourly["ci"].notna().all()


def test_failed_month_is_reported_and_stops_the_build():
    _, failed, _ = run({("ptf", "2026-08"): ValueError("bad parameter")})
    assert failed == ["ptf 2026-08"]
    assert raw_store.month_path("rt-gen", pd.Period("2026-08", freq="M")).exists()
    assert pd.Period("2026-08", freq="M") not in set(
        raw_store.read_manifest().query("call == 'ptf'")["month"])
    with pytest.raises(SystemExit, match=r"ptf: 2026-08"):
        build_dataset.main()


def test_out_of_retries_is_a_failed_month():
    error = Exception("Request failed with status code: 503\n")
    eptr, failed, _ = run({("ptf", "2026-11"): error})
    assert failed == ["ptf 2026-11"]
    assert eptr.calls.count(("ptf", "2026-11")) == MAX_ATTEMPTS


def test_shorter_or_invalid_download_keeps_the_old_file():
    run()
    before = raw_store.read_manifest()
    bad = {
        ("ptf", "2026-11"): month_frame("ptf", "2026-11", rows=500, value=2.0),
        ("rt-gen", "2026-10"): pd.concat([month_frame("rt-gen", "2026-10")] * 2),
        ("ren-ul-gen", "2026-09"): month_frame("ren-ul-gen", "2026-09").drop(columns="toplam"),
        ("kgup-v1", "2026-11"): month_frame("kgup-v1", "2026-11", rows=0),
    }
    _, failed, not_saved = run(bad)
    assert failed == []
    assert [s.split(":")[0] for s in not_saved] == [
        "ptf 2026-11", "rt-gen 2026-10", "ren-ul-gen 2026-09", "kgup-v1 2026-11"]
    pd.testing.assert_frame_equal(raw_store.read_manifest(), before)


def test_file_without_manifest_row_is_added_to_the_manifest():
    raw_store.save_month("ptf", pd.Period("2026-08", freq="M"), month_frame("ptf", "2026-08"), 0)
    eptr, _, _ = run()
    assert ("ptf", "2026-08") not in eptr.calls   # complete on disk, outside the 3-month window
    assert manifest_row("ptf", "2026-08")["rows"] == 744
    build_dataset.main()


def test_incomplete_month_is_fetched_again():
    run({("ptf", "2026-08"): month_frame("ptf", "2026-08", rows=100)})
    eptr, _, _ = run()
    assert ("ptf", "2026-08") in eptr.calls
    assert manifest_row("ptf", "2026-08")["rows"] == 744
