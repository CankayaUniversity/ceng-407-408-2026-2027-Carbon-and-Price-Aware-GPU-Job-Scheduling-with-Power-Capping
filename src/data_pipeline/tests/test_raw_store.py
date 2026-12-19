import os

import pandas as pd
import pytest

import checks
import raw_store
from config import CALLS
from fakes import month_frame

SEP = pd.Period("2026-09", freq="M")


def save(call, month, df):
    """Save a download the way update.py does, against the rows on disk."""
    return raw_store.save_month(call, month, df, raw_store.disk_rows(call).get(month, 0))


def store(months, calls=CALLS):
    """Save full months for each call."""
    for call in calls:
        for m in months:
            assert save(call, pd.Period(m, freq="M"), month_frame(call, m)) is None


def ptf_values():
    return pd.read_parquet(raw_store.month_path("ptf", SEP))["price"]


# a download only replaces a file if it passes the checks

def test_shorter_download_keeps_the_file(raw_dir):
    store(["2026-09"], ["ptf"])
    reason = save("ptf", SEP, month_frame("ptf", SEP, rows=500, value=2.0))
    assert "fewer than the 720 on disk" in reason
    assert len(ptf_values()) == 720 and (ptf_values() == 1.0).all()


def test_same_length_download_replaces_the_file(raw_dir):
    store(["2026-09"], ["ptf"])
    assert save("ptf", SEP, month_frame("ptf", SEP, value=2.0)) is None
    assert (ptf_values() == 2.0).all()


def test_partial_month_is_saved_when_there_is_no_file(raw_dir):
    assert save("ptf", SEP, month_frame("ptf", SEP, rows=100)) is None
    assert raw_store.disk_rows("ptf") == {SEP: 100}


@pytest.mark.parametrize("change, reason", [
    (lambda df: pd.concat([df, df.tail(1)]), "duplicate hours"),
    (lambda df: pd.concat([df, month_frame("ptf", "2026-10", rows=1)]), "outside the month"),
    (lambda df: df.drop(columns="priceEur"), "missing columns ['priceEur']"),
])
def test_invalid_download_keeps_the_file(raw_dir, change, reason):
    store(["2026-09"], ["ptf"])
    bad = change(month_frame("ptf", SEP, value=2.0))
    assert reason in save("ptf", SEP, bad)
    assert (ptf_values() == 1.0).all()


def test_hour_in_the_next_month_in_istanbul_time_is_outside(raw_dir):
    # 2026-09-30 21:00 UTC is 2026-10-01 00:00 in Istanbul
    df = month_frame("ptf", SEP, rows=1).assign(date="2026-09-30T21:00:00+00:00")
    assert raw_store.problem("ptf", SEP, df, 0) == "hours outside the month"


def test_atomic_write_leaves_no_temp_file_and_keeps_the_old_file_on_error(raw_dir):
    path = raw_dir / "a.txt"
    raw_store.atomic_write(path, lambda tmp: open(tmp, "w").write("old"))

    def fail(tmp):
        open(tmp, "w").write("half")
        raise RuntimeError

    with pytest.raises(RuntimeError):
        raw_store.atomic_write(path, fail)
    assert path.read_text() == "old"
    assert [p.name for p in raw_dir.iterdir()] == ["a.txt"]


# the manifest is rebuilt from disk, and the build checks it

def test_fresh_clone_without_raw_files_points_to_hourly_parquet(raw_dir):
    with pytest.raises(SystemExit, match="committed data/processed/hourly.parquet"):
        checks.check_manifest(raw_store.scan_disk())


def test_file_without_manifest_row_stops_the_build_until_the_manifest_is_rebuilt(raw_dir):
    store(["2026-08"])
    raw_store.write_manifest()
    store(["2026-09"], ["ptf"])
    with pytest.raises(SystemExit, match="ptf 2026-09"):
        checks.check_manifest(raw_store.scan_disk())
    raw_store.write_manifest()
    checks.check_manifest(raw_store.scan_disk())


def test_changed_file_stops_the_build(raw_dir):
    store(["2026-09"])
    raw_store.write_manifest()
    save("ptf", SEP, month_frame("ptf", SEP, value=2.0))
    with pytest.raises(SystemExit, match="ptf 2026-09"):
        checks.check_manifest(raw_store.scan_disk())


def test_missing_month_stops_the_build(raw_dir):
    store(["2026-08", "2026-09"])
    raw_store.month_path("rt-gen", pd.Period("2026-08", freq="M")).unlink()
    with pytest.raises(SystemExit, match=r"rt-gen: 2026-08\n"):
        checks.check_gaps(raw_store.scan_disk(), SEP)


def test_incomplete_older_month_stops_the_build(raw_dir):
    store(["2026-08", "2026-09"])
    aug = pd.Period("2026-08", freq="M")
    raw_store.month_path("rt-gen", aug).unlink()
    save("rt-gen", aug, month_frame("rt-gen", aug, rows=500))
    with pytest.raises(SystemExit, match=r"incomplete[\s\S]*rt-gen: 2026-08 \(500/744 rows\)"
                                         r"[\s\S]*update\.py"):
        checks.check_gaps(raw_store.scan_disk(), SEP)


def test_fetched_at_changes_only_when_the_values_change(raw_dir):
    store(["2026-09"], ["ptf"])
    path = raw_store.month_path("ptf", SEP)
    first = raw_store.write_manifest()["fetched_at"][0]

    save("ptf", SEP, month_frame("ptf", SEP))   # same values again
    os.utime(path, (path.stat().st_mtime + 3600,) * 2)
    assert raw_store.write_manifest()["fetched_at"][0] == first

    save("ptf", SEP, month_frame("ptf", SEP, value=2.0))
    os.utime(path, (path.stat().st_mtime + 7200,) * 2)
    assert raw_store.write_manifest()["fetched_at"][0] != first


def test_sha256_ignores_int_vs_float_but_not_values():
    as_float = month_frame("ptf", SEP, rows=24, value=0.0)
    as_int = as_float.astype({"price": "int64"})
    assert raw_store.data_sha256(as_float) == raw_store.data_sha256(as_int)
    changed = as_float.copy()
    changed.loc[5, "price"] = 0.1
    assert raw_store.data_sha256(changed) != raw_store.data_sha256(as_float)


def test_empty_fuel_value_keeps_the_file(raw_dir):
    store(["2026-09"], ["rt-gen"])
    bad = month_frame("rt-gen", SEP, value=2.0)
    bad.loc[[5, 9], "lignite"] = None
    assert save("rt-gen", SEP, bad) == "empty values in lignite (2 cells, first 2026-09-01 05:00)"
    assert (pd.read_parquet(raw_store.month_path("rt-gen", SEP))["lignite"] == 1.0).all()


def test_empty_kgup_fuel_value_keeps_the_file(raw_dir):
    store(["2026-09"], ["kgup-v1"])
    bad = month_frame("kgup-v1", SEP, value=2.0)
    bad.loc[30, "dogalgaz"] = None
    assert save("kgup-v1", SEP, bad) == "empty values in dogalgaz (1 cells, first 2026-09-02 06:00)"
    assert (pd.read_parquet(raw_store.month_path("kgup-v1", SEP))["dogalgaz"] == 1.0).all()


@pytest.mark.parametrize("column", ["total", "importExport"])
def test_empty_total_or_import_export_is_saved(raw_dir, column):
    df = month_frame("rt-gen", SEP)
    df.loc[30, column] = None
    assert save("rt-gen", SEP, df) is None
    assert pd.read_parquet(raw_store.month_path("rt-gen", SEP))[column].isna().sum() == 1
