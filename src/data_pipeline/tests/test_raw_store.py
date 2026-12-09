import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import raw_store
from config import CALLS

SEP = pd.Period("2026-09", freq="M")


@pytest.fixture(autouse=True)
def raw_dir(tmp_path, monkeypatch):
    """Point the raw store at an empty temporary folder."""
    monkeypatch.setattr(raw_store, "RAW_DIR", tmp_path)
    monkeypatch.setattr(raw_store, "MANIFEST_PATH", tmp_path / "MANIFEST.csv")
    return tmp_path


def month_frame(rows, value=1.0):
    return pd.DataFrame({"date": [f"h{i}" for i in range(rows)], "toplam": [value] * rows})


def store(months_by_call):
    """Write a small file for each (call, month) and return the manifest."""
    rows = [raw_store.write_month(call, pd.Period(m, freq="M"), month_frame(3), "t0")
            for call, months in months_by_call.items() for m in months]
    return raw_store.update_manifest(raw_store.read_manifest(), rows)


# shorter downloads do not overwrite

def test_shorter_month_keeps_the_existing_file():
    raw_store.write_month("ptf", SEP, month_frame(720), "t0")
    assert raw_store.save_month("ptf", SEP, month_frame(500, value=2.0), "t1") is None
    kept = pd.read_parquet(raw_store.month_path("ptf", SEP))
    assert len(kept) == 720 and (kept["toplam"] == 1.0).all()


def test_same_or_longer_month_replaces_the_file():
    raw_store.write_month("ptf", SEP, month_frame(700), "t0")
    row = raw_store.save_month("ptf", SEP, month_frame(720, value=2.0), "t1")
    assert row["rows"] == 720 and raw_store.existing_rows("ptf", SEP) == 720


# no silent gaps

def test_fresh_clone_without_raw_files_points_to_hourly_parquet():
    with pytest.raises(SystemExit, match="committed data/processed/hourly.parquet"):
        raw_store.check_complete(raw_store.read_manifest(), SEP)


def test_missing_month_inside_the_range_stops_the_build(monkeypatch):
    monkeypatch.setattr(raw_store, "START", "2026-07")
    monkeypatch.setattr(raw_store, "CALL_START", {})
    manifest = store({call: ["2026-07", "2026-08", "2026-09"] for call in CALLS})
    raw_store.check_complete(manifest, SEP)
    raw_store.month_path("rt-gen", pd.Period("2026-08", freq="M")).unlink()
    with pytest.raises(SystemExit, match=r"rt-gen: 2026-08\n"):
        raw_store.check_complete(manifest, SEP)


def test_month_on_disk_but_not_in_manifest_stops_the_build(monkeypatch):
    monkeypatch.setattr(raw_store, "START", "2026-08")
    monkeypatch.setattr(raw_store, "CALL_START", {})
    manifest = store({call: ["2026-08", "2026-09"] for call in CALLS})
    manifest = manifest[~((manifest["call"] == "ptf") & (manifest["month"] == "2026-09"))]
    with pytest.raises(SystemExit, match=r"ptf: 2026-09"):
        raw_store.check_complete(manifest, SEP)
    raw_store.check_complete(store({call: ["2026-08", "2026-09"] for call in CALLS}), SEP)


# sha256 depends on the data only

def test_refetching_unchanged_data_keeps_sha256():
    first = raw_store.write_month("ptf", SEP, month_frame(720), "2026-12-01T00:00:00+00:00")
    again = raw_store.write_month("ptf", SEP, month_frame(720), "2026-12-09T00:00:00+00:00")
    assert first["sha256"] == again["sha256"]
    assert first["fetched_at"] != again["fetched_at"]
    assert "fetched_at" not in pd.read_parquet(raw_store.month_path("ptf", SEP)).columns


def test_sha256_ignores_int_vs_float_but_not_values():
    as_float = month_frame(24, value=0.0)
    as_int = as_float.astype({"toplam": "int64"})
    assert raw_store.data_sha256(as_float) == raw_store.data_sha256(as_int)
    changed = as_float.copy()
    changed.loc[5, "toplam"] = 0.1
    assert raw_store.data_sha256(changed) != raw_store.data_sha256(as_float)


def test_manifest_is_written_without_leftover_temp_file(raw_dir):
    store({"ptf": ["2026-09"]})
    assert (raw_dir / "MANIFEST.csv").exists()
    assert not list(raw_dir.glob("*.tmp"))
