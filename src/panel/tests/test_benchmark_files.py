import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_files import latest_benchmark
from test_benchmark_profiles import producer_result


def write_result(directory, name, timestamp):
    data = producer_result()
    data["measured_utc"] = timestamp
    path = directory / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_latest_local_result_uses_measured_time_and_skips_invalid(tmp_path):
    newer = write_result(tmp_path, "benchmark_classify_new.json", "2026-12-19T10:00:00Z")
    write_result(tmp_path, "benchmark_summarize_old.json", "2026-12-18T10:00:00Z")
    (tmp_path / "benchmark_latest.json").write_text("not JSON")
    (tmp_path / "unrelated.json").write_text("not JSON")
    name, data, rejected = latest_benchmark(tmp_path)
    assert name == newer.name
    assert data["benchmark_measured_utc"] == "2026-12-19T10:00:00Z"
    assert rejected == 1


def test_missing_or_empty_local_directory(tmp_path):
    assert latest_benchmark(tmp_path) == (None, None, 0)
    assert latest_benchmark(tmp_path / "missing") == (None, None, 0)


def test_oversize_local_result_is_rejected(tmp_path):
    from benchmark_profiles import MAX_UPLOAD_BYTES
    with (tmp_path / "benchmark_large.json").open("wb") as file:
        file.truncate(MAX_UPLOAD_BYTES + 1)
    assert latest_benchmark(tmp_path) == (None, None, 1)
