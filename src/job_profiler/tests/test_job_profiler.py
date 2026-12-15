import csv
import json
import subprocess
import sys

import pandas as pd
import pytest

from src.job_profiler.job_profiler import REPO, SHELLY, read_request_csv, run_doc_splits, train
from src.simulation.model import load_profile


PROFILER = REPO / "src/job_profiler"
MODEL = PROFILER / "co2re_job_model.json"


def assert_artifact_matches(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key, value in expected.items():
            assert_artifact_matches(actual[key], value)
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for item, value in zip(actual, expected):
            assert_artifact_matches(item, value)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-10)
    else:
        assert actual == expected


def test_training_reproduces_committed_artifacts():
    model, report = train(SHELLY / "data/raw/requests", SHELLY / "data/raw/sweeps", None)

    assert_artifact_matches(model, json.loads(MODEL.read_text(encoding="utf-8")))
    report_path = PROFILER / "co2re_job_validation.json"
    assert_artifact_matches(report, json.loads(report_path.read_text(encoding="utf-8")))


def test_run_validation_is_document_grouped():
    groups, _, _ = read_request_csv(SHELLY / "data/raw/requests")
    for runs in groups.values():
        for held in runs:
            held_rows = {id(row) for row in held["rows"]}
            tested = []
            # run_doc_splits and the timing fits share split_train_rows, so this covers both.
            for _, train_rows, test_rows in run_doc_splits(held, runs):
                assert train_rows and test_rows
                assert not any(id(row) in held_rows for row in train_rows)
                assert not {row[0] for row in train_rows} & {row[0] for row in test_rows}
                tested += test_rows
            assert sorted(tested) == sorted(held["rows"])


def test_validation_reports_mape():
    report = json.loads((PROFILER / "co2re_job_validation.json").read_text(encoding="utf-8"))
    for task in report["validation"].values():
        for metrics in task["documents"].values():
            for name in ("mean_output", "linear_output", "actual_output", "constant_duration"):
                assert metrics[f"{name}_mape_pct"] >= 0
        for metrics in task["runs"].values():
            assert metrics["run_doc_grouped_mape_pct"] >= 0
            assert metrics["run_doc_grouped_energy_mape_pct"] >= 0
            assert metrics["wall_energy_mape_pct"] >= abs(metrics["wall_energy_mean_bias_pct"])


def test_prediction_csv_loads_with_both_simulation_energy_bases(tmp_path):
    output = tmp_path / "profile.csv"
    subprocess.run(
        [sys.executable, str(PROFILER / "job_profiler.py"), "predict", "--model", str(MODEL),
         "--task", "summarize", "--prompt-tokens", "600", "--csv", str(output)],
        check=True,
        capture_output=True,
    )

    wall = load_profile("summarize", energy="wall", path=output)
    marginal = load_profile("summarize", energy="marginal", path=output)
    assert set(wall.index) == {"lgc_900", "lgc_1200", "lgc_1500", "lgc_1800", "lgc_2100", "full"}
    pd.testing.assert_index_equal(wall.index, marginal.index)
    with output.open(newline="", encoding="utf-8") as stream:
        rows = {row["setting"]: row for row in csv.DictReader(stream)}
    for setting, row in rows.items():
        duration_s = float(row["duration_s"])
        wall_kwh = float(row["power_w"]) * duration_s / 3_600_000
        marginal_kwh = (float(row["power_w"]) - float(row["idle_w"])) * duration_s / 3_600_000
        assert row["energy_basis"] == "marginal"
        assert 0 < marginal_kwh < wall_kwh
        assert float(row["energy_kwh"]) == pytest.approx(wall_kwh)
        assert wall.loc[setting].tolist() == pytest.approx([duration_s, wall_kwh])
        assert marginal.loc[setting].tolist() == pytest.approx([duration_s, marginal_kwh])
