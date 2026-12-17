"""Check calibration provenance and inclusive measured prompt boundaries."""
import csv
import hashlib
from pathlib import Path
from statistics import median
import sys

import pytest

PANEL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANEL))
from calibration import (CALIBRATION_SOURCE, CALIBRATION_SOURCE_SHA256, MEASURED_INPUTS,
                         CALIBRATION_RUNS_SOURCE, CALIBRATION_RUNS_SHA256, MEASURED_BATCH_SIZES,
                         calibration_metadata, calibration_export, default_prompt, validate_calibration)
from estimated_profiles import read_model, max_input_tokens


def test_calibration_matches_committed_measured_requests():
    raw = (PANEL.parents[1] / CALIBRATION_SOURCE).read_text(encoding="utf-8-sig")
    assert hashlib.sha256(raw.encode()).hexdigest() == CALIBRATION_SOURCE_SHA256
    values = {task: [] for task in MEASURED_INPUTS}
    for row in csv.DictReader(raw.splitlines()):
        if row["role"] == "measured":
            values[row["task"]].append(int(row["prompt_tokens"]))
    assert {task: (min(v), max(v), int(median(v) + .5), len(v))
            for task, v in values.items()} == MEASURED_INPUTS
    model, _ = read_model()
    validate_calibration(model)
    for task, (low, high, default, _) in MEASURED_INPUTS.items():
        assert 1 <= low <= default <= high <= max_input_tokens(model, task)


@pytest.mark.parametrize("task", ["classify", "summarize", "synth"])
def test_measured_range_boundaries_and_export(task):
    low, high, _, count = MEASURED_INPUTS[task]
    for value, outside in ((low - 1, True), (low, False), (default_prompt(task), False),
                           (high, False), (high + 1, True)):
        metadata = calibration_metadata(task, value, MEASURED_BATCH_SIZES[task])
        assert metadata["prompt_outside_measured_range"] is outside
        assert metadata["measured_prompt_min"] == low
        assert metadata["measured_prompt_max"] == high
        assert metadata["calibration_requests"] == count
        assert metadata["batch_size_differs_from_measurement"] is False
        assert calibration_export(metadata) == metadata


def test_batch_sizes_match_committed_measured_runs():
    raw = (PANEL.parents[1] / CALIBRATION_RUNS_SOURCE).read_text(encoding="utf-8-sig")
    assert hashlib.sha256(raw.encode()).hexdigest() == CALIBRATION_RUNS_SHA256
    groups = {task: [] for task in MEASURED_BATCH_SIZES}
    for row in csv.DictReader(raw.splitlines()):
        if row["role"] == "measured":
            assert int(row["n_failed"]) == 0
            groups[row["task"]].append(int(row["n_items"]))
    for task, sizes in groups.items():
        assert len(sizes) == 18
        assert set(sizes) == {MEASURED_BATCH_SIZES[task]}
        assert sum(sizes) == MEASURED_INPUTS[task][3]
        assert 1 <= MEASURED_BATCH_SIZES[task] <= 1000


@pytest.mark.parametrize("task", ["classify", "summarize", "synth"])
def test_batch_size_flag_is_independent_of_prompt_range(task):
    batch = MEASURED_BATCH_SIZES[task]
    low, high, default, _ = MEASURED_INPUTS[task]
    for prompt, outside in ((default, False), (high + 1, True)):
        for count, different in ((batch - 1, True), (batch, False), (batch + 1, True)):
            metadata = calibration_metadata(task, prompt, count)
            assert metadata["prompt_outside_measured_range"] is outside
            assert metadata["batch_size_differs_from_measurement"] is different
            assert metadata["measured_batch_size"] == batch
            assert calibration_export(metadata) == metadata


def test_changed_model_cannot_claim_old_calibration():
    model, _ = read_model()
    model["tasks"]["synth"]["output_cap"] += 1
    with pytest.raises(ValueError, match="do not match"):
        validate_calibration(model)
