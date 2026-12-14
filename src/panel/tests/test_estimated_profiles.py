"""Real saved profiler model, units, validation and shared-loader compatibility."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from estimated_profiles import estimate_rows, read_model, scheduler_profile, profile_fingerprint, max_input_tokens
from simulation_adapter import load_profile


@pytest.mark.parametrize("task", ["classify", "summarize", "synth"])
@pytest.mark.parametrize("energy", ["wall", "marginal"])
def test_profile_matches_shared_loader(task, energy, tmp_path):
    model, digest = read_model()
    rows = estimate_rows(model, task, 600, 12, energy)
    path = tmp_path / "profile.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    pd.testing.assert_frame_equal(scheduler_profile(rows, energy), load_profile(task, energy, 1, path))
    assert len(digest) == 64
    assert all(row["requests"] == 12 for row in rows)
    assert len(profile_fingerprint(rows)) == 64


@pytest.mark.parametrize("task,maximum", [("classify", 4080), ("summarize", 3936), ("synth", 3696)])
def test_task_input_boundary(task, maximum):
    model, _ = read_model()
    assert max_input_tokens(model, task) == maximum
    assert len(estimate_rows(model, task, maximum, 1, "wall")) == 6
    with pytest.raises(ValueError, match="reserved for the output"):
        estimate_rows(model, task, maximum + 1, 1, "wall")


def test_reference_prediction_and_batch_scaling():
    model, _ = read_model()
    rows = estimate_rows(model, "summarize", 600, 1, "marginal")
    full = next(row for row in rows if row["setting"] == "full")
    assert full["duration_s"] == pytest.approx(3.2985690518568878)
    assert full["above_idle_wh"] == pytest.approx(0.10463902331828658)
    batch = estimate_rows(model, "summarize", 600, 120, "marginal")
    a, b = scheduler_profile(rows, "marginal"), scheduler_profile(batch, "marginal")
    pd.testing.assert_frame_equal(a * 120, b)
    assert profile_fingerprint(rows) != profile_fingerprint(batch)


@pytest.mark.parametrize("task,prompt,count,energy", [
    ("summarize", 3937, 1, "wall"), ("synth", 3697, 1, "wall"),
    ("classify", 0, 1, "wall"), ("classify", 600, 0, "wall"),
    ("classify", 600, 1001, "wall"), ("other", 600, 1, "wall"),
    ("classify", 600, 1, "other"),
])
def test_reject_invalid_inputs(task, prompt, count, energy):
    model, _ = read_model()
    with pytest.raises(ValueError):
        estimate_rows(model, task, prompt, count, energy)


@pytest.mark.parametrize("defect", ["duplicate", "missing", "nan", "negative", "cap", "idle"])
def test_reject_invalid_profile(defect):
    model, _ = read_model()
    rows = estimate_rows(model, "summarize", 600, 1, "wall")
    if defect == "duplicate":
        rows.append(dict(rows[0]))
    elif defect == "missing":
        rows.pop()
    elif defect == "nan":
        rows[0]["energy_wh"] = float("nan")
    elif defect == "negative":
        rows[0]["duration_s"] = -1
    elif defect == "cap":
        rows[0]["duration_at_output_cap_s"] = 0
    else:
        rows[0]["above_idle_wh"] = rows[0]["energy_wh"] + 1
    with pytest.raises(ValueError):
        scheduler_profile(rows, "wall")
