"""Check cache reuse and invalidation without running real hardware."""
from pathlib import Path
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scheduling_data as data


@pytest.mark.parametrize("kind", ["comparison", "context"])
def test_cache_reuses_results_and_invalidates_on_input_change(monkeypatch, kind):
    calls = []
    market = pd.DataFrame({"price": [1.0]})
    profile = pd.DataFrame({"duration_s": [3.0], "energy_kwh": [.01]}, index=["full"])
    params = {"job": "example", "energy": "wall", "size": 1, "arrival_hour": 18,
              "window_hours": 14, "carbon_info": "naive", "plan_publish_hour": 23}

    def compute(_market, frame, **kwargs):
        calls.append(kwargs)
        return frame.copy()

    if kind == "comparison":
        cached = data.calculate
        monkeypatch.setattr(data, "run_comparison", compute)
        invoke = lambda version, frame: cached(market, version, frame, params)
    else:
        cached = data.context_data
        monkeypatch.setattr(data, "decision_context", compute)
        invoke = lambda version, frame: cached(market, version, frame, "2026-01-01", params)
    cached.clear()
    try:
        pd.testing.assert_frame_equal(invoke((1, 1), profile), profile)
        pd.testing.assert_frame_equal(invoke((1, 1), profile.copy()), profile)
        assert len(calls) == 1
        changed = profile.assign(duration_s=4.0)
        pd.testing.assert_frame_equal(invoke((1, 1), changed), changed)
        assert len(calls) == 2
        pd.testing.assert_frame_equal(invoke((2, 1), changed), changed)
        assert len(calls) == 3
    finally:
        cached.clear()
