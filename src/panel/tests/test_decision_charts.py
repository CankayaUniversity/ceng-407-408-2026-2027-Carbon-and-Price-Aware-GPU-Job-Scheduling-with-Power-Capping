"""Local clock display and window boundary checks for the decision charts."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision_charts import local_clock_ticks, window_signal_chart


def test_clock_ticks_cross_midnight_without_browser_timezone_conversion():
    arrival = pd.Timestamp("2026-10-24 18:00", tz="Europe/Istanbul")
    ticks, expression = local_clock_ticks(arrival, 14.25)
    assert ticks[0] == 0 and ticks[-1] == 14.25
    assert "24 Oct 18:00" in expression
    assert "25 Oct 00:00" in expression
    assert "25 Oct 08:15" in expression
    short_ticks, short_expression = local_clock_ticks(arrival, .25)
    assert short_ticks == [0, .25]
    assert "24 Oct 18:15" in short_expression


def test_signal_chart_ends_at_partial_deadline_without_extra_observations():
    arrival = pd.Timestamp("2026-10-24 23:00", tz="Europe/Istanbul")
    context = pd.DataFrame({"timestamp": pd.date_range(arrival, periods=3, freq="h"),
                            "hours_after_arrival": [0., 1., 2.],
                            "price_at_arrival": [1., 2., 3.], "price_actual": [1., 2., 4.]})
    original = context.copy(deep=True)
    chart = window_signal_chart(context, arrival, 2.25, ("price_at_arrival", "price_actual"),
                               ("Available at arrival", "Historical price"), "TRY/kWh", 1.25)
    spec = chart.to_dict()
    assert len(spec["layer"]) == 3
    lines, points, guide = [spec["datasets"][layer["data"]["name"]] for layer in spec["layer"]]
    assert len(points) == 6 and len(lines) == 8
    assert [row["Value"] for row in lines if row["hours_after_arrival"] == 2.25] == [3., 4.]
    assert guide[0]["Selected start"] == "25 Oct 00:15:00"
    assert spec["layer"][0]["encoding"]["x"]["scale"]["domain"] == [0, 2.25]
    pd.testing.assert_frame_equal(context, original)
    no_guide = window_signal_chart(context, arrival, 2.25, ("price_at_arrival", "price_actual"),
                                  ("Available at arrival", "Historical price"), "TRY/kWh", 3)
    assert len(no_guide.to_dict()["layer"]) == 2
