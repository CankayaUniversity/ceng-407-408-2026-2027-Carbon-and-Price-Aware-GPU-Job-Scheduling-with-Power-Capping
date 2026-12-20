"""Local-clock charts for the submitted historical scheduling decision."""
from __future__ import annotations

import json
import math

import altair as alt
import pandas as pd


def local_clock_ticks(arrival: pd.Timestamp, span_hours: float) -> tuple[list, str]:
    """Use numeric elapsed coordinates but label them in Istanbul wall time.

    Labels are generated in Python, avoiding browser timezone conversion.
    """
    step = max(1, math.ceil(span_hours / 6))
    ticks = list(range(0, int(span_hours) + 1, step))
    if len(ticks) == 1 or span_hours - ticks[-1] >= step / 2:
        ticks.append(span_hours)
    local = arrival.tz_convert("Europe/Istanbul")
    labels = [
        (local + pd.Timedelta(hours=tick)).strftime("%d %b %H:%M")
        for tick in ticks
    ]
    expression = " : ".join(
        f"datum.value === {tick} ? {json.dumps(label)}"
        for tick, label in zip(ticks, labels)
    ) + ' : ""'
    return ticks, expression


def clock_x(field: str, arrival: pd.Timestamp, span_hours: float) -> alt.X:
    ticks, expression = local_clock_ticks(arrival, span_hours)
    return alt.X(
        f"{field}:Q", title="Local time (Türkiye)",
        scale=alt.Scale(domain=[0, span_hours], nice=False),
        axis=alt.Axis(values=ticks, labelExpr=expression, labelAngle=0, labelOverlap=True),
    )


def window_signal_chart(context: pd.DataFrame, arrival: pd.Timestamp, window_hours: float,
                        fields: tuple[str, str], labels: tuple[str, str], unit: str,
                        selected_start: float | None = None) -> alt.LayerChart:
    """Step signals over the deadline window, including its last partial hour.

    The synthetic final endpoint is for drawing only; tooltips/MAE use real
    hourly observations. Both values are available in a point's tooltip.
    """
    first, second = labels
    wide = context[["hours_after_arrival", "timestamp", *fields]].rename(
        columns={fields[0]: first, fields[1]: second}
    ).copy()
    wide["Local hour"] = wide.timestamp.dt.tz_convert("Europe/Istanbul").dt.strftime("%d %b %H:%M")
    signals = pd.concat([
        wide.assign(Series=label, Value=wide[label]) for label in labels
    ], ignore_index=True)
    endpoint = signals.groupby("Series", sort=False).tail(1).copy()
    endpoint["hours_after_arrival"] = window_hours
    drawing = pd.concat([signals, endpoint], ignore_index=True)
    color = alt.Color("Series:N", title=None,
                      scale=alt.Scale(domain=list(labels), range=["#38bdf8", "#a3a3a3"]),
                      legend=alt.Legend(orient="top", labelLimit=260))
    y = alt.Y("Value:Q", title=unit)
    x = clock_x("hours_after_arrival", arrival, window_hours)
    lines = alt.Chart(drawing).mark_line(interpolate="step-after", strokeWidth=2.5).encode(
        x=x, y=y, color=color,
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=list(labels), range=[[1, 0], [5, 4]]),
                                  legend=None),
        order="hours_after_arrival:Q",
    )
    points = alt.Chart(signals).mark_point(filled=True, size=42).encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("Local hour:N", title="Hour starting"),
                 alt.Tooltip(field=first, type="quantitative", format=".4g"),
                 alt.Tooltip(field=second, type="quantitative", format=".4g")],
    )
    chart = lines + points
    if selected_start is not None and 0 <= selected_start <= window_hours:
        when = (arrival + pd.Timedelta(hours=selected_start)).tz_convert("Europe/Istanbul")
        marker = pd.DataFrame({"start_h": [selected_start], "Selected start": [when.strftime("%d %b %H:%M:%S")]})
        guide = alt.Chart(marker).mark_rule(color="#f59e0b", strokeDash=[3, 3], strokeWidth=2).encode(
            x=clock_x("start_h", arrival, window_hours), tooltip=["Selected start:N"]
        )
        chart += guide
    return chart.properties(height=200)
