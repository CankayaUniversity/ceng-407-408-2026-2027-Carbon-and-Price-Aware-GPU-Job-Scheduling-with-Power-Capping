"""Display-only helpers for the research dashboard; internal IDs stay stable."""
from __future__ import annotations

import math

import pandas as pd

JOB_LABELS = {
    "llm_classify_480": "Text classification · 480 requests",
    "llm_summarize_120": "Text summarization · 120 requests",
    "llm_synth_32": "Synthetic text generation · 32 requests",
    "llm_qwen35_9b_27req": "LLM throughput benchmark · 27 requests",
    "matmul_1990": "Matrix multiplication benchmark · 1,990 operations",
}
ENERGY_LABELS = {"marginal": "Above-idle energy", "wall": "Total wall energy"}
OBJECTIVE_LABELS = {
    "cost": "Minimize electricity cost",
    "carbon": "Minimize estimated CO₂",
    "combined": "Balance electricity cost and priced CO₂",
}
CARBON_LABELS = {
    "naive": "Repeat recent carbon patterns",
    "planned": "Use the published generation plan (KGÜP)",
}
STRATEGY_LABELS = {
    "immediate": "Immediate", "night_rule": "Night rule", "time_only": "Time only",
    "clock_only": "Clock only", "joint": "Joint", "oracle": "Oracle (hindsight)",
}
STRATEGY_EXPLANATIONS = {
    "immediate": "Run immediately at full speed (baseline).",
    "night_rule": "Aim for 02:00 at full speed; fall back if it cannot fit.",
    "time_only": "Choose the start time at full speed.",
    "clock_only": "Choose the GPU setting at arrival.",
    "joint": "Choose both the start time and GPU setting.",
    "oracle": "Use hindsight to choose both; a reference, not a deployable strategy.",
}


def job_label(value: str) -> str:
    return JOB_LABELS.get(value, value.replace("_", " "))


def energy_label(value: str) -> str:
    return ENERGY_LABELS[value]


def market_day(market: pd.DataFrame, day) -> pd.DataFrame:
    """Select local calendar hours from the canonical engine-loaded market.

    Keep the scheduler's timezone-aware data unchanged. Only the selected day's
    display/export uses naive local timestamps and the original TRY/MWh unit.
    Missing planned values remain missing.
    """
    local_index = market.index.tz_convert("Europe/Istanbul")
    selected = market.loc[local_index.date == day].copy()
    selected.index = local_index[local_index.date == day].tz_localize(None)
    selected.index.name = "timestamp"
    selected["ptf_try"] = selected.pop("price") * 1000
    return selected.reset_index()


def best_feasible_strategy(summary: pd.DataFrame):
    """Select by realized objective, excluding hindsight and any missed deadline."""
    eligible = summary.loc[(summary.missed == 0) & (summary.strategy != "oracle")]
    if eligible.empty:
        return None
    return eligible.loc[eligible.objective.idxmin()]


def savings_phrase(value, metric: str) -> str:
    """Make increases, savings, zero change and undefined baselines unambiguous."""
    if pd.isna(value):
        return f"{metric}: comparison unavailable"
    if abs(value) < 0.05:
        return f"{metric}: no change at displayed precision"
    return f"{abs(value):.1f}% {'lower' if value > 0 else 'higher'} {metric}"


def annual_hourly_market(market: pd.DataFrame, year: int) -> pd.DataFrame:
    """Mean historical price and estimated carbon by local clock hour.

    No missing hours are imputed: counts describe the observations behind each
    mean, including partial years. The canonical market frame is untouched.
    """
    local = market.index.tz_convert("Europe/Istanbul")
    frame = market.loc[local.year == year, ["price", "ci"]].copy()
    frame["hour"] = local[local.year == year].hour
    frame["price"] *= 1000  # TRY/kWh -> TRY/MWh, for display only.
    result = frame.groupby("hour").agg(
        price=("price", "mean"), carbon=("ci", "mean"),
        price_count=("price", "count"), carbon_count=("ci", "count"),
    ).reindex(range(24)).reset_index()
    counts = ["price_count", "carbon_count"]
    result[counts] = result[counts].fillna(0).astype(int)
    return result


def result_scale(values: pd.Series, metric: str) -> tuple[float, str]:
    """Choose one display unit for every strategy; never scale job counts."""
    largest = values.abs().max()
    if metric == "cost":
        return (100, "kuruş") if largest < 1 else (1, "TRY")
    if metric == "carbon":
        return (1000, "g CO₂") if largest < 1 else (1, "kg CO₂")
    if metric == "energy":
        return (1000, "Wh") if largest < 1 else (1, "kWh")
    raise ValueError("Unknown result metric")


def quantity(value: float) -> str:
    """Show small non-zero quantities without rounding them to zero."""
    return f"{value:,.4g}" if pd.notna(value) else "N/A"


def comparison_change(value: float, reference: float, unit: str) -> tuple[str, str, str]:
    """Return a signed display delta, colour policy and absolute comparison.

    A decrease in cost, energy, carbon or runtime is beneficial. Percentages
    require a positive baseline; zero/negative baselines use absolute changes.
    """
    if not math.isfinite(value) or not math.isfinite(reference):
        return "Comparison unavailable", "off", "Comparison unavailable"
    change = value - reference
    if change == 0:
        return "No change", "off", "Same as reference"
    color = "red" if change > 0 else "green"
    magnitude = quantity(abs(change))
    direction = "more" if change > 0 else "less"
    detail = f"{magnitude} {unit} {direction}"
    if reference <= 0:
        return detail, color, "Percentage unavailable for this comparison."
    percent = abs(change / reference * 100)
    if not math.isfinite(percent) or percent == 0:
        return detail, color, "Percentage unavailable for this comparison."
    formatted = f"{percent:.1f}" if percent >= 0.1 else f"{percent:.2g}"
    return f"{formatted}% {'higher' if change > 0 else 'lower'}", color, detail


def hourly_carbon_error(context: pd.DataFrame) -> tuple[float, int]:
    """Unweighted MAE in g CO₂/kWh across finite paired hourly estimates.

    Each hourly observation counts once, including the last partial interval.
    This is a local comparison with historical grid estimates, not a global
    model validation or a direct measurement of emitted carbon.
    """
    pair = context[["carbon_at_arrival", "carbon_actual"]].replace(
        [float("inf"), -float("inf")], float("nan")
    ).dropna()
    if pair.empty:
        return float("nan"), 0
    return float((pair.carbon_at_arrival - pair.carbon_actual).abs().mean() * 1000), len(pair)
