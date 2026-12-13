"""Display-only helpers for the research dashboard; internal IDs stay stable."""
from __future__ import annotations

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
