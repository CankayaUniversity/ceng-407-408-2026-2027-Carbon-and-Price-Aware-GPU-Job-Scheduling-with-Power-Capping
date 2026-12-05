"""Comparisons of measured profiles, using full speed as the baseline."""
from __future__ import annotations
import pandas as pd
import numpy as np

ENERGY_COLUMNS = {"marginal": "above_idle_wh", "wall": "energy_wh"}


def compare_profiles(rows: pd.DataFrame, energy: str = "marginal") -> pd.DataFrame:
    if energy not in ENERGY_COLUMNS:
        raise ValueError("Unknown energy mode")
    col = ENERGY_COLUMNS[energy]
    required = {"job", "setting", "duration_s", col}
    if not required.issubset(rows.columns):
        raise ValueError(f"Missing profile fields: {sorted(required - set(rows.columns))}")
    result = rows.copy()
    if result.empty or result.job.nunique() != 1 or result.setting.duplicated().any():
        raise ValueError("Select one workload with unique settings")
    for field in ("duration_s", col):
        result[field] = pd.to_numeric(result[field], errors="coerce")
    if not np.isfinite(result[["duration_s", col]].to_numpy()).all() or (result.duration_s <= 0).any() or (result[col] < 0).any():
        raise ValueError("Invalid measured duration or energy")
    full = result.loc[result.setting == "full"]
    if len(full) != 1:
        raise ValueError("A unique full-speed reference is required")
    result["selected_energy_wh"] = result[col]
    baseline = float(full[col].iloc[0])
    result["energy_saving_pct"] = 100 * (1 - result[col] / baseline) if baseline > 0 else np.nan
    result["runtime_change_pct"] = 100 * (result.duration_s / float(full.duration_s.iloc[0]) - 1)
    if "clock_mhz" in result:
        result = result.sort_values("clock_mhz", na_position="last")
    return result
