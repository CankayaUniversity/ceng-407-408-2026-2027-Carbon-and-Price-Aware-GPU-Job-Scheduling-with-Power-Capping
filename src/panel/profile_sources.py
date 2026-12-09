"""Measured configuration identities and source-specific profile analysis."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import PROFILES_FILE, REPO_ROOT, load_job_profiles
from profile_analysis import compare_profiles


@dataclass(frozen=True)
class ProfileSource:
    id: str
    gpu: str
    llm_model: str
    path: Path

    @property
    def label(self) -> str:
        return f"{self.id.upper()} · {self.gpu}"

    def runs_path(self, job: str) -> Path:
        stems = {
            "llm_qwen35_9b_27req": "llm", "matmul_1990": "matmul",
            "llm_classify_480": "classify", "llm_summarize_120": "summarize",
            "llm_synth_32": "synth",
        }
        if job not in stems:
            raise ValueError(f"No individual run file mapped for {job}")
        return self.path.parent / f"{stems[job]}_runs.csv"

    def metadata(self, job: str) -> dict:
        return {
            "profile_source_id": self.id,
            "gpu": self.gpu,
            "llm_model": self.llm_model if job.startswith("llm_") else None,
            "profile_file": self.path.relative_to(REPO_ROOT).as_posix(),
        }


PROFILE_SOURCES = {
    "pc-1": ProfileSource("pc-1", "RTX 4060 Laptop GPU", "Qwen3.5-9B Q4_K_M", PROFILES_FILE),
    "pc-2": ProfileSource("pc-2", "RTX 3060 Laptop GPU", "Qwen3.5-4B Q4_K_M",
                          REPO_ROOT / "test" / "llm-estimation-test" / "results" / "task_sweeps" / "job_profile_pc-2.csv"),
}


def file_version(path: Path) -> tuple[int, int]:
    """A cache key component; the path is also required in cached calls."""
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def load_measured_profiles(path: Path) -> pd.DataFrame:
    """Reject ambiguous or invalid profiles instead of mixing or dropping settings."""
    raw = pd.read_csv(path)
    table = load_job_profiles(path)
    if len(raw) != len(table) or table[["job", "setting"]].duplicated().any():
        raise ValueError("Profile contains invalid or duplicate job/settings")
    for _, rows in table.groupby("job"):
        for energy in ("wall", "marginal"):
            compare_profiles(rows, energy)
    return table



def add_profile_uncertainty(comparison: pd.DataFrame, runs_path: Path, energy: str) -> pd.DataFrame:
    """Attach descriptive sample SDs; never use wall SD for above-idle energy.

    The profile means are rounded. Individual above-idle measurements retain
    the duration/energy covariance and use the same idle baseline as the profile.
    """
    if energy not in ("wall", "marginal"):
        raise ValueError("Unknown energy mode")
    result = comparison.copy()
    required = {"setting", "n_runs", "duration_s", "duration_sd_s", "energy_wh",
                "energy_sd_wh", "above_idle_wh", "selected_energy_wh"}
    if not required.issubset(result.columns) or result.empty or result.setting.duplicated().any():
        raise ValueError("Incomplete or ambiguous profile for uncertainty analysis")
    for field in required - {"setting"}:
        result[field] = pd.to_numeric(result[field], errors="coerce")
    numeric = result[list(required - {"setting"})]
    if not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any():
        raise ValueError("Invalid measured profile uncertainty fields")
    runs = pd.read_csv(runs_path, dtype={"clock": str})
    fields = {"clock", "repeat", "above_idle_wh"}
    if not fields.issubset(runs.columns):
        raise ValueError("Individual runs are missing uncertainty fields")
    if runs[list(fields)].isna().any().any() or runs.duplicated(["clock", "repeat"]).any():
        raise ValueError("Missing or duplicate individual run identifiers or values")
    runs["above_idle_wh"] = pd.to_numeric(runs["above_idle_wh"], errors="coerce")
    if not np.isfinite(runs.above_idle_wh.to_numpy()).all():
        raise ValueError("Invalid above-idle measurements")
    runs["setting"] = runs.clock.map(lambda c: "full" if c == "full" else f"lgc_{c}")
    grouped = runs.groupby("setting").above_idle_wh.agg(["count", "mean", "std"])
    if set(grouped.index) != set(result.setting):
        raise ValueError("Individual run settings do not match profile settings")
    grouped = grouped.reindex(result.setting)
    if (grouped["count"] < 2).any() or not np.array_equal(grouped["count"].to_numpy(), result.n_runs.to_numpy()):
        raise ValueError("Individual run counts do not match profile counts")
    # Profile means use three decimal places; run CSVs use four.
    if not np.allclose(grouped["mean"].to_numpy(), result.above_idle_wh.to_numpy(), rtol=0, atol=0.00055):
        raise ValueError("Individual above-idle means do not match profile means")
    result["above_idle_sd_wh"] = grouped["std"].to_numpy()
    result["selected_energy_sd_wh"] = result["energy_sd_wh" if energy == "wall" else "above_idle_sd_wh"]
    for field, sd in (("duration_s", "duration_sd_s"), ("selected_energy_wh", "selected_energy_sd_wh")):
        result[f"{field}_lower"] = result[field] - result[sd]
        result[f"{field}_upper"] = result[field] + result[sd]
    return result


def pareto_mask(comparison: pd.DataFrame) -> pd.Series:
    """A setting is dominated if another is no slower and no more energy-hungry,
    and is strictly better in at least one of the two measured averages.
    """
    values = comparison[["duration_s", "selected_energy_wh"]].to_numpy(dtype=float)
    no_worse = (values[:, None, :] <= values[None, :, :]).all(axis=2)
    better = (values[:, None, :] < values[None, :, :]).any(axis=2)
    return pd.Series(~(no_worse & better).any(axis=0), index=comparison.index, name="pareto_efficient")


def run_identifier(metadata: dict) -> str:
    """Stable fingerprint of submitted parameters and input data fingerprints."""
    payload = json.dumps(metadata, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
