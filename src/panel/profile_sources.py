"""Measured configuration identities and source-specific profile analysis."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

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
