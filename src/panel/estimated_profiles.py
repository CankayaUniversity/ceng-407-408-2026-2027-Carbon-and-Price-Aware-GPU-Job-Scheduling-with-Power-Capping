"""Adapt the PC-1 token profiler to the shared scheduler, without writing files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = SRC_DIR / "job_profiler" / "co2re_job_model.json"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
from job_profiler.job_profiler import predict
from simulation_adapter import ENERGY_COLUMNS, profile_from_rows

TASK_LABELS = {"classify": "Classify text", "summarize": "Summarize text", "synth": "Generate synthetic text"}
PROFILE_SETTINGS = {"lgc_900", "lgc_1200", "lgc_1500", "lgc_1800", "lgc_2100", "full"}
MAX_REQUESTS = 1000


def read_model(path: Path = MODEL_PATH):
    """Return a model and the fingerprint of the exact bytes being used."""
    raw = path.read_bytes()
    model = json.loads(raw)
    if (not isinstance(model, dict) or model.get("version") != 1
            or model.get("gpu") != "RTX 4060 Laptop"
            or model.get("context_tokens") != 4096
            or set(model.get("tasks", {})) != set(TASK_LABELS)):
        raise ValueError("Unsupported job profiler model; use the calibrated PC-1 model.")
    return model, hashlib.sha256(raw).hexdigest()



def max_input_tokens(model, task: str) -> int:
    """Reserve the task's configured output budget inside the model context."""
    return model["context_tokens"] - model["tasks"][task]["output_cap"]


def estimate_rows(model, task: str, prompt_tokens: int, count: int, energy: str):
    """Estimate one batch of equal-sized sequential requests; never run inference."""
    if task not in TASK_LABELS or energy not in ENERGY_COLUMNS:
        raise ValueError("Select a supported task and energy basis.")
    if type(count) is not int or not 1 <= count <= MAX_REQUESTS:
        raise ValueError(f"Number of requests must be between 1 and {MAX_REQUESTS}.")
    cap = model["tasks"][task]["output_cap"]
    maximum = max_input_tokens(model, task)
    if type(prompt_tokens) is not int or not 1 <= prompt_tokens <= maximum:
        raise ValueError(f"For {TASK_LABELS[task].lower()}, enter 1–{maximum} input tokens per request "
                         f"({cap} tokens are reserved for the output).")
    rows = predict(model, task, [(prompt_tokens, None, None)] * count, energy_basis=energy)
    scheduler_profile(rows, energy)  # Reject incomplete or invalid estimates before scheduling.
    return rows


def scheduler_profile(rows, energy: str) -> pd.DataFrame:
    """Same duration/energy units and index as simulation.model.load_profile."""
    if energy not in ENERGY_COLUMNS:
        raise ValueError("Unknown energy basis.")
    frame = pd.DataFrame(rows)
    fields = ["duration_s", "duration_at_output_cap_s", "energy_wh", "above_idle_wh", "estimated_output_tokens"]
    if not {"setting", *fields}.issubset(frame.columns):
        raise ValueError("Incomplete estimated profile.")
    if frame.setting.duplicated().any() or set(frame.setting) != PROFILE_SETTINGS:
        raise ValueError("Estimated profile must contain the six unique PC-1 settings.")
    numeric = frame[fields].apply(pd.to_numeric, errors="coerce")
    if (not np.isfinite(numeric.to_numpy()).all() or (numeric < 0).any().any()
            or (numeric.duration_s <= 0).any()
            or (numeric.duration_at_output_cap_s < numeric.duration_s).any()
            or (numeric.above_idle_wh > numeric.energy_wh).any()):
        raise ValueError("Estimated profile contains invalid duration or energy values.")
    return profile_from_rows(numeric.assign(setting=frame.setting), energy)


def profile_fingerprint(rows):
    """Hash the canonical generated profile, not the measured CSV or model file."""
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
