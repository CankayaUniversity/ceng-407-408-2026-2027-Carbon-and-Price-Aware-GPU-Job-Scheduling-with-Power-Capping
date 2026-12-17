"""Estimate a whole LLM job's duration from a short benchmark of a few of its requests.

The sample is a simple random sample of the job's requests, run in the same session just before
the rest of the job. Two estimators:

* ``mean``: every request is assumed to take as long as the sample's mean request (wall time).
* ``tokens``: the prompt part is scaled with each request's own prompt token count (known before
  running); the rest (writing the answer and the per-request overhead) with the sample's mean.

Both give a two-sided interval for the job's total from the sample's spread (t distribution with a
finite-population correction). The estimate is for the sample's GPU setting; `prompt_scale` and
`output_scale` carry it to another setting (see transfer.py): the prompt and output parts of every
request are multiplied by them, the per-request overhead (outside the server's timings) is kept.
`extra_standard_error_s` adds other uncertainty (e.g. of the scales) to the interval.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

SAMPLE_COLUMNS = ("prompt_tokens", "output_tokens", "prompt_s", "output_s", "wall_s")


def estimate_job(sample: pd.DataFrame, job_prompt_tokens, method: str = "tokens",
                 confidence: float = 0.9, prompt_scale: float = 1.0, output_scale: float = 1.0,
                 extra_standard_error_s: float = 0.0) -> dict:
    """Total duration (s) of a job of len(job_prompt_tokens) requests, with an interval.

    `sample` has one row per benchmarked request: prompt and output token counts, the server's
    prompt and output time (s) and the request's wall time (s), measured by the client.
    `job_prompt_tokens` lists the prompt token count of every request of the job, the sample's included.
    """
    missing = [column for column in SAMPLE_COLUMNS if column not in sample]
    if missing:
        raise ValueError(f"sample is missing columns: {', '.join(missing)}")
    prompt_all = np.asarray(job_prompt_tokens, dtype=float)
    n, k = len(prompt_all), len(sample)
    if k < 2:
        raise ValueError("the sample needs at least two requests")
    if k > n:
        raise ValueError("the sample is larger than the job")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if (prompt_all < 0).any() or (sample[list(SAMPLE_COLUMNS)].to_numpy() < 0).any():
        raise ValueError("token counts and times must not be negative")
    if not (prompt_scale > 0 and output_scale > 0):
        raise ValueError("scales must be positive")

    wall = sample.wall_s.to_numpy(float)
    # Each request's wall time at the target setting; equal to `wall` when both scales are 1.
    values = (wall + (prompt_scale - 1) * sample.prompt_s.to_numpy(float)
              + (output_scale - 1) * sample.output_s.to_numpy(float))
    if method == "mean":
        known_part = 0.0
    elif method == "tokens":
        prompt_tokens = sample.prompt_tokens.to_numpy(float)
        rate = sample.prompt_s.sum() / prompt_tokens.sum() if prompt_tokens.sum() > 0 else 0.0
        values = values - prompt_scale * rate * prompt_tokens
        known_part = prompt_scale * rate * prompt_all.sum()
    else:
        raise ValueError("method must be 'mean' or 'tokens'")

    total = known_part + n * values.mean()
    spread = values.std(ddof=1)
    standard_error = n * spread / math.sqrt(k) * math.sqrt(max(0.0, 1 - k / n))
    standard_error = math.hypot(standard_error, extra_standard_error_s)
    half_width = stats.t.ppf(0.5 + confidence / 2, df=k - 1) * standard_error
    return {
        "method": method, "requests": n, "sample_requests": k, "confidence": confidence,
        "duration_s": float(total), "low_s": float(total - half_width), "high_s": float(total + half_width),
        "sample_s": float(wall.sum()), "mean_output_tokens": float(sample.output_tokens.mean()),
        "prompt_part_s": float(known_part) if method == "tokens" else None,
    }
