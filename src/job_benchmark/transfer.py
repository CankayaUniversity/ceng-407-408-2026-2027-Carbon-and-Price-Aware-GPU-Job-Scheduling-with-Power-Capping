"""Carry a benchmark measured at one GPU setting to the other settings.

The benchmark measures a job's own level (its per-request overhead, its answers' length and how
long they take) at the setting in use. How much slower or faster reading the prompt and writing the
answer are at another setting is a property of the GPU; it is taken from the job profiler's
per-setting fits (src/job_profiler/co2re_job_model.json), averaged over the measured tasks:

* prompt part: the fitted prompt time (intercept + slope) at this job's own prompt token counts;
* output part: the ratio of the per-token slopes (the fitted intercepts do not carry to answers much
  shorter or longer than the measured tasks', e.g. 5-token labels).

The per-request overhead is CPU-side and is kept as measured (in the measured runs it changes by
only a few milliseconds between settings). Two uncertainties are added to the sample's: the spread of
the ratios between the profile's tasks, and the run-to-run variation of repeated runs of a job
(pooled relative standard deviation of the measured task jobs in job_profile.csv), because the job
will be a different run than the benchmark.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "job_profiler"))
import job_profiler  # noqa: E402
from estimate import estimate_job  # noqa: E402

PROFILE_MODEL = job_profiler.REPO / "src" / "job_profiler" / "co2re_job_model.json"
JOB_PROFILE = job_profiler.SHELLY / "results" / "job_profile.csv"


def load_hardware(path: Path = PROFILE_MODEL, exclude=()) -> dict:
    """{task: {setting: (read, write)}} from the job profiler's model; read/write are [intercept, s per token]."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    hardware = {task: {setting: (config["read"], config["write"]) for setting, config in profile["settings"].items()}
                for task, profile in model["tasks"].items() if task not in exclude}
    if not hardware:
        raise ValueError("the profile has no task to take speed ratios from")
    return hardware


def run_to_run_sd(tasks, path: Path = JOB_PROFILE) -> float:
    """Pooled relative standard deviation of the duration of repeated runs of the tasks' jobs (llm_<task>_*)."""
    import pandas as pd
    profile = pd.read_csv(path)
    rows = profile[profile.job.str.match("|".join(f"llm_{task}_" for task in tasks)) & (profile.n_runs > 1)]
    if rows.empty:
        return 0.0
    return float(np.sqrt(np.mean((rows.duration_sd_s / rows.duration_s) ** 2)))


def _part(coefficients, tokens):
    """Total time of one part over the requests, with the job profiler's per-request estimate."""
    return float(sum(job_profiler.estimate(coefficients, float(token)) for token in tokens))


def _ratio(numerator: float, denominator: float):
    """numerator / denominator, or None when either is not positive (no usable speed information)."""
    return numerator / denominator if numerator > 0 and denominator > 0 else None


def speed_ratios(hardware: dict, job_prompt_tokens, from_setting: str) -> dict:
    """{setting: (prompt_scales, output_scales)}: one ratio per profile task of the time of the prompt
    and output parts at each setting to their time at `from_setting`.

    A task whose fit gives no positive time or slope for a part (e.g. a zero output-token slope) is
    left out of that part's ratios; if no task is left, a ValueError names the setting and part."""
    settings = [s for s in next(iter(hardware.values())) if all(s in task for task in hardware.values())]
    if from_setting not in settings:
        raise ValueError(f"unknown setting {from_setting!r}; the profile has {', '.join(settings)}")
    ratios = {}
    for setting in settings:
        prompt_scales, output_scales = [], []
        for coefficients in hardware.values():
            (read, write), (read0, write0) = coefficients[setting], coefficients[from_setting]
            prompt = _ratio(_part(read, job_prompt_tokens), _part(read0, job_prompt_tokens))
            if prompt is None:
                prompt = _ratio(read[1], read0[1])
            output = _ratio(write[1], write0[1])
            prompt_scales += [prompt] if prompt is not None else []
            output_scales += [output] if output is not None else []
        for part, scales in (("prompt", prompt_scales), ("output", output_scales)):
            if not scales:
                raise ValueError(f"the profile has no positive {part} speed for setting {setting!r} "
                                 f"or {from_setting!r}; cannot carry the benchmark there")
        ratios[setting] = prompt_scales, output_scales
    return ratios


def estimate_all_settings(sample, job_prompt_tokens, from_setting: str, hardware: dict,
                          run_to_run: float = 0.0, method: str = "tokens", confidence: float = 0.9,
                          ratio_prompt_tokens=None, ratios=None) -> list[dict]:
    """One estimate per GPU setting of the profile, from a sample measured at `from_setting`.

    `run_to_run` is the relative standard deviation between repeated runs (see run_to_run_sd).
    The speed ratios are evaluated at `ratio_prompt_tokens` (default: the job's prompt tokens); when
    the job's counts are unknown, pass the sample's, a random sample of the same distribution.
    `ratios` (from speed_ratios) can be passed to reuse them for several samples of one job."""
    if ratios is None:
        ratio_tokens = job_prompt_tokens if ratio_prompt_tokens is None else ratio_prompt_tokens
        ratios = speed_ratios(hardware, ratio_tokens, from_setting)
    n = len(job_prompt_tokens)
    # The job's prompt and output parts at the benchmark setting, for the spread of the ratios.
    prompt_part = estimate_job(sample, job_prompt_tokens, method=method).get("prompt_part_s")
    output_part = n * float(sample.output_s.mean())
    if prompt_part is None:
        prompt_part = n * float(sample.prompt_s.mean())
    rows = []
    for setting, (prompt_scales, output_scales) in ratios.items():
        prompt_spread = np.std(prompt_scales, ddof=1) * prompt_part if len(prompt_scales) > 1 else 0.0
        output_spread = np.std(output_scales, ddof=1) * output_part if len(output_scales) > 1 else 0.0
        spread = float(np.hypot(prompt_spread, output_spread))
        prompt_scale, output_scale = float(np.mean(prompt_scales)), float(np.mean(output_scales))
        point = estimate_job(sample, job_prompt_tokens, method=method,
                             prompt_scale=prompt_scale, output_scale=output_scale)["duration_s"]
        result = estimate_job(sample, job_prompt_tokens, method=method, confidence=confidence,
                              prompt_scale=prompt_scale, output_scale=output_scale,
                              extra_standard_error_s=float(np.hypot(spread, run_to_run * point)))
        rows.append({**result, "setting": setting, "measured_at": from_setting,
                     "prompt_scale": prompt_scale, "output_scale": output_scale})
    return rows
