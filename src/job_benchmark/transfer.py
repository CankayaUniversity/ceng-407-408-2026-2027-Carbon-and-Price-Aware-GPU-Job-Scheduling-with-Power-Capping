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
from scipy import stats  # noqa: E402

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


def load_power(path: Path = PROFILE_MODEL, exclude=()) -> dict:
    """{task: {setting: (wall_w, idle_w)}} from the job profiler's model: the mean wall power while the
    job runs and the idle power (may be None). Settings without a measured wall power are left out."""
    model = json.loads(Path(path).read_text(encoding="utf-8"))
    return {task: {setting: (config["wall_w"], config.get("idle_w")) for setting, config in profile["settings"].items()
                   if config.get("wall_w")}
            for task, profile in model["tasks"].items() if task not in exclude}


def _watts(power: dict, setting: str, above_idle: bool) -> list[float]:
    """The profile tasks' wall (or above-idle) power at a setting."""
    if above_idle:
        return [max(0.0, task[setting][0] - task[setting][1]) for task in power.values()
                if setting in task and task[setting][1] is not None]
    return [task[setting][0] for task in power.values() if setting in task]


def power_spread(power: dict, above_idle: bool = False) -> float:
    """Relative standard deviation of the power between the profile's tasks, pooled over all settings
    (more stable than the spread at one setting, which rests on very few tasks); 0 with one task."""
    deviations, groups = [], 0
    for setting in settings_of(power):
        watts = _watts(power, setting, above_idle)
        if len(watts) > 1 and np.mean(watts) > 0:
            deviations += [w / np.mean(watts) - 1 for w in watts]
            groups += 1
    if len(deviations) <= groups:
        return 0.0
    return float(np.sqrt(np.sum(np.square(deviations)) / (len(deviations) - groups)))


def energy_estimate(duration_s: float, low_s: float, high_s: float, power: dict, setting: str,
                    confidence: float = 0.9):
    """Wall and above-idle energy (Wh) of a job at `setting`: duration x the profile tasks' mean power,
    as in the job profiler's predict(). The interval adds the spread of the power between the tasks
    (power_spread) to the duration's. None if no task of the profile has a measured wall power there."""
    walls = _watts(power, setting, above_idle=False)
    if not walls:
        return None
    margins = _watts(power, setting, above_idle=True)
    z = stats.norm.ppf(0.5 + confidence / 2)
    duration_half = (high_s - low_s) / 2 / duration_s if duration_s > 0 else 0.0

    def energy(watts, spread):
        mean_w = float(np.mean(watts))
        half = float(np.hypot(duration_half, z * spread))
        wh = mean_w * duration_s / 3600
        return mean_w, wh, wh * (1 - half), wh * (1 + half)

    power_w, wall_wh, wall_low, wall_high = energy(walls, power_spread(power))
    result = {"power_w": power_w, "energy_wh": wall_wh, "energy_low_wh": wall_low, "energy_high_wh": wall_high,
              "idle_w": None, "above_idle_wh": None, "above_idle_low_wh": None, "above_idle_high_wh": None,
              "power_tasks": len(walls)}
    if margins:
        margin_w, above, above_low, above_high = energy(margins, power_spread(power, above_idle=True))
        result.update(idle_w=power_w - margin_w, above_idle_wh=above, above_idle_low_wh=above_low,
                      above_idle_high_wh=above_high)
    return result


ENERGY_KEYS = ("power_w", "energy_wh", "energy_low_wh", "energy_high_wh", "idle_w", "above_idle_wh",
               "above_idle_low_wh", "above_idle_high_wh", "power_tasks")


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


def settings_of(hardware: dict) -> list[str]:
    """Every setting that at least one task of the profile has, in the profile's order."""
    settings = []
    for coefficients in hardware.values():
        settings += [setting for setting in coefficients if setting not in settings]
    return settings


def carry_ratios(hardware: dict, job_prompt_tokens, from_setting: str) -> tuple[dict, dict]:
    """Speed ratios from `from_setting` to every setting it can be carried to, and why the others cannot.

    Returns ({setting: (prompt_scales, output_scales)}, {setting: reason}). A setting's ratios come from
    the profile's tasks that have both settings and a positive time or slope for the part; a task
    without one of the settings (missing measurements) or with a zero slope is left out. The
    benchmark's own setting needs no ratio (both scales 1)."""
    settings = settings_of(hardware)
    if from_setting not in settings:
        raise ValueError(f"unknown setting {from_setting!r}; the profile has {', '.join(settings)}")
    ratios, unavailable = {}, {}
    for setting in settings:
        if setting == from_setting:
            ratios[setting] = [1.0], [1.0]
            continue
        prompt_scales, output_scales, both = [], [], 0
        for coefficients in hardware.values():
            if setting not in coefficients or from_setting not in coefficients:
                continue
            both += 1
            (read, write), (read0, write0) = coefficients[setting], coefficients[from_setting]
            prompt = _ratio(_part(read, job_prompt_tokens), _part(read0, job_prompt_tokens))
            if prompt is None:
                prompt = _ratio(read[1], read0[1])
            output = _ratio(write[1], write0[1])
            prompt_scales += [prompt] if prompt is not None else []
            output_scales += [output] if output is not None else []
        if not both:
            unavailable[setting] = f"no task in the profile has both {from_setting} and {setting}"
        elif not prompt_scales or not output_scales:
            part = "prompt" if not prompt_scales else "output"
            unavailable[setting] = f"no task in the profile has a positive {part} speed at {from_setting} and {setting}"
        else:
            ratios[setting] = prompt_scales, output_scales
    return ratios, unavailable


def speed_ratios(hardware: dict, job_prompt_tokens, from_setting: str) -> dict:
    """{setting: (prompt_scales, output_scales)} for the settings `from_setting` can be carried to
    (one ratio per usable profile task; see carry_ratios)."""
    return carry_ratios(hardware, job_prompt_tokens, from_setting)[0]


def unavailable_settings(hardware: dict, from_setting: str) -> dict:
    """{setting: reason} for the settings a benchmark at `from_setting` cannot be carried to.

    Depends only on which settings and positive slopes the profile has, so it can be checked before
    any request is sent."""
    return carry_ratios(hardware, [1.0], from_setting)[1]


def estimate_all_settings(sample, job_prompt_tokens, from_setting: str, hardware: dict,
                          run_to_run: float = 0.0, method: str = "tokens", confidence: float = 0.9,
                          ratio_prompt_tokens=None, ratios=None, power=None) -> list[dict]:
    """One estimate per GPU setting of the profile, from a sample measured at `from_setting`.

    With `power` (from load_power), every row also has the energy (see energy_estimate); the energy
    fields are None at a setting where no task of the profile has a measured wall power.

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
        # Tasks behind the ratios (0: the benchmark's own setting needs none). With one task, the
        # spread of the ratios is unknown and not in the interval.
        ratio_tasks = 0 if setting == from_setting else min(len(prompt_scales), len(output_scales))
        row = {**result, "setting": setting, "measured_at": from_setting,
               "prompt_scale": prompt_scale, "output_scale": output_scale, "ratio_tasks": ratio_tasks}
        if power is not None:
            energy = energy_estimate(result["duration_s"], result["low_s"], result["high_s"], power, setting,
                                     confidence)
            row.update(energy if energy else dict.fromkeys(ENERGY_KEYS))
        rows.append(row)
    return rows
