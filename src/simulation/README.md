# Historical simulation

A common test bed for scheduling strategies. Every day of a historical period the same GPU job arrives at a fixed hour and must finish within a fixed window. Each strategy chooses a **start time** and a **GPU setting** from what it knows at arrival. The decision is then scored with the **actual** hourly price and carbon intensity, and the deadline is checked. All strategies see the same days, jobs and deadlines, so their results can be compared directly.

This is the evaluation tool, not the final scheduler: new algorithms are added as strategies and compared here.

## Run

From the repository root:

```bash
python src/simulation/simulate.py --job llm_summarize_120 --size 10
python src/simulation/simulate.py --job llm_summarize_120 --size 10 --objective carbon
python src/simulation/simulate.py --job llm_summarize_120 --size 10 --objective combined --carbon-price 5
python -m pytest src/simulation/tests
```

Needs `pandas`, `numpy`, `pyarrow` (root `requirements.txt`) and `pytest` for the tests. Results are written to `src/simulation/results/` (not committed):

* `<name>_days.csv`: one row per day and strategy: start, end, setting, energy, actual cost and carbon, deadline met.
* `<name>_summary.csv`: totals per strategy and the saving against `immediate` in %.
* `<name>_params.json`: every parameter of the run and the SHA-256 of the market and profile files.

`<name>` contains every parameter (job, size, energy, objective and carbon price, carbon information, arrival, window, step, margin, period), so runs with different settings never overwrite each other.

## Inputs

|Input|File|Used as|
|-|-|-|
|Price and carbon intensity|`data/processed/hourly.parquet` (`ptf_try`, `ci`, `ci_licensed_only`, `ci_planned`)|TL/kWh = `ptf_try` / 1000; kg CO₂/kWh. `ci` scores decisions; strategies see only `ci_licensed_only` or `ci_planned` (KGÜP, from 2023)|
|Job duration and energy per GPU setting|`test/shelly-plug-test/results/job_profile.csv`|one row per setting of the chosen job|

## Options

|Option|Default|Meaning|
|-|-|-|
|`--job`|`llm_summarize_120`|job name in `job_profile.csv`|
|`--size`|1|batch of this many copies of the job (duration and energy × size)|
|`--energy`|`marginal`|`marginal`: the computer is on anyway, so only the energy the job adds above idle counts (`above_idle_wh`); `wall`: the computer is on only for the job (all its power counts)|
|`--objective`|`cost`|what strategies minimise: `cost` (TL), `carbon` (kg CO₂) or `combined` = cost + carbon price × carbon|
|`--carbon-price`|0|TL per kg CO₂ for `combined`|
|`--first-day`, `--last-day`|2025-10-01, 2026-09-30|evaluation period (days whose deadline is beyond the data are skipped)|
|`--arrival-hour`|18|the job arrives at this hour every day|
|`--window-hours`|14|deadline = arrival + window (18:00 → 08:00)|
|`--step-min`|15|spacing of candidate start times|
|`--carbon-info`|`naive`|what forecast strategies know about carbon intensity: `naive`, `planned` (KGÜP) or `actual` (hindsight)|
|`--plan-publish-hour`|23|local hour by which the next day's KGÜP plan is published (for `planned`)|
|`--duration-margin`|0|safety buffer: strategies plan with durations this fraction longer (0.1 = 10%); deadlines are checked with the measured durations|

## What a strategy knows

* **Price:** the day-ahead price (PTF) is assumed known once published, at 14:00 for the next day. A job arriving at 18:00 therefore knows the price until the end of the next day. Hours beyond that use the same hour of the latest known day.
* **Carbon intensity:** the actual `ci` is **not** known at decision time, because its unlicensed-generation part (`ren-ul-gen`) is published 1.5–2 months late. It is used only to score decisions.
  * `naive` repeats the same hour of the latest observed day of `ci_licensed_only`, which is computed from real-time licensed generation only.
  * `planned` uses `ci_planned` for the hours whose KGÜP plan is published at arrival, and repeats the same hour of the latest published plan for later hours. The next day's plan is assumed published by 23:00 (it has been seen online around 22:15; the first publication time is still being checked), so a job arriving at 18:00 knows the plan until midnight, and uses today's plan for the night after. A missing plan value is an error, not a silent fallback; `ci_planned` starts in 2023.
* **Oracle:** uses the actual values. It is a hindsight upper bound and not a deployable method.

## Strategies

|Name|Start time|GPU setting|
|-|-|-|
|`immediate`|at arrival|full speed|
|`night_rule`|next 02:00 (at arrival if that would miss the deadline)|full speed|
|`time_only`|best start in the window|full speed|
|`clock_only`|at arrival|best setting|
|`joint`|best start and best setting together (exhaustive search)||
|`oracle`|as `joint`, with actual carbon intensity||

"Best" is the lowest expected objective under the strategy's information; the earliest start wins a tie.

## Adding an algorithm

Write a function in `strategies.py` and add it to `STRATEGIES`:

```python
def my_strategy(job, view, objective, step_s):
    # job.arrival, job.deadline: timestamps; job.options: duration_s and energy_kwh per setting
    # view.price.mean(start_s, end_s), view.ci.mean(start_s, end_s): expected averages over an interval
    # candidates(job, view, objective, step_s) lists every feasible (start, setting) with its expected cost
    return start_timestamp, setting

STRATEGIES["my_strategy"] = (my_strategy, "forecast")
```

The simulation scores the returned decision with the actual values and records a missed deadline if the job does not end in time. A strategy may only use `view`, never the actual values.

## Model and limitations

* Energy is spread evenly over the job's duration; price and carbon intensity are constant within each hour.
* One job per day on one GPU; jobs do not overlap.
* Duration and energy come from the clock sweeps on one laptop; a batch of `size` copies scales them linearly and ignores per-batch overhead.
* `marginal` (default) assumes the computer is on all the time, so its idle energy is the same for every strategy and left out; the cost of keeping the clock locked is part of `above_idle_wh`. `wall` counts no energy outside the job.
* A strategy decides once, at arrival; it does not re-plan when the next day's KGÜP plan comes out later in the evening.
* Cost uses the wholesale day-ahead price (PTF), not a retail tariff; carbon intensity is an average, production-based value, not a marginal emission factor.
