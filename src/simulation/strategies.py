"""Scheduling strategies for the CO2RE historical simulation.

A strategy is a function

    strategy(job, view, objective, step_s) -> (start: pd.Timestamp, setting: str)

`job` holds the arrival, the deadline and the duration and energy of every GPU setting;
`view` is what the strategy knows about price and carbon intensity; `objective` says what
to minimise; `step_s` is the spacing of candidate start times. To add an algorithm, write
such a function and register it in STRATEGIES. The simulation scores every decision with
the actual price and carbon intensity and checks the deadline.
"""
from __future__ import annotations

import pandas as pd

from model import FULL, Job, Objective, View, candidates, from_seconds, to_seconds

NIGHT_HOUR = 2  # start hour of the fixed night rule


def best(table: pd.DataFrame, job: Job):
    """The candidate with the lowest objective; the earliest start wins a tie."""
    if table.empty:
        return job.arrival, FULL  # nothing fits; the simulation records a missed deadline
    row = table.loc[table.objective.idxmin()]
    return from_seconds(row.start_s), row.setting


def immediate(job: Job, view: View, objective: Objective, step_s: float):
    """Start at arrival at full speed (no scheduling)."""
    return job.arrival, FULL


def night_rule(job: Job, view: View, objective: Objective, step_s: float):
    """Start at the next NIGHT_HOUR:00 at full speed; start at arrival if that would miss the deadline."""
    start = job.arrival.normalize() + pd.Timedelta(hours=NIGHT_HOUR)
    if start < job.arrival:
        start += pd.Timedelta(days=1)
    end = start + pd.Timedelta(seconds=float(job.options.loc[FULL, "duration_s"]))
    return (start, FULL) if end <= job.deadline else (job.arrival, FULL)


def time_only(job: Job, view: View, objective: Objective, step_s: float):
    """Best start time at full speed."""
    return best(candidates(job, view, objective, step_s, settings=[FULL]), job)


def clock_only(job: Job, view: View, objective: Objective, step_s: float):
    """Start at arrival with the best GPU setting."""
    return best(candidates(job, view, objective, step_s, starts=to_seconds(job.arrival)), job)


def joint(job: Job, view: View, objective: Objective, step_s: float):
    """Best start time and GPU setting together (exhaustive search over the candidate grid)."""
    return best(candidates(job, view, objective, step_s), job)


# name -> (function, information): "forecast" strategies see what is known at arrival;
# "actual" strategies see the actual values (hindsight) and only serve as an upper bound.
STRATEGIES = {
    "immediate": (immediate, "forecast"),
    "night_rule": (night_rule, "forecast"),
    "time_only": (time_only, "forecast"),
    "clock_only": (clock_only, "forecast"),
    "joint": (joint, "forecast"),
    "oracle": (joint, "actual"),
}
