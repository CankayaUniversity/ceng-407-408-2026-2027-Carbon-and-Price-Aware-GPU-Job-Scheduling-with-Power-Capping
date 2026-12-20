"""Version-aware, shared scheduling data and Streamlit cache helpers."""
import streamlit as st

from estimated_profiles import estimate_rows, read_model, scheduler_profile
from benchmark_profiles import benchmark_schedule_profile
from profile_sources import file_version
from simulation_adapter import decision_context, load_profile, run_comparison


@st.cache_data(show_spinner=False, max_entries=4)
def model_data(path, version):
    model, digest = read_model(path)
    if file_version(path) != version:
        raise ValueError("Model changed while loading. Try again.")
    return model, digest


@st.cache_data(show_spinner=False, max_entries=32)
def measured_schedule_profile(path, version, job, energy, size):
    return load_profile(job, energy, size, path=path)


@st.cache_data(show_spinner=False, max_entries=32)
def estimated_schedule_rows(model, model_digest, task, prompt, count, energy):
    return estimate_rows(model, task, prompt, count, energy)


@st.cache_data(show_spinner=False, max_entries=64)
def estimated_schedule_profile(rows, energy):
    return scheduler_profile(rows, energy)


@st.cache_data(show_spinner=False, max_entries=32)
def calculate(_market, version, profile, params):
    # The market file version and the actual scheduler profile are cache keys.
    engine_params = {k: v for k, v in params.items() if k not in ("job", "energy", "size")}
    return run_comparison(_market, profile, **engine_params)


@st.cache_data(show_spinner=False, max_entries=64)
def context_data(_market, version, profile, day, params):
    return decision_context(_market, profile, day=day,
                            **{key: params[key] for key in ("arrival_hour", "window_hours",
                                                           "carbon_info", "plan_publish_hour")})


def submitted_profile(source, version, params, metadata):
    """Recover the profile used by the last submitted comparison."""
    if metadata.get("profile_kind", "measured") == "estimated":
        return estimated_schedule_profile(metadata["estimated_rows"], params["energy"])
    if metadata.get("profile_kind") == "benchmark":
        return benchmark_schedule_profile(metadata["benchmark_rows"], params["energy"])
    return measured_schedule_profile(source.path, version, params["job"], params["energy"], params["size"])
