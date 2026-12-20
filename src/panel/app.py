"""CO₂RE historical research dashboard using the shared simulation engine."""
from __future__ import annotations
from datetime import timedelta
import hashlib
import json
import altair as alt
import pandas as pd
import streamlit as st
from data_loader import MARKET_FILE
from profile_sources import PROFILE_SOURCES, add_profile_uncertainty, file_version, load_measured_profiles, pareto_mask, run_identifier
from profile_analysis import compare_profiles
from simulation_adapter import load_market
from estimated_profiles import MODEL_PATH, TASK_LABELS, read_model, profile_fingerprint
from estimated_ui import job_inputs, render_estimated_preview, render_estimated_warnings, select_task
from calibration import CALIBRATION_FIELDS, validate_calibration, calibration_metadata, calibration_export
from benchmark_profiles import benchmark_schedule_profile, benchmark_provenance, benchmark_export
from benchmark_ui import (load_uploaded_benchmark, confirm_configuration, render_benchmark_inputs,
                          render_benchmark_availability, render_benchmark_preview)
from scheduling_data import (calculate, context_data, model_data, measured_schedule_profile,
                             estimated_schedule_rows, estimated_schedule_profile, submitted_profile)

from presentation import (CARBON_LABELS, ENERGY_LABELS, OBJECTIVE_LABELS, STRATEGY_LABELS,
                          STRATEGY_EXPLANATIONS, best_feasible_strategy, energy_label,
                          job_label, market_day, annual_hourly_market,
                          result_scale, quantity, comparison_change)

@st.cache_data(show_spinner=False)
def market_data(version):
    return load_market(MARKET_FILE)

@st.cache_data(show_spinner=False)
def profiles_data(path, version):
    return load_measured_profiles(path)

@st.cache_data(show_spinner=False)
def source_hash(path, version):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_button(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename, "text/csv", key=key)

STRATEGY_ORDER = list(STRATEGY_LABELS.values())
STRATEGY_COLORS = ["#94a3b8", "#64748b", "#38bdf8", "#a78bfa", "#10b981", "#eab308"]


def setting_label(value):
    return "Full speed" if value == "full" else f"{value[4:]} MHz" if value.startswith("lgc_") else value


def strategy_chart(frame, field, title):
    return alt.Chart(frame).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X(f"{field}:Q", title=title),
        y=alt.Y("Strategy:N", sort=STRATEGY_ORDER, title=None),
        color=alt.Color("Strategy:N", scale=alt.Scale(domain=STRATEGY_ORDER, range=STRATEGY_COLORS), legend=None),
        tooltip=[alt.Tooltip("Strategy:N"), alt.Tooltip(f"{field}:Q", title=title, format=".5g")],
    ).properties(height=230)


def profile_chart(frame, field, sd, title, color):
    base = alt.Chart(frame).encode(
        x=alt.X("GPU setting:N", sort=frame["GPU setting"].tolist(), title=None, axis=alt.Axis(labelAngle=-25, labelOverlap=False)),
    )
    bars = base.mark_bar(color=color, cornerRadiusEnd=3).encode(
        y=alt.Y(f"{field}:Q", title=title),
        tooltip=[alt.Tooltip("GPU setting:N"), alt.Tooltip(f"{field}:Q", title="Mean", format=".3f"),
                 alt.Tooltip(f"{sd}:Q", title="Sample SD", format=".3f"), "n_runs:Q"],
    )
    errors = base.mark_rule(color="#94a3b8", strokeWidth=2).encode(
        y=alt.Y(f"{field}_lower:Q", title=title), y2=f"{field}_upper:Q",
    )
    return (bars + errors).properties(height=250)


def render_market_tab(market):
    st.header("Electricity market overview")
    st.markdown("**When was electricity cheaper or the grid cleaner?**")
    st.caption("Explore hourly prices and estimated carbon intensity for a historical day.")
    start, end = market.index[0].date(), market.index[-1].date()
    selected = st.date_input("Historical date", end, min_value=start, max_value=end, key="market_date", help="Choose a day from the historical electricity dataset.")
    day = market_day(market, selected)
    if day.empty:
        st.warning("No observations for this date.")
    else:
        cheapest = day.loc[day.ptf_try.idxmin()]
        cleanest = day.loc[day.ci.idxmin()]
        a, b = st.columns(2)
        a.metric("Lowest price", f"{cheapest.ptf_try:,.2f} TRY/MWh")
        a.caption(f"At {cheapest.timestamp:%H:%M} local time")
        b.metric("Lowest estimated carbon intensity", f"{cleanest.ci:.3f} kg/kWh")
        b.caption(f"At {cleanest.timestamp:%H:%M} local time")
        st.caption(f"{len(day)} hourly observations · first matching hour if tied.")
        st.subheader("Day-ahead electricity price")
        price_chart = alt.Chart(day.assign(hour=day.timestamp.dt.hour)).mark_line(color="#38bdf8", point=True).encode(
            x=alt.X("hour:Q", title="Local hour (00–23)", scale=alt.Scale(domain=[0, 23], nice=False), axis=alt.Axis(values=list(range(0, 24, 2)) + [23], format="02d")),
            y=alt.Y("ptf_try:Q", title="TRY/MWh"),
            tooltip=[alt.Tooltip("hour:Q", title="Local hour", format="02d"), alt.Tooltip("ptf_try:Q", title="Price (TRY/MWh)", format=".2f")],
        ).properties(height=260)
        st.altair_chart(price_chart, width="stretch")
        st.subheader("Planned vs. actual carbon intensity")
        carbon = day.set_index("timestamp")[["ci"]].rename(columns={"ci": "Actual (estimated average)"})
        if "ci_planned" in day and day.ci_planned.notna().any():
            carbon["KGÜP planned"] = day.set_index("timestamp").ci_planned
            paired = day.dropna(subset=["ci_planned", "ci"])
            st.metric("Mean absolute difference (kg/kWh)", f"{(paired.ci_planned - paired.ci).abs().mean():.3f}", help="Average absolute gap between planned and historical carbon estimates for hours with both values.")
            if len(paired) < len(day):
                st.warning("Some planned values are unavailable; gaps are not filled.")
        else:
            st.caption("No KGÜP planned values for this day. Planned data begins in 2023.")
        carbon_hours = carbon.assign(hour=carbon.index.hour).melt(id_vars="hour", var_name="Series", value_name="Intensity")
        carbon_chart = alt.Chart(carbon_hours).mark_line(point=True).encode(
            x=alt.X("hour:Q", title="Local hour (00–23)", scale=alt.Scale(domain=[0, 23], nice=False), axis=alt.Axis(values=list(range(0, 24, 2)) + [23], format="02d")),
            y=alt.Y("Intensity:Q", title="kg CO₂/kWh"),
            color=alt.Color("Series:N", scale=alt.Scale(domain=list(carbon.columns), range=["#38bdf8", "#10b981"][:len(carbon.columns)]), title=None),
            tooltip=[alt.Tooltip("hour:Q", title="Local hour", format="02d"), "Series:N", alt.Tooltip("Intensity:Q", title="kg CO₂/kWh", format=".3f")],
        ).properties(height=260)
        st.altair_chart(carbon_chart, width="stretch")
        with st.expander("Hourly source data"):
            columns = [c for c in ["timestamp", "ptf_try", "ci", "ci_planned", "ci_licensed_only"] if c in day]
            st.dataframe(day[columns].rename(columns={"timestamp": "Local time", "ptf_try": "Price (TRY/MWh)",
                "ci": "Historical carbon (kg/kWh)", "ci_planned": "Planned carbon (kg/kWh)",
                "ci_licensed_only": "Licensed-generation carbon (kg/kWh)"}), hide_index=True)
            csv_button("Download hourly data", day[columns], "market_day.csv", "market_csv")

    with st.expander("Typical electricity patterns by year"):
        local = market.index.tz_convert("Europe/Istanbul")
        years = sorted(set(local.year))
        year = st.selectbox("Year", years, index=len(years) - 1, key="market_year")
        dates = local[local.year == year]
        hourly = annual_hourly_market(market, year)
        st.caption(f"Mean by local hour, using available observations from "
                   f"{dates.min():%d %b} to {dates.max():%d %b %Y}. "
                   "These are historical averages, not a forecast.")
        a, b = st.columns(2)
        for column, field, count, label, color in (
            (a, "price", "price_count", "Price (TRY/MWh)", "#38bdf8"),
            (b, "carbon", "carbon_count", "Estimated CO₂ (kg/kWh)", "#10b981"),
        ):
            chart = alt.Chart(hourly).mark_line(color=color, point=True).encode(
                x=alt.X("hour:Q", title="Local hour", axis=alt.Axis(values=list(range(0, 24, 3)) + [23], format="02d")),
                y=alt.Y(f"{field}:Q", title=label),
                tooltip=[alt.Tooltip("hour:Q", format="02d"),
                         alt.Tooltip(f"{field}:Q", title=label, format=".3g"),
                         alt.Tooltip(f"{count}:Q", title="Observations")],
            ).properties(height=220)
            column.altair_chart(chart, width="stretch")


def render_comparison_metric(column, label, value, reference, unit, baseline_label):
    delta, color, detail = comparison_change(value, reference, unit)
    with column.container(border=True):
        st.metric(label, f"{quantity(value)} {unit}", delta=delta,
                  delta_color=color, delta_arrow="off" if color == "off" else "auto")
        st.caption(f"{baseline_label}: {quantity(reference)} {unit}")
        st.markdown(f"**{detail}**")


def render_gpu_tab(source, profiles, profile_version):
    source_id, profile_path = source.id, source.path
    jobs = sorted(profiles.job.unique())
    st.header("Measured GPU workload comparison")
    st.markdown("**How does changing GPU speed affect energy use and runtime?**")
    st.caption(f"{source.label} · LLM workloads: {source.llm_model}")
    a, b = st.columns(2)
    job = a.selectbox("Workload", jobs, format_func=job_label, key=f"profile_job_{source_id}", help="Choose a workload measured on this laptop.")
    energy_mode = b.radio("Energy accounting", list(ENERGY_LABELS), format_func=energy_label, horizontal=True, key="profile_energy", help="Above-idle excludes baseline laptop consumption; wall energy includes it.")
    subset = profiles.loc[profiles.job == job]
    try:
        comparison = compare_profiles(subset, energy_mode)
        runs_path = source.runs_path(job)
        runs_version = file_version(runs_path)
        comparison = add_profile_uncertainty(comparison, runs_path, energy_mode)
        runs_sha256 = source_hash(runs_path, runs_version)
        if file_version(runs_path) != runs_version:
            raise ValueError("Individual run data changed. Reload the profile comparison.")
    except (OSError, ValueError) as exc:
        st.warning(str(exc))
    else:
        if "job_description" in comparison:
            with st.expander("Workload measurement details"):
                st.write(str(comparison.job_description.iloc[0]))
        comparison["GPU setting"] = comparison.setting.map(setting_label)
        comparison["pareto_efficient"] = pareto_mask(comparison)
        lowest = comparison.loc[comparison.selected_energy_wh.idxmin()]
        fastest = comparison.loc[comparison.duration_s.idxmin()]
        full = comparison.loc[comparison.setting == "full"].iloc[0]
        st.markdown(f"**Lowest-energy setting: {setting_label(lowest.setting)}**")
        a, b = st.columns(2)
        render_comparison_metric(a, "Mean energy", lowest.selected_energy_wh,
                                 full.selected_energy_wh, "Wh", "Full speed")
        render_comparison_metric(b, "Mean runtime", lowest.duration_s,
                                 full.duration_s, "s", "Full speed")
        st.caption(f"Fastest measured mean: {quantity(fastest.duration_s)} s at "
                   f"{setting_label(fastest.setting)}. {len(comparison)} tested settings. "
                   "Both cards refer to the lowest-energy setting, not necessarily the fastest one. "
                   "Small differences may reflect measurement variability. "
                   "Error bars show mean ± one sample standard deviation.")
        a, b = st.columns(2)
        with a:
            st.subheader("Execution time")
            st.altair_chart(profile_chart(comparison, "duration_s", "duration_sd_s", "Seconds", "#38bdf8"), width="stretch")
        with b:
            st.subheader(energy_label(energy_mode))
            st.altair_chart(profile_chart(comparison, "selected_energy_wh", "selected_energy_sd_wh", "Wh", "#10b981"), width="stretch")
        with st.expander("Explore trade-offs, measurements and exports"):
            st.subheader("Trade-off: runtime vs. energy")
            efficient = comparison.loc[comparison.pareto_efficient, "GPU setting"].tolist()
            st.caption("Non-dominated settings by measured means only: " + ", ".join(efficient) +
                       ". Small differences may reflect run-to-run variability rather than a real advantage.")
            st.caption("Error bars: mean ± one sample standard deviation (SD).")
            scatter = alt.Chart(comparison).mark_circle(size=105, opacity=0.9).encode(
                x=alt.X("duration_s:Q", title="Runtime (s)", scale=alt.Scale(zero=False)),
                y=alt.Y("selected_energy_wh:Q", title="Energy (Wh)", scale=alt.Scale(zero=False)),
                color=alt.Color("GPU setting:N", title="GPU setting"),
                tooltip=["GPU setting:N", alt.Tooltip("duration_s:Q", title="Seconds", format=".1f"), alt.Tooltip("selected_energy_wh:Q", title="Wh", format=".3f"), alt.Tooltip("duration_sd_s:Q", title="Runtime SD (s)", format=".3f"), alt.Tooltip("selected_energy_sd_wh:Q", title="Energy SD (Wh)", format=".3f"), alt.Tooltip("pareto_efficient:N", title="Non-dominated by mean")],
            )
            runtime_errors = alt.Chart(comparison).mark_rule(color="#94a3b8", strokeWidth=2).encode(
                x=alt.X("duration_s_lower:Q", title="Runtime (s)", scale=alt.Scale(zero=False)),
                x2="duration_s_upper:Q",
                y=alt.Y("selected_energy_wh:Q", title="Energy (Wh)", scale=alt.Scale(zero=False)),
            )
            energy_errors = alt.Chart(comparison).mark_rule(color="#94a3b8", strokeWidth=2).encode(
                x=alt.X("duration_s:Q", title="Runtime (s)", scale=alt.Scale(zero=False)),
                y=alt.Y("selected_energy_wh_lower:Q", title="Energy (Wh)", scale=alt.Scale(zero=False)),
                y2="selected_energy_wh_upper:Q",
            )
            st.altair_chart((runtime_errors + energy_errors + scatter).properties(height=270), width="stretch")
            st.subheader("Difference from full speed")
            st.caption("Positive energy saving is beneficial; positive runtime change means slower execution. N/A if the reference energy is zero.")
            changes = comparison.melt(id_vars="GPU setting", value_vars=["energy_saving_pct", "runtime_change_pct"], var_name="Metric", value_name="Percent")
            changes["Metric"] = changes.Metric.map({"energy_saving_pct": "Energy saving", "runtime_change_pct": "Runtime change"})
            grouped = alt.Chart(changes).mark_bar(cornerRadiusEnd=2).encode(
                x=alt.X("GPU setting:N", sort=comparison["GPU setting"].tolist(), title=None, axis=alt.Axis(labelAngle=-25, labelOverlap=False)),
                xOffset="Metric:N",
                y=alt.Y("Percent:Q", title="Change (%)", stack=None),
                color=alt.Color("Metric:N", scale=alt.Scale(domain=["Energy saving", "Runtime change"], range=["#10b981", "#38bdf8"]), title=None),
                tooltip=["GPU setting:N", "Metric:N", alt.Tooltip("Percent:Q", format=".2f")],
            ).properties(height=290)
            st.altair_chart(grouped, width="stretch")
            display = comparison[[c for c in ["setting", "clock_mhz", "n_runs", "duration_s", "duration_sd_s", "energy_wh", "energy_sd_wh", "above_idle_wh", "above_idle_sd_wh", "selected_energy_wh", "selected_energy_sd_wh", "energy_saving_pct", "runtime_change_pct", "pareto_efficient"] if c in comparison]]
            display_labels = {"setting": "GPU setting", "clock_mhz": "Clock (MHz)", "n_runs": "Runs", "duration_s": "Runtime (s)", "duration_sd_s": "Runtime SD (s)", "energy_wh": "Wall (Wh)", "energy_sd_wh": "Wall SD (Wh)", "above_idle_wh": "Above idle (Wh)", "above_idle_sd_wh": "Above-idle SD (Wh)", "selected_energy_wh": "Selected energy (Wh)", "selected_energy_sd_wh": "Selected energy SD (Wh)", "energy_saving_pct": "Energy saving (%)", "runtime_change_pct": "Runtime change (%)", "pareto_efficient": "Non-dominated by mean"}
            display_ui = display.assign(setting=display.setting.map(setting_label)).rename(columns=display_labels)
            st.dataframe(display_ui.round(3), hide_index=True)
            csv_button("Download profile comparison", display.assign(job=job, energy_basis=energy_mode,
                       **source.metadata(job), profile_sha256=source_hash(profile_path, profile_version),
                       runs_file=runs_path.name, runs_sha256=runs_sha256, pareto_basis="measured_means"),
                       f"gpu_profile_comparison_{source_id}.csv", "profile_csv")



def render_simulation_tab(market, source, profiles, market_version, profile_version):
    source_id, profile_path = source.id, source.path
    jobs = sorted(profiles.job.unique())
    start, end = market.index[0].date(), market.index[-1].date()
    st.header("Historical scheduling comparison")
    st.markdown("**Can a different start time or GPU setting improve the outcome?**")
    st.caption(f"Selected configuration: {source.label} · LLM workloads: {source.llm_model}")
    st.caption("Choose a workload and deadline, then compare six scheduling strategies on historical data.")
    profile_kind = "measured"
    active_version = profile_version
    if source_id == "pc-1":
        profile_kind = st.radio("How would you like to define the job?", ["measured", "estimated", "benchmark"],
                                format_func={"measured": "Use a measured workload", "estimated": "Estimate a new LLM job",
                                             "benchmark": "Use a sample measurement"}.__getitem__,
                                horizontal=True, key="profile_kind",
                                help="Use a measured experiment, estimate from token counts, or use a previously measured sample.")
    else:
        st.caption("New-job estimates are calibrated for PC-1 only. PC-2 supports measured workloads.")
    if profile_kind == "estimated":
        try:
            profiler_model, active_version = model_data(MODEL_PATH, file_version(MODEL_PATH))
            validate_calibration(profiler_model)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.error(f"Job profiler could not be loaded: {exc}")
            return
        st.info(f"Estimate a custom batch on {source.label} ({source.llm_model}). "
                "This does not run the model or control the GPU.")
    elif profile_kind == "benchmark":
        benchmark = load_uploaded_benchmark()
        if benchmark is None or not confirm_configuration(benchmark, source):
            return
        active_version = benchmark["benchmark_sha256"]
    with st.expander("How do the six strategies differ?"):
        st.markdown("| Strategy | Decision |\n|---|---|\n" + "\n".join(
            f"| {label} | {STRATEGY_EXPLANATIONS[key]} |" for key, label in STRATEGY_LABELS.items()))
    min_day = start + timedelta(days=1)
    max_day = end - timedelta(days=1)
    if max_day < min_day:
        st.warning("Insufficient historical market coverage.")
    else:
        # Estimated and benchmark controls need immediate feedback. Only the
        # run button starts a comparison. Measured controls retain their form.
        controls = (st.container() if profile_kind != "measured"
                    else st.form(f"simulation_controls_{source_id}_{profile_kind}"))
        with controls:
            left, right = st.columns(2)
            with left:
                with st.container(border=True):
                    st.markdown("**1 · Job**")
                    if profile_kind == "estimated":
                        sim_job = select_task()
                        prompt_tokens, request_count = job_inputs(profiler_model, sim_job)
                        size = 1  # The profiler already estimates the entire batch.
                    elif profile_kind == "benchmark":
                        sim_job = benchmark["benchmark_task"]
                        render_benchmark_inputs(benchmark, setting_label)
                        size = 1  # The benchmark already estimates the entire batch.
                    else:
                        sim_job = st.selectbox("Measured workload", jobs, format_func=job_label,
                                               key=f"sim_job_{source_id}", help="Select a measured job from the chosen laptop.")
                        size = st.number_input("Copies of measured workload", 1, 100, 1,
                                               help="Repeat the measured workload with linearly scaled runtime and energy.")
            with right:
                with st.container(border=True):
                    st.markdown("**2 · Time window**")
                    dates = st.columns(2)
                    first_day = dates[0].date_input("First arrival date", max(min_day, max_day - timedelta(days=6)), min_value=min_day, max_value=max_day,
                                                   help="First historical day on which the job arrives.")
                    last_day = dates[1].date_input("Last arrival date", max_day, min_value=min_day, max_value=max_day,
                                                  help="Last historical day, inclusive.")
                    st.caption("One job per day. The default covers up to seven historical days.")
                    hours = st.columns(2)
                    arrival_hour = hours[0].number_input("Arrival hour (local)", 0, 23, 18,
                                                         help="Hour when the job becomes available to run.")
                    window_hours = hours[1].number_input("Time until deadline (hours)", 0.25, 24.0, 14.0, step=0.25,
                                                        help="Maximum time from arrival to completion, including overnight windows.")
                with st.container(border=True):
                    st.markdown("**3 · Goal**")
                    objective = st.selectbox("Objective", list(OBJECTIVE_LABELS), format_func=OBJECTIVE_LABELS.__getitem__,
                                             help="Choose what the scheduler tries to minimize.")
                    st.caption("Choose the main goal. The combined goal also uses the carbon price in advanced settings.")
            with st.expander("Advanced", expanded=False):
                st.markdown("**Energy and carbon assumptions**")
                energy_cols = st.columns(2)
                energy = energy_cols[0].radio("Energy basis", list(ENERGY_LABELS), format_func=energy_label,
                                             key="sim_energy", help="Above-idle excludes the laptop's baseline consumption.")
                carbon_info = energy_cols[1].selectbox("Carbon information at arrival", list(CARBON_LABELS),
                                                       format_func=CARBON_LABELS.__getitem__,
                                                       help="Use recent licensed-generation patterns or the published generation plan.")
                carbon_price = st.number_input("Carbon price (TRY/kg CO₂, combined only)", min_value=0.0, value=5.0,
                                               help="Weight assigned to estimated CO₂ when the combined objective is selected.")
                advanced = st.columns(3)
                step_min = advanced[0].selectbox("Candidate step (minutes)", [5, 15, 30, 60], index=1,
                                                 help="Time between candidate start times considered by the scheduler.")
                margin_pct = advanced[1].number_input("Runtime safety margin (%)", 0, 100, 0, step=5,
                                                       help="Extra runtime reserved during planning, without changing historical scoring duration.")
                plan_hour = advanced[2].number_input("Assumed KGÜP publication hour", 0, 23, 23,
                                                     help="Conservative local publication-hour assumption for the generation plan.")
            st.caption("Energy basis: " + energy_label(energy) + " · See Advanced to change assumptions.")
            benchmark_ready = (profile_kind != "benchmark"
                               or render_benchmark_availability(benchmark, energy, setting_label))
            submitted = (st.button("Run strategy comparison", type="primary", key=f"run_{profile_kind}_comparison",
                                   disabled=not benchmark_ready)
                         if profile_kind != "measured"
                         else st.form_submit_button("Run strategy comparison", type="primary"))
        if submitted:
            st.session_state.pop("comparison_result_v3", None)
            params = dict(job=sim_job, energy=energy, size=size, first_day=first_day, last_day=last_day, arrival_hour=arrival_hour, window_hours=window_hours, step_min=step_min, objective=objective, carbon_price=carbon_price if objective == "combined" else 0.0, carbon_info=carbon_info, plan_publish_hour=plan_hour, duration_margin=margin_pct/100)
            try:
                with st.spinner("Comparing scheduling strategies..."):
                    if profile_kind == "estimated":
                        rows = estimated_schedule_rows(profiler_model, active_version, sim_job, prompt_tokens, request_count, energy)
                        profile = estimated_schedule_profile(rows, energy)
                        provenance = dict(profile_source_id=source_id, gpu=source.gpu, llm_model=source.llm_model,
                                          model_file="src/job_profiler/co2re_job_model.json", model_sha256=active_version,
                                          prompt_tokens_per_request=prompt_tokens, request_count=request_count,
                                          output_cap=profiler_model["tasks"][sim_job]["output_cap"],
                                          output_method=profiler_model["tasks"][sim_job]["output_method"],
                                          estimated_rows=rows, profile_sha256=profile_fingerprint(rows),
                                          **calibration_metadata(sim_job, prompt_tokens, request_count))
                    elif profile_kind == "benchmark":
                        profile = benchmark_schedule_profile(benchmark["benchmark_rows"], energy)
                        provenance = dict(profile_source_id=source_id, gpu=source.gpu, llm_model=source.llm_model,
                                          **benchmark_provenance(benchmark, energy))
                    else:
                        profile = measured_schedule_profile(profile_path, profile_version, sim_job, energy, size)
                        provenance = dict(source.metadata(sim_job), profile_sha256=source_hash(profile_path, profile_version))
                    days, summary = calculate(market, market_version, profile, params)
                    if profile_kind == "estimated":
                        current_version = read_model(MODEL_PATH)[1]
                    elif profile_kind == "benchmark":
                        current_version = benchmark["benchmark_sha256"]  # Immutable bytes read from upload or local result.
                    else:
                        current_version = file_version(profile_path)
                metadata = dict(params, timezone="Europe/Istanbul", profile_kind=profile_kind, **provenance,
                                market_sha256=source_hash(MARKET_FILE, market_version))
                metadata["run_id"] = run_identifier(metadata)
                if (file_version(MARKET_FILE), current_version) != (market_version, active_version):
                    raise ValueError("Source data changed during the run. Run the comparison again.")
                st.session_state.comparison_result_v3 = (params, days, summary, market_version, active_version, source_id, metadata)
            except (ValueError, KeyError, OSError, ImportError, TypeError, OverflowError) as exc:
                st.error(f"Simulation could not run: {exc}")
        if "comparison_result_v3" in st.session_state and len(st.session_state.comparison_result_v3) == 7:
            params, days, summary, mv, pv, saved_source, metadata = st.session_state.comparison_result_v3
            if ((mv, pv, saved_source) != (market_version, active_version, source_id)
                    or metadata.get("profile_kind", "measured") != profile_kind
                    or (profile_kind == "estimated" and not set(CALIBRATION_FIELDS).issubset(metadata))):
                st.warning("Configuration or source data changed. Run the comparison again.")
            else:
                if profile_kind == "estimated":
                    job_description = (f"Estimated · {TASK_LABELS[params['job']]} · {metadata['request_count']} requests"
                                       f" × {metadata['prompt_tokens_per_request']} input tokens")
                    st.warning("These scheduling outcomes use predicted runtime and energy, not measurements of this job. Deadlines are simulated, not guaranteed.")
                    render_estimated_warnings(metadata)
                elif profile_kind == "benchmark":
                    job_description = (f"Benchmark estimate · {TASK_LABELS[params['job']]} · "
                                       f"{metadata['request_count']} requests")
                    st.warning("These outcomes use benchmark-based runtime and energy estimates. "
                               "Energy is inferred from reference-task power, not measured for this job. "
                               "Deadlines are simulated, not guaranteed. Benchmark overhead is excluded; these are not net savings.")
                else:
                    job_description = f"Measured · {job_label(params['job'])} × {params['size']}"
                st.caption(f"Results: {source.label} · {job_description} · {params['first_day']} to {params['last_day']} · {energy_label(params['energy'])} · {OBJECTIVE_LABELS[params['objective']]} · {CARBON_LABELS[params['carbon_info']]}")
                st.caption(f"Run ID: {metadata['run_id']} · Results remain tied to the last submitted parameters, not unsaved form edits.")
                objective_unit = "kg CO₂" if params["objective"] == "carbon" else "TRY"
                st.subheader("Strategy totals")
                st.caption(f"Goal: {OBJECTIVE_LABELS[params['objective']]} ({objective_unit}).")
                shown = summary.reset_index()
                shown["Strategy"] = shown.strategy.map(STRATEGY_LABELS)
                best = best_feasible_strategy(shown)
                metrics = [("cost_tl", "cost", "Electricity cost"),
                           ("carbon_kg", "carbon", "Estimated CO₂"),
                           ("energy_kwh", "energy", "Energy used")]
                scales = {field: result_scale(shown[field], metric) for field, metric, _ in metrics}
                baseline = shown.loc[shown.strategy == "immediate"].iloc[0]
                st.caption(f"Totals for {int(baseline.days)} simulated job arrivals "
                           f"({params['first_day']} to {params['last_day']}). "
                           "A historical sample, not a forecast of future savings.")
                if best is None:
                    st.warning("No non-oracle strategy met every deadline in this run.")
                else:
                    st.success(f"{best.Strategy} had the lowest historical simulation objective among strategies "
                               "that met every deadline, excluding the hindsight reference.")
                    st.markdown(f"**{best.Strategy} vs Immediate**")
                    st.caption("Green reductions and red increases compare simulated totals with the immediate-start baseline.")
                    cards = st.columns(4)
                    for card, (field, _, title) in zip(cards[:3], metrics):
                        factor, unit = scales[field]
                        render_comparison_metric(card, title, best[field] * factor,
                                                 baseline[field] * factor, unit, "Immediate")
                    with cards[3].container(border=True):
                        st.metric("Deadlines met", f"{int(best.days - best.missed)}/{int(best.days)}",
                                  help="Jobs completed within the requested window, out of simulated days.")
                        st.caption(f"Immediate: {int(baseline.days - baseline.missed)}/{int(baseline.days)}")
                        st.write("All simulated deadlines met")
                if shown.missed.gt(0).any():
                    st.warning("Some jobs missed deadlines. Their costs are still included in totals; do not treat those strategies as feasible recommendations.")
                with st.expander("Compare all six strategies", expanded=True):
                    columns = st.columns(3)
                    for column, (field, _, title) in zip(columns, metrics):
                        factor, unit = scales[field]
                        scaled = shown.assign(display_value=shown[field] * factor)
                        column.altair_chart(strategy_chart(scaled, "display_value", f"{title} ({unit})"), width="stretch")
                summary_ui = shown.assign(energy_wh=shown.energy_kwh * 1000, carbon_g=shown.carbon_kg * 1000)[["Strategy", "days", "missed", "cost_tl", "carbon_g", "energy_wh", "objective", "cost_tl_saving_pct", "carbon_kg_saving_pct", "energy_kwh_saving_pct", "objective_saving_pct"]].rename(columns={"days": "Days", "missed": "Missed", "cost_tl": "Cost (TRY)", "carbon_g": "CO₂ (g)", "energy_wh": "Energy (Wh)", "objective": "Objective", "cost_tl_saving_pct": "Cost saving (%)", "carbon_kg_saving_pct": "CO₂ saving (%)", "energy_kwh_saving_pct": "Energy saving (%)", "objective_saving_pct": "Objective saving (%)"})
                for field, label in (("cost_tl", "Cost saving (%)"), ("carbon_kg", "CO₂ saving (%)"),
                                     ("energy_kwh", "Energy saving (%)"), ("objective", "Objective saving (%)")):
                    if baseline[field] <= 0:
                        summary_ui[label] = float("nan")
                with st.expander("Strategy totals and percentages (table)"):
                    st.dataframe(summary_ui.rename(columns={"Objective": f"Objective ({objective_unit})"}).round(4), hide_index=True)
                    st.caption("Savings are relative to Immediate; negative values are increases. "
                               "Percentages are unavailable for non-positive baselines.")
                st.subheader("Daily scheduling decisions")
                chosen = st.selectbox("Arrival date in results", sorted(days.day.unique()), key=f"result_day_{metadata['run_id']}")
                daily = days.loc[days.day == chosen].copy()
                daily["strategy"] = daily.strategy.map(STRATEGY_LABELS)
                deadline = pd.Timestamp(chosen, tz="Europe/Istanbul") + pd.Timedelta(hours=params["arrival_hour"] + params["window_hours"])
                daily["deadline"] = deadline
                arrival = pd.Timestamp(chosen, tz="Europe/Istanbul") + pd.Timedelta(hours=params["arrival_hour"])
                # Use elapsed hours for the chart to avoid browser timezone conversion.
                timeline = daily.assign(start_h=(daily.start - arrival).dt.total_seconds()/3600, end_h=(daily.end - arrival).dt.total_seconds()/3600, start_local=daily.start.dt.strftime("%d %b %H:%M:%S"), end_local=daily.end.dt.strftime("%d %b %H:%M:%S"), GPU=daily.setting.map(setting_label))
                base = alt.Chart(timeline).encode(y=alt.Y("strategy:N", sort=STRATEGY_ORDER, title=None))
                colors = alt.Color("strategy:N", scale=alt.Scale(domain=STRATEGY_ORDER, range=STRATEGY_COLORS), legend=None)
                tips = [alt.Tooltip("strategy:N", title="Strategy"), "GPU:N", alt.Tooltip("start_local:N", title="Local start"), alt.Tooltip("end_local:N", title="Local end"), alt.Tooltip("deadline_met:N", title="Deadline met")]
                time_domain = [0, max(float(params["window_hours"]), float(timeline.end_h.max()))]
                bars = base.mark_bar(size=14).encode(x=alt.X("start_h:Q", title="Hours after arrival", scale=alt.Scale(domain=time_domain)), x2="end_h:Q", color=colors, tooltip=tips)
                points = base.mark_point(filled=True, size=55).encode(x="start_h:Q", color=colors, tooltip=tips)
                limit = alt.Chart(pd.DataFrame({"deadline_h": [params["window_hours"]]})).mark_rule(color="#f59e0b", strokeDash=[5, 4], strokeWidth=2).encode(x="deadline_h:Q", tooltip=[alt.Tooltip("deadline_h:Q", title="Deadline (hours after arrival)")])
                if best is not None:
                    decision = daily.loc[daily.strategy == best.Strategy].iloc[0]
                    st.markdown(f"**{best.Strategy}:** start {decision.start:%d %b %H:%M:%S}, "
                                f"finish {decision.end:%d %b %H:%M:%S}, "
                                f"{setting_label(decision.setting)}.")
                    st.caption("The best strategy above is selected over the whole date range. "
                               "It need not win on every individual day. The dotted guide in the charts marks its start.")
                st.caption(f"Arrival {arrival:%d %b %H:%M} · deadline {deadline:%d %b %H:%M}. "
                           "Dots show start times even when the jobs are too short to see clearly.")
                st.altair_chart((bars + points + limit).properties(height=235), width="stretch")
                st.markdown("**Price and carbon during this time window**")
                st.caption("The scheduler compares the full execution interval and GPU settings, not just the cheapest hour. "
                           "Arrival-time signals guide decisions; hindsight is used for scoring.")
                context_profile = submitted_profile(source, profile_version, params, metadata)
                context = context_data(market, market_version, context_profile, chosen, params)
                context["Local hour"] = context.timestamp.dt.strftime("%d %b %H:%M")
                a, b = st.columns(2)
                for column, fields, title in ((a, ["price_at_arrival", "price_actual"], "Price (TRY/kWh)"),
                                               (b, ["carbon_at_arrival", "carbon_actual"], "CO₂ indicator (kg/kWh)")):
                    signals = context[["hours_after_arrival", "Local hour", *fields]].rename(columns={fields[0]: "At arrival", fields[1]: "Hindsight (scoring)"})
                    signals = signals.melt(id_vars=["hours_after_arrival", "Local hour"], var_name="Series", value_name="Value")
                    chart = alt.Chart(signals).mark_line(interpolate="step-after", point=True).encode(
                        x=alt.X("hours_after_arrival:Q", title="Hours after arrival",
                                scale=alt.Scale(domain=time_domain)),
                        y=alt.Y("Value:Q", title=title),
                        color=alt.Color("Series:N", scale=alt.Scale(domain=["At arrival", "Hindsight (scoring)"], range=["#38bdf8", "#64748b"]), title=None),
                        tooltip=["Local hour:N", "Series:N", alt.Tooltip("Value:Q", format=".5g")],
                    ).properties(height=250)
                    if best is not None:
                        start_h = timeline.loc[timeline.strategy == best.Strategy, "start_h"].iloc[0]
                        guide = alt.Chart(pd.DataFrame({"start_h": [start_h]})).mark_rule(
                            color="#f59e0b", strokeDash=[3, 3], strokeWidth=2,
                        ).encode(x=alt.X("start_h:Q", scale=alt.Scale(domain=time_domain)),
                                 tooltip=[alt.Tooltip("start_h:Q", title="Selected strategy start (hours)")])
                        chart = chart + guide
                    column.altair_chart(chart, width="stretch")
                st.caption("Each point describes the corresponding hourly interval. The final interval may be only partly inside the deadline window.")
                # Preserve timezone in CSV; render local timestamps explicitly in the table.
                for col in ("start", "end", "deadline"):
                    daily[col] = daily[col].dt.strftime("%Y-%m-%d %H:%M:%S")
                daily_ui = daily.assign(setting=daily.setting.map(setting_label), energy_wh=daily.energy_kwh*1000, carbon_g=daily.carbon_kg*1000).drop(columns=["energy_kwh", "carbon_kg"]).rename(columns={"day": "Arrival date", "strategy": "Strategy", "start": "Start (local)", "end": "End (local)", "setting": "GPU setting", "duration_s": "Runtime (s)", "cost_tl": "Cost (TRY)", "carbon_g": "CO₂ (g)", "energy_wh": "Energy (Wh)", "objective": "Objective", "deadline_met": "Deadline met", "deadline": "Deadline (local)"})
                st.dataframe(daily_ui[["Strategy", "Start (local)", "End (local)", "GPU setting", "Deadline met"]],
                             hide_index=True)
                with st.expander("Daily results (all metrics)"):
                    st.dataframe(daily_ui.rename(columns={"Objective": f"Objective ({objective_unit})"}).round(5), hide_index=True)
                if profile_kind == "estimated":
                    render_estimated_preview(metadata["estimated_rows"], metadata, setting_label)
                elif profile_kind == "benchmark":
                    render_benchmark_preview(metadata, params["energy"], setting_label)
                with st.expander("Submitted parameters and data fingerprints"):
                    st.json(json.loads(json.dumps(metadata, default=str)), expanded=False)
                a, b, c = st.columns(3)
                export_identity = {"run_id": metadata["run_id"], "profile_source_id": source_id, "profile_kind": profile_kind}
                if profile_kind == "estimated":
                    export_identity.update(prompt_tokens_per_request=metadata["prompt_tokens_per_request"],
                                           request_count=metadata["request_count"], **calibration_export(metadata))
                elif profile_kind == "benchmark":
                    export_identity.update(energy_basis=params["energy"], **benchmark_export(metadata))
                suffix = f"{source_id}_{metadata['run_id']}"
                with a:
                    csv_button("Download daily results", days.assign(**export_identity), f"simulation_days_{suffix}.csv", "days_csv")
                with b:
                    csv_button("Download strategy summary", summary.reset_index().assign(**export_identity), f"simulation_summary_{suffix}.csv", "summary_csv")
                with c:
                    st.download_button("Download run parameters", json.dumps(metadata, default=str, indent=2), f"simulation_params_{suffix}.json", "application/json", key="params_json")
                st.caption("Exports use the simulation engine's units (kWh, kg, TRY).")

def render_glossary():
    with st.expander("Glossary"):
        st.markdown("""
| Term | Meaning |
|---|---|
| PTF / day-ahead price | Wholesale price of electricity for an hour, shown in TRY/MWh. |
| Carbon intensity | Estimated average CO₂ emissions per kWh of electricity. |
| KGÜP | Published day-ahead generation plan used to estimate carbon intensity. |
| Persistence forecast | Repeat the same-hour pattern from recent available data. |
| GPU clock | GPU operating frequency in MHz; it can affect runtime and energy. |
| Token | A unit of text used by a language model; not necessarily a whole word. |
| Estimated profile | Predicted duration and energy at each setting, rather than a new physical measurement. |
| Above-idle energy | Energy added by the job, above the laptop's idle baseline. |
| Total wall energy | All electricity drawn by the laptop during the job. |
| Standard deviation (SD) | Spread across repeated measurements, not a confidence interval. |
| Non-dominated / Pareto | No tested setting has both a lower or equal mean runtime and mean energy, with at least one strictly lower. |
| Oracle / hindsight | A reference strategy using historical actual data unavailable at arrival. |
        """)


def render_assumptions():
    with st.expander("Assumptions & limits", expanded=False):
        st.markdown("""
**Market and carbon data**

- Prices are wholesale day-ahead prices, not consumer bills. Carbon intensity is a historical estimate of average grid emissions, not marginal emissions or verified avoided CO₂.
- KGÜP planned values start in 2023; missing values are not filled in the market display. At arrival, the scheduler uses published price information and either recent licensed-generation patterns or the published generation plan; it falls back to same-hour persistence where required. The assumed KGÜP publication hour (default 23:00 local time) is conservative, not a verified first-publication time.

**Measurements**

- PC-1 and PC-2 have different GPU and LLM configurations; this is not an isolated GPU benchmark. GPU clock locking is not direct watt-based power capping. No extrapolation to unmeasured hardware or models.
- Above-idle assumes the laptop is on anyway; wall energy includes all consumption while the job runs. Above-idle SD is computed from individual runs, not wall-energy SD.
- Error bars are mean ± one sample SD, not confidence intervals. With only a few repeats, overlapping bars do not establish equivalence and non-overlapping bars do not establish statistical significance. Non-dominated labels use measured means only.

**Job estimation**

- The saved profiler is calibrated for PC-1 and its Qwen3.5-9B model only. Equal-sized sequential requests use learned output lengths and measured average power. Predictions at other batch sizes require independent validation. No automatic tokenization or document splitting is performed.
- Batch sizes that differ from the measured task size have not been independently validated. Matching that size does not reproduce the heterogeneous measured prompts.
- Input lengths outside the task's measured prompt range are extrapolations; being within the context limit does not imply measured accuracy. Even within the measured range, new documents and batch sizes are not guaranteed to have the same accuracy.
- Token-based estimates have no measured sample SD. Output-limit runtime is an estimate, not a deadline guarantee. The scheduler uses expected duration with the selected safety margin; historical cost/carbon estimates are not physical validation.
- Imported quick benchmarks use point estimates and display the reported statistical intervals separately. The file does not authenticate the hardware or model; use only matching PC-1 benchmarks. The sample is extra work, and its elapsed time, energy, cost and carbon are excluded from historical comparisons.

**Historical scheduling**

- One job per day; linear scaling of measured workload duration and energy, uniform energy over runtime, and one decision at arrival (no later re-planning). This is a research simulation, not live job execution or GPU control.
- The combined objective is electricity cost (TRY) + carbon price (TRY/kg CO₂) × estimated CO₂ (kg). Strategies may trade one metric against another.
- Non-oracle strategies use arrival-time information; historical actual data is used to score decisions. Oracle uses hindsight with the same duration margin as the other strategies and is not deployable. Historical totals are not guarantees of future savings.
- Missed deadlines remain in totals; only strategies meeting every deadline qualify for the highlighted outcome. Missing savings percentages indicate a zero baseline or an undefined comparison. Result exports remain tied to the last submitted parameters.
        """)


def render_welcome():
    st.title("CO₂RE")
    st.markdown("### GPU jobs, at the right time and speed")
    st.write("Electricity prices and the carbon intensity of the grid change throughout the day. "
             "A GPU job that can wait may cost less or use electricity with lower estimated carbon emissions "
             "if it starts later or runs at a different GPU speed.")
    st.write("CO₂RE lets you compare those choices while keeping a deadline in mind.")
    st.divider()
    columns = st.columns(3)
    for column, heading, description in zip(
        columns,
        ["Electricity market", "GPU measurements", "Scheduling comparison"],
        ["See when electricity was cheaper or the grid cleaner.",
         "Compare measured execution time and energy at different GPU speeds.",
         "Choose a job and deadline, then compare scheduling strategies using historical data."],
    ):
        with column.container(border=True):
            st.subheader(heading)
            st.write(description)
            
    if st.button("Get started", key="dashboard_start", type="primary"):
        st.session_state["dashboard_started"] = True
        st.rerun()


def main():
    st.set_page_config(page_title="CO₂RE | Energy-aware GPU scheduling", layout="wide")
    if not st.session_state.get("dashboard_started", False):
        render_welcome()
        return
    st.title("CO₂RE")
    st.caption("Historical GPU scheduling research · no live GPU control or job execution")
    st.sidebar.header("CO₂RE · Research data")
    source_id = st.sidebar.selectbox("Measured configuration", list(PROFILE_SOURCES),
                                     format_func=lambda value: f"{PROFILE_SOURCES[value].gpu} ({value.upper()})",
                                     help="Choose the laptop whose measured workloads and GPU settings are used in both analysis tabs.")
    source = PROFILE_SOURCES[source_id]
    st.sidebar.caption(f"Measured LLM: {source.llm_model}")
    st.sidebar.caption("PC-1 and PC-2 identify two different measured laptop/model setups.")
    try:
        market_version = file_version(MARKET_FILE)
        profile_version = file_version(source.path)
        market = market_data(market_version)
        profiles = profiles_data(source.path, profile_version)
    except (OSError, ValueError, ImportError, KeyError, IndexError) as exc:
        st.error(f"Required data could not be loaded: {exc}")
        st.stop()
    st.sidebar.caption(f"Historical coverage: {market.index[0].date()} → {market.index[-1].date()}")
    st.sidebar.metric("Measured workloads", profiles.job.nunique())
    st.sidebar.caption("All times are local to Türkiye (Europe/Istanbul).")

    market_tab, gpu_tab, simulation_tab = st.tabs(["Market data", "GPU profiles", "Scheduling comparison"], default="Scheduling comparison", key="dashboard_tabs")
    with market_tab:
        render_market_tab(market)
    with gpu_tab:
        render_gpu_tab(source, profiles, profile_version)
    with simulation_tab:
        render_simulation_tab(market, source, profiles, market_version, profile_version)
    st.divider()
    render_glossary()
    render_assumptions()


if __name__ == "__main__":
    main()
