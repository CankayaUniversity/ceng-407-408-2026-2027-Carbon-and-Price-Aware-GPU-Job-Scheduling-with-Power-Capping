"""CO₂RE historical research dashboard using the shared simulation engine."""
from __future__ import annotations
from datetime import timedelta
import hashlib
import json
import altair as alt
import pandas as pd
import streamlit as st
from data_loader import MARKET_FILE, load_market_data
from profile_sources import PROFILE_SOURCES, add_profile_uncertainty, file_version, load_measured_profiles, pareto_mask, run_identifier
from profile_analysis import compare_profiles
from simulation_adapter import decision_context, load_market, load_profile, run_comparison

st.set_page_config(page_title="CO₂RE | Energy-aware GPU scheduling", layout="wide")

@st.cache_data(show_spinner=False)
def market_data(version):
    return load_market_data()

@st.cache_data(show_spinner=False)
def simulation_market(version):
    return load_market()

@st.cache_data(show_spinner=False)
def profiles_data(path, version):
    return load_measured_profiles(path)

@st.cache_data(show_spinner=False)
def calculate(version, profile_path, profile_version, **params):
    market = simulation_market(version)
    profile = load_profile(params.pop("job"), params.pop("energy"), params.pop("size"), path=profile_path)
    return run_comparison(market, profile, **params)


@st.cache_data(show_spinner=False)
def context_data(version, profile_path, profile_version, day, params):
    profile = load_profile(params["job"], params["energy"], params["size"], path=profile_path)
    return decision_context(simulation_market(version), profile, day=day,
                            **{key: params[key] for key in ("arrival_hour", "window_hours",
                                                           "carbon_info", "plan_publish_hour")})


@st.cache_data(show_spinner=False)
def source_hash(path, version):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_button(label, frame, filename, key):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8"), filename, "text/csv", key=key)

st.title("CO₂RE")
st.markdown("**Carbon- and Price-Aware GPU Job Scheduling with Power Capping**")
st.caption("Çankaya University · Computer Engineering · CENG 407–408")
st.info("Historical research prototype — explores measured GPU workloads and compares scheduling strategies. No live GPU control or job execution.")
st.sidebar.header("CO₂RE · Research data")
source_id = st.sidebar.selectbox("Measured configuration", list(PROFILE_SOURCES),
                                 format_func=lambda value: PROFILE_SOURCES[value].label)
source = PROFILE_SOURCES[source_id]
profile_path = source.path
st.sidebar.caption(f"LLM workloads: {source.llm_model}")
st.sidebar.caption("This selection applies to GPU profiles and scheduling. The PCs use different LLM models; this is not an isolated GPU benchmark.")
try:
    market_version = file_version(MARKET_FILE)
    profile_version = file_version(profile_path)
    market = market_data(market_version)
    profiles = profiles_data(profile_path, profile_version)
except (OSError, ValueError, ImportError) as exc:
    st.error(f"Required data could not be loaded: {exc}")
    st.stop()
start = market.timestamp.min().date()
end = market.timestamp.max().date()
jobs = sorted(profiles.job.unique())
ENERGY_LABELS = {"marginal": "Above-idle energy", "wall": "Total wall energy"}
STRATEGY_LABELS = {"immediate": "Immediate", "night_rule": "Night rule", "time_only": "Time only", "clock_only": "Clock only", "joint": "Joint", "oracle": "Oracle (hindsight)"}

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
        x=alt.X("GPU setting:N", sort=frame["GPU setting"].tolist(), title=None, axis=alt.Axis(labelAngle=0)),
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


def energy_label(value):
    return ENERGY_LABELS[value]

def job_label(value):
    return {"llm_classify_480": "LLM classification · 480 requests", "llm_summarize_120": "LLM summarization · 120 requests", "llm_synth_32": "LLM synthetic generation · 32 requests"}.get(value, value)

st.sidebar.caption(f"{start} → {end}")
st.sidebar.metric("Measured workloads", len(jobs))
st.sidebar.caption("Türkiye local time · Europe/Istanbul")
st.sidebar.caption("Measured clock settings · no live GPU control")
st.sidebar.divider()
st.sidebar.markdown("**Explore the prototype**")
st.sidebar.caption("1. Market data — inspect prices and carbon intensity.\n\n2. GPU profiles — compare measured settings.\n\n3. Scheduling — compare six historical strategies.")
market_tab, gpu_tab, simulation_tab = st.tabs(["Market data", "GPU profiles", "Scheduling comparison"])
with market_tab:
    st.header("Electricity market overview")
    selected = st.date_input("Historical date", end, min_value=start, max_value=end, key="market_date")
    day = market.loc[market.timestamp.dt.date == selected].copy()
    if day.empty:
        st.warning("No observations for this date.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Hourly observations", len(day))
        c2.metric("Lowest PTF (TRY/MWh)", f"{day.ptf_try.min():,.2f}")
        c3.metric("Lowest actual CI (kg/kWh)", f"{day.ci.min():.3f}")
        st.subheader("Day-ahead electricity price")
        price_chart = alt.Chart(day.assign(hour=day.timestamp.dt.hour)).mark_line(color="#38bdf8", point=True).encode(
            x=alt.X("hour:Q", title="Local hour (00–23)", scale=alt.Scale(domain=[0, 23], nice=False), axis=alt.Axis(values=list(range(0, 24, 2)) + [23], format="02d")),
            y=alt.Y("ptf_try:Q", title="TRY/MWh"),
            tooltip=[alt.Tooltip("hour:Q", title="Local hour", format="02d"), alt.Tooltip("ptf_try:Q", title="Price (TRY/MWh)", format=".2f")],
        ).properties(height=260)
        st.altair_chart(price_chart, use_container_width=True)
        st.subheader("Planned vs. actual carbon intensity")
        carbon = day.set_index("timestamp")[["ci"]].rename(columns={"ci": "Actual (estimated average)"})
        if "ci_planned" in day and day.ci_planned.notna().any():
            carbon["KGÜP planned"] = day.set_index("timestamp").ci_planned
            paired = day.dropna(subset=["ci_planned", "ci"])
            st.metric("Mean absolute difference (kg/kWh)", f"{(paired.ci_planned - paired.ci).abs().mean():.3f}")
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
        st.altair_chart(carbon_chart, use_container_width=True)
        st.caption("Historical, average operational grid intensity; not marginal emissions or measured avoided CO₂.")
        with st.expander("Hourly source data"):
            columns = [c for c in ["timestamp", "ptf_try", "ci", "ci_planned", "ci_licensed_only"] if c in day]
            st.dataframe(day[columns], hide_index=True)
            csv_button("Download hourly data", day[columns], "market_day.csv", "market_csv")

with gpu_tab:
    st.header("Measured GPU workload comparison")
    st.caption(f"{source.label} · LLM workloads: {source.llm_model}")
    a, b = st.columns(2)
    job = a.selectbox("Workload", jobs, format_func=job_label, key=f"profile_job_{source_id}")
    energy_mode = b.radio("Energy accounting", list(ENERGY_LABELS), format_func=energy_label, horizontal=True, key="profile_energy")
    st.caption("Above-idle assumes the laptop is on anyway; total wall energy includes all consumption during the job.")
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
            st.caption(str(comparison.job_description.iloc[0]))
        comparison["GPU setting"] = comparison.setting.map(setting_label)
        comparison["pareto_efficient"] = pareto_mask(comparison)
        lowest = comparison.loc[comparison.selected_energy_wh.idxmin()]
        fastest = comparison.loc[comparison.duration_s.idxmin()]
        c1, c2, c3 = st.columns(3)
        c1.metric("Tested settings", len(comparison))
        c2.metric("Lowest mean energy", f"{lowest.selected_energy_wh:.3f} Wh", help=setting_label(lowest.setting))
        c3.metric("Shortest mean runtime", f"{fastest.duration_s:.1f} s", help=setting_label(fastest.setting))
        st.caption(f"Lowest mean energy: {setting_label(lowest.setting)} · Fastest mean: {setting_label(fastest.setting)}")
        if pd.notna(lowest.energy_saving_pct):
            st.info(f"Compared with full speed, {setting_label(lowest.setting)} changes energy by a saving of {lowest.energy_saving_pct:.1f}% and runtime by {lowest.runtime_change_pct:+.1f}%. These are measured workload averages.")
        a, b = st.columns(2)
        with a:
            st.subheader("Execution time")
            st.altair_chart(profile_chart(comparison, "duration_s", "duration_sd_s", "Seconds", "#38bdf8"), use_container_width=True)
        with b:
            st.subheader(energy_label(energy_mode))
            st.altair_chart(profile_chart(comparison, "selected_energy_wh", "selected_energy_sd_wh", "Wh", "#10b981"), use_container_width=True)
        st.subheader("Trade-off: runtime vs. energy")
        efficient = comparison.loc[comparison.pareto_efficient, "GPU setting"].tolist()
        st.caption("Non-dominated settings by measured means only: " + ", ".join(efficient) +
                   ". Small differences may reflect run-to-run variability rather than a real advantage.")
        st.caption("Error bars show mean ± one sample standard deviation (SD), not confidence intervals. "
                   "Only a few repeats are available; overlapping bars do not establish equivalence, "
                   "and non-overlapping bars do not establish statistical significance.")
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
        st.altair_chart((runtime_errors + energy_errors + scatter).properties(height=270), use_container_width=True)
        st.subheader("Difference from full speed")
        st.caption("Positive energy saving is beneficial; positive runtime change means slower execution. N/A if the reference energy is zero.")
        changes = comparison.melt(id_vars="GPU setting", value_vars=["energy_saving_pct", "runtime_change_pct"], var_name="Metric", value_name="Percent")
        changes["Metric"] = changes.Metric.map({"energy_saving_pct": "Energy saving", "runtime_change_pct": "Runtime change"})
        grouped = alt.Chart(changes).mark_bar(cornerRadiusEnd=2).encode(
            x=alt.X("GPU setting:N", sort=comparison["GPU setting"].tolist(), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="Metric:N",
            y=alt.Y("Percent:Q", title="Change (%)", stack=None),
            color=alt.Color("Metric:N", scale=alt.Scale(domain=["Energy saving", "Runtime change"], range=["#10b981", "#38bdf8"]), title=None),
            tooltip=["GPU setting:N", "Metric:N", alt.Tooltip("Percent:Q", format=".2f")],
        ).properties(height=290)
        st.altair_chart(grouped, use_container_width=True)
        display = comparison[[c for c in ["setting", "clock_mhz", "n_runs", "duration_s", "duration_sd_s", "energy_wh", "energy_sd_wh", "above_idle_wh", "above_idle_sd_wh", "selected_energy_wh", "selected_energy_sd_wh", "energy_saving_pct", "runtime_change_pct", "pareto_efficient"] if c in comparison]]
        display_labels = {"setting": "GPU setting", "clock_mhz": "Clock (MHz)", "n_runs": "Runs", "duration_s": "Runtime (s)", "duration_sd_s": "Runtime SD (s)", "energy_wh": "Wall (Wh)", "energy_sd_wh": "Wall SD (Wh)", "above_idle_wh": "Above idle (Wh)", "above_idle_sd_wh": "Above-idle SD (Wh)", "selected_energy_wh": "Selected energy (Wh)", "selected_energy_sd_wh": "Selected energy SD (Wh)", "energy_saving_pct": "Energy saving (%)", "runtime_change_pct": "Runtime change (%)", "pareto_efficient": "Non-dominated by mean"}
        display_ui = display.assign(setting=display.setting.map(setting_label)).rename(columns=display_labels)
        st.dataframe(display_ui.round(3), hide_index=True)
        csv_button("Download profile comparison", display.assign(job=job, energy_basis=energy_mode,
                   **source.metadata(job), profile_sha256=source_hash(profile_path, profile_version),
                   runs_file=runs_path.name, runs_sha256=runs_sha256, pareto_basis="measured_means"),
                   f"gpu_profile_comparison_{source_id}.csv", "profile_csv")
        st.caption("Clock locking (MHz), not direct watt-based power capping. Pareto labels use means only. Above-idle SD is computed from individual runs, not wall-energy SD.")

with simulation_tab:
    st.header("Historical scheduling comparison")
    st.caption(f"Selected measured configuration: {source.label} · LLM workloads: {source.llm_model}")
    st.caption("Uses the shared simulation engine. One job per day; six strategies see identical workload and deadline conditions. Oracle uses hindsight and is not deployable.")
    with st.expander("How do the six strategies differ?"):
        st.markdown("""
| Strategy | Decision |
|---|---|
| Immediate | Run at arrival, full speed (baseline). |
| Night rule | Aim for 02:00 at full speed; fall back if it cannot fit. |
| Time only | Optimize start time at full speed. |
| Clock only | Optimize GPU setting at arrival. |
| Joint | Optimize both start time and GPU setting. |
| Oracle | Optimize both with hindsight; reference only. |

The objective guides decisions using information available at arrival (except Oracle). Results are scored using historical actual prices and estimated average carbon intensity. A strategy with a lower cost can have a higher carbon indicator.
        """)
    min_day = start + timedelta(days=1)
    max_day = end - timedelta(days=1)
    if max_day < min_day:
        st.warning("Insufficient historical market coverage.")
    else:
        with st.form(f"simulation_controls_{source_id}"):
            a, b, c = st.columns(3)
            with a:
                first_day = st.date_input("First arrival date", max_day, min_value=min_day, max_value=max_day)
                last_day = st.date_input("Last arrival date", max_day, min_value=min_day, max_value=max_day)
                sim_job = st.selectbox("Measured workload", jobs, format_func=job_label, key=f"sim_job_{source_id}")
                size = st.number_input("Copies of measured workload", 1, 100, 1, help="Linearly scales measured energy and runtime; not additional measured runs.")
            with b:
                arrival_hour = st.number_input("Arrival hour (local)", 0, 23, 18)
                window_hours = st.number_input("Time until deadline (hours)", 0.25, 24.0, 14.0, step=0.25, help="14 hours from 18:00 ends at 08:00 the following day.")
                step_min = st.selectbox("Candidate step (minutes)", [5, 15, 30, 60], index=1)
                margin_pct = st.number_input("Runtime safety margin (%)", 0, 100, 0, step=5, help="Extra time reserved in planning; actual historical scoring uses measured runtime.")
            with c:
                energy = st.radio("Energy basis", list(ENERGY_LABELS), format_func=energy_label, key="sim_energy")
                objective = st.selectbox("Objective", ["cost", "carbon", "combined"], format_func=lambda x: {"cost": "Minimize electricity cost", "carbon": "Minimize estimated CO₂", "combined": "Cost + priced CO₂"}[x])
                carbon_price = st.number_input("Carbon price (TRY/kg CO₂, combined only)", min_value=0.0, value=5.0)
                carbon_info = st.selectbox("Carbon information at arrival", ["naive", "planned"], format_func=lambda x: {"naive": "Persistence forecast (naive)", "planned": "Published KGÜP plan"}[x], help="Only information available at arrival is used by non-oracle strategies.")
                plan_hour = st.number_input("Assumed KGÜP publication hour", 0, 23, 23, help="Conservative assumption, not a verified publication time. If the next day’s plan is not available at arrival, repeat the same hour of the latest published plan. Used only with planned information.")
            submitted = st.form_submit_button("Run strategy comparison", type="primary")
        if submitted:
            st.session_state.pop("comparison_result_v3", None)
            params = dict(job=sim_job, energy=energy, size=size, first_day=first_day, last_day=last_day, arrival_hour=arrival_hour, window_hours=window_hours, step_min=step_min, objective=objective, carbon_price=carbon_price if objective == "combined" else 0.0, carbon_info=carbon_info, plan_publish_hour=plan_hour, duration_margin=margin_pct/100)
            try:
                with st.spinner("Comparing scheduling strategies..."):
                    days, summary = calculate(market_version, profile_path, profile_version, **params)
                metadata = dict(params, timezone="Europe/Istanbul", **source.metadata(sim_job),
                                market_sha256=source_hash(MARKET_FILE, market_version),
                                profile_sha256=source_hash(profile_path, profile_version))
                metadata["run_id"] = run_identifier(metadata)
                if (file_version(MARKET_FILE), file_version(profile_path)) != (market_version, profile_version):
                    raise ValueError("Source data changed during the run. Run the comparison again.")
                st.session_state.comparison_result_v3 = (params, days, summary, market_version, profile_version, source_id, metadata)
            except (ValueError, KeyError, OSError, ImportError) as exc:
                st.error(f"Simulation could not run: {exc}")
        if "comparison_result_v3" in st.session_state and len(st.session_state.comparison_result_v3) == 7:
            params, days, summary, mv, pv, saved_source, metadata = st.session_state.comparison_result_v3
            if (mv, pv, saved_source) != (market_version, profile_version, source_id):
                st.warning("Configuration or source data changed. Run the comparison again.")
            else:
                st.caption(f"Results: {source.label} · {job_label(params['job'])} × {params['size']} · {params['first_day']} to {params['last_day']} · {energy_label(params['energy'])} · {params['objective']} · {params['carbon_info']} information")
                st.caption(f"Run ID: {metadata['run_id']} · Results remain tied to the last submitted parameters, not unsaved form edits.")
                with st.expander("Submitted run parameters and data fingerprints"):
                    st.json(json.loads(json.dumps(metadata, default=str)))
                objective_unit = "kg CO₂" if params["objective"] == "carbon" else "TRY"
                st.subheader("Strategy totals")
                st.caption(f"Objective: {params['objective']} ({objective_unit}). The totals evaluate this historical period, not a guarantee about future jobs.")
                shown = summary.reset_index()
                shown["Strategy"] = shown.strategy.map(STRATEGY_LABELS)
                eligible = shown.loc[(shown.missed == 0) & (shown.strategy != "oracle")]
                if eligible.empty:
                    st.warning("No non-oracle strategy met every deadline in this run.")
                else:
                    best = eligible.loc[eligible.objective.idxmin()]
                    st.success(f"Lowest realized objective in this run among non-oracle strategies meeting every deadline: {best.Strategy}")
                    cards = st.columns(4)
                    for card, title, field in zip(cards[:3], ["Cost saving", "CO₂ indicator saving", "Energy saving"], ["cost_tl_saving_pct", "carbon_kg_saving_pct", "energy_kwh_saving_pct"]):
                        value = best[field]
                        card.metric(title, f"{value:.2f}%" if pd.notna(value) else "N/A")
                    cards[3].metric("Deadlines met", f"{int(best.days - best.missed)}/{int(best.days)}")
                    st.caption("Savings of the selected feasible strategy relative to Immediate; negative saving means an increase.")
                if shown.missed.gt(0).any():
                    st.warning("Some jobs missed deadlines. Their costs are still included in totals; do not treat those strategies as feasible recommendations.")
                a, b, c = st.columns(3)
                with a:
                    st.altair_chart(strategy_chart(shown, "cost_tl", "Cost (TRY)"), use_container_width=True)
                with b:
                    st.altair_chart(strategy_chart(shown.assign(carbon_g=shown.carbon_kg * 1000), "carbon_g", "CO₂ indicator (g)"), use_container_width=True)
                with c:
                    st.altair_chart(strategy_chart(shown.assign(energy_wh=shown.energy_kwh * 1000), "energy_wh", "Energy (Wh)"), use_container_width=True)
                summary_ui = shown.assign(energy_wh=shown.energy_kwh * 1000, carbon_g=shown.carbon_kg * 1000)[["Strategy", "days", "missed", "cost_tl", "carbon_g", "energy_wh", "objective", "cost_tl_saving_pct", "carbon_kg_saving_pct", "energy_kwh_saving_pct", "objective_saving_pct"]].rename(columns={"days": "Days", "missed": "Missed", "cost_tl": "Cost (TRY)", "carbon_g": "CO₂ (g)", "energy_wh": "Energy (Wh)", "objective": "Objective", "cost_tl_saving_pct": "Cost saving (%)", "carbon_kg_saving_pct": "CO₂ saving (%)", "energy_kwh_saving_pct": "Energy saving (%)", "objective_saving_pct": "Objective saving (%)"})
                st.dataframe(summary_ui.rename(columns={"Objective": f"Objective ({objective_unit})"}).round(4), hide_index=True)
                st.caption("Savings percentages are relative to Immediate. Missing values indicate a zero baseline or an undefined comparison.")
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
                bars = base.mark_bar(size=14).encode(x=alt.X("start_h:Q", title="Hours after arrival", scale=alt.Scale(domain=[0, max(float(params["window_hours"]), float(timeline.end_h.max()))])), x2="end_h:Q", color=colors, tooltip=tips)
                points = base.mark_point(filled=True, size=55).encode(x="start_h:Q", color=colors, tooltip=tips)
                limit = alt.Chart(pd.DataFrame({"deadline_h": [params["window_hours"]]})).mark_rule(color="#f59e0b", strokeDash=[5, 4], strokeWidth=2).encode(x="deadline_h:Q", tooltip=[alt.Tooltip("deadline_h:Q", title="Deadline (hours after arrival)")])
                st.caption(f"Timeline · arrival {arrival:%d %b %H:%M} · deadline {deadline:%d %b %H:%M}. Dots mark starts; dashed line marks deadline.")
                st.altair_chart((bars + points + limit).properties(height=235), use_container_width=True)
                with st.expander("Decision context: information at arrival vs. hindsight"):
                    st.caption("Reconstructed using the shared engine and the submitted parameters. The arrival-time signals include published values and persistence estimates where necessary. Hindsight values are shown for evaluation only; non-oracle strategies never use them to select a schedule.")
                    context = context_data(market_version, profile_path, profile_version, chosen, params)
                    context["Local hour"] = context.timestamp.dt.strftime("%d %b %H:%M")
                    a, b = st.columns(2)
                    for column, fields, title in ((a, ["price_at_arrival", "price_actual"], "Price (TRY/kWh)"),
                                                   (b, ["carbon_at_arrival", "carbon_actual"], "CO₂ indicator (kg/kWh)")):
                        signals = context[["hours_after_arrival", "Local hour", *fields]].rename(columns={fields[0]: "At arrival", fields[1]: "Hindsight (scoring)"})
                        signals = signals.melt(id_vars=["hours_after_arrival", "Local hour"], var_name="Series", value_name="Value")
                        chart = alt.Chart(signals).mark_line(point=True).encode(
                            x=alt.X("hours_after_arrival:Q", title="Hourly interval start (hours after arrival)"),
                            y=alt.Y("Value:Q", title=title),
                            color=alt.Color("Series:N", scale=alt.Scale(domain=["At arrival", "Hindsight (scoring)"], range=["#38bdf8", "#64748b"]), title=None),
                            tooltip=["Local hour:N", "Series:N", alt.Tooltip("Value:Q", format=".5g")],
                        ).properties(height=250)
                        column.altair_chart(chart, use_container_width=True)
                    st.caption("Each point describes the corresponding hourly interval. The final interval may be only partly inside the deadline window.")
                # Preserve timezone in CSV; render local timestamps explicitly in the table.
                for col in ("start", "end", "deadline"):
                    daily[col] = daily[col].dt.strftime("%Y-%m-%d %H:%M:%S")
                daily_ui = daily.assign(setting=daily.setting.map(setting_label), energy_wh=daily.energy_kwh*1000, carbon_g=daily.carbon_kg*1000).drop(columns=["energy_kwh", "carbon_kg"]).rename(columns={"day": "Arrival date", "strategy": "Strategy", "start": "Start (local)", "end": "End (local)", "setting": "GPU setting", "duration_s": "Runtime (s)", "cost_tl": "Cost (TRY)", "carbon_g": "CO₂ (g)", "energy_wh": "Energy (Wh)", "objective": "Objective", "deadline_met": "Deadline met", "deadline": "Deadline (local)"})
                st.dataframe(daily_ui.rename(columns={"Objective": f"Objective ({objective_unit})"}).round(5), hide_index=True)
                a, b, c = st.columns(3)
                export_identity = {"run_id": metadata["run_id"], "profile_source_id": source_id}
                suffix = f"{source_id}_{metadata['run_id']}"
                with a:
                    csv_button("Download daily results", days.assign(**export_identity), f"simulation_days_{suffix}.csv", "days_csv")
                with b:
                    csv_button("Download strategy summary", summary.reset_index().assign(**export_identity), f"simulation_summary_{suffix}.csv", "summary_csv")
                with c:
                    st.download_button("Download run parameters", json.dumps(metadata, default=str, indent=2), f"simulation_params_{suffix}.json", "application/json", key="params_json")
                st.caption("Keep the parameters JSON with both CSV files to reproduce the same historical run. CSVs retain the engine's original kWh, kg and TRY units.")
        st.caption("Assumptions: linear scaling of measured workload duration/energy, uniform energy over runtime, one decision at arrival (no later re-planning). Prices are wholesale PTF; carbon is a calculated average-grid indicator. Combined objective = TRY cost + carbon price × kg CO₂. The oracle shares the chosen duration margin and is a hindsight reference, not a real deployment.")
st.divider()
st.caption("CO₂RE · Historical simulation and measured profile analysis · CENG 407 prototype")
