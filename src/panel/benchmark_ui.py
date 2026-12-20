"""Offline benchmark upload and point-estimate/interval preview."""

import pandas as pd
import streamlit as st

from benchmark_profiles import MAX_UPLOAD_BYTES, benchmark_export, read_benchmark, selected_rows
from benchmark_files import RUNS_DIR, latest_benchmark
from estimated_profiles import TASK_LABELS
from simulation_adapter import ENERGY_COLUMNS


def load_uploaded_benchmark():
    st.caption("A short sample of requests is measured outside the dashboard to estimate the full job. "
               "The panel reads the saved result; it does not run the benchmark.")
    uploaded = st.file_uploader("Upload a different benchmark result (optional)", type=["json"],
                                key="benchmark_file", max_upload_size=5,
                                help="A JSON result generated with --setting (maximum 5 MiB).")
    try:
        if uploaded is not None:
            if uploaded.size > MAX_UPLOAD_BYTES:
                raise ValueError("Benchmark JSON must be at most 5 MiB.")
            return read_benchmark(uploaded.getvalue())
        name, result, rejected = latest_benchmark(RUNS_DIR)
        if rejected:
            st.warning(f"Skipped {rejected} unreadable or invalid local benchmark result(s).")
        if result is None:
            st.info("No usable benchmark result found in src/job_benchmark/runs/. "
                    "Run the benchmark CLI first or upload a saved result.")
        else:
            st.caption(f"Using the latest usable local result: {name}")
        return result
    except ValueError as exc:
        st.error(str(exc))
        return None


def confirm_configuration(benchmark, source):
    st.warning("The benchmark JSON does not identify its hardware or profiler version. "
               "Only import results generated with the corresponding PC-1 model and GPU profile.")
    return st.checkbox(
        f"I confirm this benchmark used {source.label} ({source.llm_model}), "
        "the matching profiler and job-profile data, and the actual GPU setting reported in the file.",
        key=f"confirm_benchmark_{benchmark['benchmark_sha256']}",
    )


def render_benchmark_inputs(benchmark, setting_label):
    st.write(f"{TASK_LABELS[benchmark['benchmark_task']]} · "
             f"{benchmark['request_count']:,} requests, {benchmark['benchmark_sample_requests']:,} sampled")
    st.caption(f"Sampled at {setting_label(benchmark['benchmark_setting'])} · "
               f"{benchmark['benchmark_method']} method · {benchmark['benchmark_measured_utc']}")
    st.caption(f"Benchmark overhead: {benchmark['benchmark_elapsed_s']:,.2f} s "
               "(not included in the job estimates or scheduling results).")


def render_benchmark_availability(benchmark, energy, setting_label):
    try:
        usable = selected_rows(benchmark["benchmark_rows"], energy)
    except ValueError as exc:
        st.warning(str(exc))
        return False
    excluded = list(benchmark["benchmark_unavailable_settings"])
    excluded += [row["setting"] for row in benchmark["benchmark_rows"] if row not in usable]
    if excluded:
        st.warning("Excluded settings (unavailable duration or selected energy): "
                   + ", ".join(map(setting_label, excluded)) + ".")
    if len(usable) == 1:
        st.warning("Only full speed is available; clock-selection strategies cannot compare different clocks.")
    return True


def render_benchmark_preview(metadata, energy, setting_label):
    st.subheader("Your benchmark-based job profile")
    selected = selected_rows(metadata["benchmark_rows"], energy)
    available = {row["setting"] for row in selected}
    frame = pd.DataFrame(metadata["benchmark_rows"])
    frame["used_for_scheduling"] = frame.setting.isin(available)
    full = frame.loc[frame.setting == "full"].iloc[0]
    a, b, c = st.columns(3)
    a.metric("Estimated runtime at full speed", f"{full.duration_s:,.1f} s")
    b.metric("Estimated energy at full speed", f"{full[ENERGY_COLUMNS[energy]]:,.3f} Wh")
    c.metric("Benchmark elapsed time (excluded)", f"{metadata['benchmark_elapsed_s']:,.2f} s")
    st.caption(f"Nominal {metadata['benchmark_confidence']:.1%} intervals as reported by the benchmark. "
               "Negative lower bounds are statistical estimates, not physically possible values. "
               "Intervals are for inspection only; the scheduler uses point estimates and the chosen runtime margin.")
    st.warning("The benchmark repeats sampled inference before the job. Its answers are not reused; "
               "benchmark time, energy, cost and carbon are excluded from all strategy results. "
               "The benchmark is assumed to finish before the simulated arrival; "
               "these totals are not net savings after profiling.")
    render_benchmark_availability(metadata, energy, setting_label)
    single = frame.loc[frame.ratio_tasks == 1, "setting"].tolist()
    if single:
        st.warning("One reference task for speed ratios at: " + ", ".join(map(setting_label, single))
                   + ". The corresponding intervals omit between-task ratio variation.")
    power_single = frame.loc[frame.power_tasks == 1, "setting"].tolist()
    if power_single:
        st.warning("Only one wall-power reference task at: " + ", ".join(map(setting_label, power_single)) + ".")
    if metadata["benchmark_capped_in_sample"]:
        st.warning(f"{metadata['benchmark_capped_in_sample']} sampled answers reached the output limit.")
    labels = {"setting": "GPU setting", "duration_s": "Estimated runtime (s)",
              "low_s": "Runtime lower (s)", "high_s": "Runtime upper (s)",
              "energy_wh": "Wall estimate (Wh)", "energy_low_wh": "Wall lower (Wh)",
              "energy_high_wh": "Wall upper (Wh)", "above_idle_wh": "Above-idle estimate (Wh)",
              "above_idle_low_wh": "Above-idle lower (Wh)", "above_idle_high_wh": "Above-idle upper (Wh)",
              "ratio_tasks": "Ratio reference tasks", "power_tasks": "Wall-power reference tasks",
              "power_w": "Reference wall power (W)", "idle_w": "Effective reference idle power (W)",
              "used_for_scheduling": "Used for scheduling"}
    with st.expander("Benchmark estimates and intervals for each GPU setting"):
        st.dataframe(frame.assign(setting=frame.setting.map(setting_label)).rename(columns=labels).round(3),
                     hide_index=True)
    export = frame.assign(run_id=metadata["run_id"], energy_basis=energy, profile_kind=metadata["profile_kind"],
                          profile_source_id=metadata["profile_source_id"], gpu=metadata["gpu"],
                          llm_model=metadata["llm_model"], **benchmark_export(metadata))
    st.download_button("Download benchmark profile", export.to_csv(index=False).encode("utf-8"),
                       f"benchmark_profile_{metadata['run_id']}.csv", "text/csv", key="benchmark_profile_csv")
