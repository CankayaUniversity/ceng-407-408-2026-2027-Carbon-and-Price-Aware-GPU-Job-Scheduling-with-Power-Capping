"""Native Streamlit controls and result preview for token-based jobs."""
import pandas as pd
import streamlit as st

from estimated_profiles import MAX_REQUESTS, TASK_LABELS, max_input_tokens
from calibration import (MEASURED_BATCH_SIZES, batch_size_message, calibration_metadata,
                         calibration_export, default_prompt, extrapolation_message)


def select_task():
    # Outside the form: changing the task must immediately update its input limit.
    return st.selectbox("Task", list(TASK_LABELS), index=1, format_func=TASK_LABELS.__getitem__,
                        key="estimated_task", help="Choose the language-model task to estimate.")


def job_inputs(model, task):
    # Estimated controls are not in a form: warnings update before submission.
    maximum = max_input_tokens(model, task)
    prompt = st.number_input("Input tokens per request", 1, maximum, default_prompt(task),
                             key=f"estimated_prompt_{task}", help="Include instructions and the chat template; use a token count, not a word count.")
    cap = model["tasks"][task]["output_cap"]
    count = st.number_input("Number of requests", 1, MAX_REQUESTS, MEASURED_BATCH_SIZES[task],
                            key=f"estimated_count_{task}",
                            help="One batch of sequential requests of the same input length; not simultaneous jobs.")
    measured = calibration_metadata(task, prompt, count)
    st.caption(f"Measured input range: {measured['measured_prompt_min']:,}–{measured['measured_prompt_max']:,} tokens. "
               f"Context limit for input: {maximum:,} tokens ({cap:,} reserved for output).")
    if measured["prompt_outside_measured_range"]:
        st.warning(extrapolation_message(prompt, measured, "Selected input"))
    st.caption(f"Measured batch size: {measured['measured_batch_size']:,} requests. "
               "Even at this size, equal-length requests are a modeling assumption, not a measured workload.")
    if measured["batch_size_differs_from_measurement"]:
        st.warning(batch_size_message(count, measured, "Selected batch"))
    return prompt, count


def render_estimated_warnings(metadata):
    if metadata["prompt_outside_measured_range"]:
        st.warning(extrapolation_message(metadata["prompt_tokens_per_request"], metadata, "Submitted input"))
    if metadata["batch_size_differs_from_measurement"]:
        st.warning(batch_size_message(metadata["request_count"], metadata, "Submitted batch"))


def render_estimated_preview(rows, metadata, setting_label):
    frame = pd.DataFrame(rows)
    full = frame.loc[frame.setting == "full"].iloc[0]
    lowest = frame.loc[frame.selected_energy_wh.idxmin()]
    st.subheader("Your estimated job profile")
    st.info(f"{setting_label(lowest.setting)} has the lowest estimated energy use; the scheduler also considers time, price, carbon and the deadline.")
    a, b, c = st.columns(3)
    a.metric("Estimated runtime at full speed", f"{full.duration_s:,.1f} s")
    b.metric("Estimated energy at full speed", f"{full.selected_energy_wh:,.3f} Wh")
    c.metric("Estimated total output tokens", f"{full.estimated_output_tokens:,.0f}")
    with st.expander("Estimates for each GPU setting"):
        display = frame.assign(setting=frame.setting.map(setting_label))[["setting", "duration_s", "duration_at_output_cap_s", "selected_energy_wh"]]
        st.dataframe(display.rename(columns={"setting": "GPU setting", "duration_s": "Estimated runtime (s)",
                     "duration_at_output_cap_s": "Runtime estimate at output limit (s)",
                     "selected_energy_wh": "Estimated energy (Wh)"}).round(3), hide_index=True)
        st.caption("The output-limit runtime is a model estimate, not a guaranteed worst case. No measured error bars are assigned to predictions.")
    exported = frame.assign(run_id=metadata["run_id"],
                            prompt_tokens_per_request=metadata["prompt_tokens_per_request"],
                            request_count=metadata["request_count"], **calibration_export(metadata))
    st.download_button("Download estimated profile", exported.to_csv(index=False).encode("utf-8"),
                       f"estimated_profile_{metadata['run_id']}.csv", "text/csv", key="estimated_profile_csv")
