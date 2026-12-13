"""Native Streamlit controls and result preview for token-based jobs."""
import pandas as pd
import streamlit as st

from estimated_profiles import MAX_REQUESTS, TASK_LABELS


def job_inputs(model):
    task = st.selectbox("Task", list(TASK_LABELS), index=1, format_func=TASK_LABELS.__getitem__,
                        key="estimated_task", help="Choose the language-model task to estimate.")
    prompt = st.number_input("Input tokens per request", 1, model["context_tokens"] - 1, 600,
                             key="estimated_prompt", help="Include instructions and the chat template; use a token count, not a word count.")
    count = st.number_input("Number of requests", 1, MAX_REQUESTS, 120, key="estimated_count",
                             help="One batch of sequential requests of the same input length; not simultaneous jobs.")
    caps = ", ".join(f"{TASK_LABELS[t]}: {model['tasks'][t]['output_cap']}" for t in TASK_LABELS)
    st.caption(f"Output length is estimated automatically. The {model['context_tokens']:,}-token context includes input and output. Output limits: {caps}.")
    return task, prompt, count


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
    st.download_button("Download estimated profile", frame.to_csv(index=False).encode("utf-8"),
                       f"estimated_profile_{metadata['run_id']}.csv", "text/csv", key="estimated_profile_csv")
