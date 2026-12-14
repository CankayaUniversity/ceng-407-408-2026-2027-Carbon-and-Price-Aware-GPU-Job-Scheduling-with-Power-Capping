"""Exercise the real Streamlit app with the committed historical datasets."""
from datetime import timedelta
from pathlib import Path
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PANEL_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PANEL_DIR))
from profile_sources import PROFILE_SOURCES
from presentation import CARBON_LABELS, job_label

STRATEGIES = {
    "Immediate", "Night rule", "Time only", "Clock only", "Joint", "Oracle (hindsight)"
}
JOB = "llm_classify_480"


def assert_healthy(app):
    assert not app.exception, [element.value for element in app.exception]
    assert not app.error, [element.value for element in app.error]


def by_label(elements, label):
    matches = [element for element in elements if element.label == label]
    assert len(matches) == 1, f"Expected one widget named {label!r}"
    return matches[0]


def select_source(app, source_id):
    by_label(app.sidebar.selectbox, "Measured configuration").set_value(source_id).run()
    assert_healthy(app)


def submit(app):
    by_label(app.button, "Run strategy comparison").click().run()


def result_table(app):
    tables = [element.value for element in app.dataframe]
    matches = [table for table in tables if {"Strategy", "Deadline met", "Runtime (s)"}.issubset(table.columns)]
    assert len(matches) == 1
    return matches[0]


@pytest.fixture
def app():
    instance = AppTest.from_file(str(PANEL_DIR / "app.py"), default_timeout=60).run()
    assert_healthy(instance)
    return instance


def test_dashboard_loads_and_switches_workloads(app):
    assert app.title[0].value == "CO₂RE"
    assert {tab.label for tab in app.tabs} == {"Market data", "GPU profiles", "Scheduling comparison"}
    selector = by_label(app.sidebar.selectbox, "Measured configuration")
    assert selector.value == "pc-1"
    assert len(app.selectbox(key="profile_job_pc-1").options) == 5
    assert len(app.selectbox(key="sim_job_pc-1").options) == 5
    select_source(app, "pc-2")
    assert len(app.selectbox(key="profile_job_pc-2").options) == 3
    assert len(app.selectbox(key="sim_job_pc-2").options) == 3
    assert job_label("matmul_1990") not in app.selectbox(key="sim_job_pc-2").options
    select_source(app, "pc-1")
    assert job_label("matmul_1990") in app.selectbox(key="sim_job_pc-1").options
    assert "matmul_1990" not in app.selectbox(key="sim_job_pc-1").options
    assert by_label(app.selectbox, "Carbon information at arrival").options == list(CARBON_LABELS.values())
    headings = {item.value for item in app.markdown}
    assert {"**1 · Job**", "**2 · Time window**", "**3 · Goal**", "**4 · Carbon information**"} <= headings


@pytest.mark.parametrize("source_id", ["pc-1", "pc-2"])
def test_scheduling_uses_selected_measured_profile(app, source_id):
    select_source(app, source_id)
    app.selectbox(key=f"sim_job_{source_id}").set_value(JOB)
    submit(app)
    assert_healthy(app)
    table = result_table(app)
    assert set(table["Strategy"]) == STRATEGIES
    assert len(table) == 6
    assert table["Deadline met"].all()
    # Compare the visible baseline with the original measured CSV, not a UI constant.
    measured = pd.read_csv(PROFILE_SOURCES[source_id].path)
    full = measured.loc[(measured.job == JOB) & (measured.setting == "full")].iloc[0]
    immediate = table.loc[table["Strategy"] == "Immediate"].iloc[0]
    assert immediate["Runtime (s)"] == pytest.approx(full.duration_s)
    assert immediate["Energy (Wh)"] == pytest.approx(full.above_idle_wh, abs=1e-5)
    metadata = app.session_state["comparison_result_v3"][-1]
    assert metadata["profile_source_id"] == source_id
    assert metadata["job"] == JOB
    assert len(metadata["profile_sha256"]) == 64
    assert len(metadata["run_id"]) == 16


def test_switching_device_hides_previous_results(app):
    submit(app)
    assert_healthy(app)
    assert len(result_table(app)) == 6
    select_source(app, "pc-2")
    assert any("Configuration or source data changed" in item.value for item in app.warning)
    assert not any(item.value == "Strategy totals" for item in app.subheader)
    assert not any("Run ID:" in item.value for item in app.caption)
    submit(app)
    assert_healthy(app)
    assert len(result_table(app)) == 6
    assert app.session_state["comparison_result_v3"][-1]["profile_source_id"] == "pc-2"


def test_invalid_date_range_clears_previous_results(app):
    submit(app)
    assert_healthy(app)
    assert len(result_table(app)) == 6
    first = by_label(app.date_input, "First arrival date").value
    by_label(app.date_input, "Last arrival date").set_value(first - timedelta(days=1))
    submit(app)
    assert not app.exception
    assert any("Start date must not be after end date" in item.value for item in app.error)
    assert not any(item.value == "Strategy totals" for item in app.subheader)
    assert "comparison_result_v3" not in app.session_state

@pytest.mark.parametrize("energy", ["marginal", "wall"])
def test_estimated_job_uses_shared_scheduler(app, energy):
    from estimated_profiles import estimate_rows, read_model, scheduler_profile
    app.radio(key="profile_kind").set_value("estimated").run()
    assert_healthy(app)
    app.selectbox(key="estimated_task").set_value("summarize").run()
    app.number_input(key="estimated_prompt_summarize").set_value(600)
    app.number_input(key="estimated_count").set_value(12)
    app.radio(key="sim_energy").set_value(energy)
    submit(app)
    assert_healthy(app)
    table = result_table(app)
    assert set(table["Strategy"]) == STRATEGIES
    model, digest = read_model()
    expected = scheduler_profile(estimate_rows(model, "summarize", 600, 12, energy), energy).loc["full"]
    immediate = table.loc[table["Strategy"] == "Immediate"].iloc[0]
    assert immediate["Runtime (s)"] == pytest.approx(expected.duration_s)
    assert immediate["Energy (Wh)"] == pytest.approx(expected.energy_kwh * 1000, abs=1e-5)
    metadata = app.session_state["comparison_result_v3"][-1]
    assert metadata["profile_kind"] == "estimated"
    assert metadata["model_sha256"] == digest
    assert metadata["size"] == 1
    assert metadata["request_count"] == 12
    app.radio(key="profile_kind").set_value("measured").run()
    assert_healthy(app)
    assert not any(item.value == "Strategy totals" for item in app.subheader)


def test_estimated_task_limits_and_pc2_has_no_estimator(app):
    app.radio(key="profile_kind").set_value("estimated").run()
    for task, maximum in (("classify", 4080), ("summarize", 3936), ("synth", 3696)):
        app.selectbox(key="estimated_task").set_value(task).run()
        assert_healthy(app)
        prompt = app.number_input(key=f"estimated_prompt_{task}")
        assert prompt.proto.max == maximum
        assert 1 <= prompt.value <= maximum
        prompt.set_value(maximum)
        app.number_input(key="estimated_count").set_value(1)
        submit(app)
        assert_healthy(app)
        assert app.session_state["comparison_result_v3"][-1]["prompt_tokens_per_request"] == maximum
    select_source(app, "pc-2")
    assert not any(widget.label == "How would you like to define the job?" for widget in app.radio)
    assert len(app.selectbox(key="sim_job_pc-2").options) == 3


def test_invalid_estimated_date_clears_results(app):
    app.radio(key="profile_kind").set_value("estimated").run()
    submit(app)
    assert_healthy(app)
    first = by_label(app.date_input, "First arrival date").value
    by_label(app.date_input, "Last arrival date").set_value(first - timedelta(days=1))
    submit(app)
    assert not app.exception
    assert any("Start date must not be after end date" in item.value for item in app.error)
    assert "comparison_result_v3" not in app.session_state
