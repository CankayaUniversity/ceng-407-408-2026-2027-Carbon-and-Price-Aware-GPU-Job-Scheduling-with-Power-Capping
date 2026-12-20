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
    instance.button(key="dashboard_start").click().run()
    assert_healthy(instance)
    return instance


def test_welcome_precedes_dashboard():
    instance = AppTest.from_file(str(PANEL_DIR / "app.py"), default_timeout=60).run()
    assert_healthy(instance)
    assert len(instance.tabs) == 0
    assert instance.button(key="dashboard_start").label == "Get started"
    instance.button(key="dashboard_start").click().run()
    assert_healthy(instance)
    assert len(instance.tabs) == 3
    assert not any(button.label == "Get started" for button in instance.button)
    instance.run()
    assert_healthy(instance)
    assert len(instance.tabs) == 3


def test_default_comparison_covers_seven_days(app):
    first = by_label(app.date_input, "First arrival date").value
    last = by_label(app.date_input, "Last arrival date").value
    assert (last - first).days == 6
    submit(app)
    assert_healthy(app)
    _, days, summary, *_ = app.session_state["comparison_result_v3"]
    assert days.day.nunique() == 7
    assert summary.days.eq(7).all()
    assert any("Totals for 7 simulated job arrivals" in item.value for item in app.markdown)


def test_comparison_metrics_show_baseline_changes(app):
    from presentation import best_feasible_strategy, comparison_change, result_scale
    submit(app)
    assert_healthy(app)
    _, _, summary, *_ = app.session_state["comparison_result_v3"]
    shown = summary.reset_index()
    best = best_feasible_strategy(shown)
    assert best is not None
    reference = shown.loc[shown.strategy == "immediate"].iloc[0]
    for field, kind, title in (("cost_tl", "cost", "Electricity cost"),
                               ("carbon_kg", "carbon", "Estimated CO₂"),
                               ("energy_kwh", "energy", "Energy used")):
        factor, unit = result_scale(shown[field], kind)
        value = best[field] * factor
        baseline = reference[field] * factor
        expected, _, _ = comparison_change(value, baseline, unit)
        assert by_label(app.metric, title).delta == expected
    assert by_label(app.metric, "Mean energy").delta
    assert by_label(app.metric, "Mean runtime").delta
    error = next(item.value for item in app.markdown if item.value.startswith("**MAE:"))
    assert "g CO₂/kWh" in error and float(error.split()[1].replace(",", "")) >= 0
    assert "14/14 hourly pairs" in error
    assert any("Yellow dotted line" in item.value for item in app.caption)
    assert any("Results ready!" in item.value for item in app.success)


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
    assert {"**1 · Job**", "**2 · Time window**", "**3 · Goal**", "**Energy and carbon assumptions**"} <= headings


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
    by_label(app.number_input, "Number of requests").set_value(12)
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
        from calibration import MEASURED_INPUTS, MEASURED_BATCH_SIZES
        low, high, default, _ = MEASURED_INPUTS[task]
        assert prompt.value == default
        assert by_label(app.number_input, "Number of requests").value == MEASURED_BATCH_SIZES[task]
        assert not any("Selected batch" in item.value for item in app.warning)
        assert not any("Selected input" in item.value for item in app.warning)
        prompt.set_value(maximum).run()
        assert any("Selected input" in item.value and "outside the measured range" in item.value
                   for item in app.warning)
        by_label(app.number_input, "Number of requests").set_value(1)
        submit(app)
        assert_healthy(app)
        metadata = app.session_state["comparison_result_v3"][-1]
        assert metadata["prompt_tokens_per_request"] == maximum
        assert metadata["measured_prompt_min"] == low
        assert metadata["measured_prompt_max"] == high
        assert metadata["prompt_outside_measured_range"] is True
        assert metadata["batch_size_differs_from_measurement"] is True
        assert any("Submitted batch" in item.value for item in app.warning)
        assert any("Submitted input" in item.value for item in app.warning)
        app.number_input(key=f"estimated_prompt_{task}").set_value(default).run()
        assert not any("Selected input" in item.value for item in app.warning)
        assert any("Submitted input" in item.value for item in app.warning)
    select_source(app, "pc-2")
    assert not any(widget.label == "How would you like to define the job?" for widget in app.radio)
    assert len(app.selectbox(key="sim_job_pc-2").options) == 3


def test_estimated_in_range_submission_has_no_extrapolation_warning(app):
    app.radio(key="profile_kind").set_value("estimated").run()
    app.selectbox(key="estimated_task").set_value("synth").run()
    app.number_input(key="estimated_prompt_synth").set_value(74).run()
    by_label(app.number_input, "Number of requests").set_value(1)
    submit(app)
    assert_healthy(app)
    metadata = app.session_state["comparison_result_v3"][-1]
    assert metadata["prompt_tokens_per_request"] == 74
    assert metadata["prompt_outside_measured_range"] is False
    assert not any("outside the measured range" in item.value for item in app.warning)


def test_estimated_controls_survive_prompt_edit_without_running(app):
    app.radio(key="profile_kind").set_value("estimated").run()
    by_label(app.number_input, "Number of requests").set_value(7).run()
    by_label(app.number_input, "Arrival hour (local)").set_value(9).run()
    app.number_input(key="estimated_prompt_summarize").set_value(1201).run()
    assert_healthy(app)
    assert by_label(app.number_input, "Number of requests").value == 7
    assert by_label(app.number_input, "Arrival hour (local)").value == 9
    assert "comparison_result_v3" not in app.session_state
    submit(app)
    assert_healthy(app)
    saved = app.session_state["comparison_result_v3"][-1]
    assert saved["request_count"] == 7
    assert saved["batch_size_differs_from_measurement"] is True
    assert saved["arrival_hour"] == 9
    assert saved["prompt_tokens_per_request"] == 1201
    app.number_input(key="estimated_prompt_summarize").set_value(600).run()
    assert_healthy(app)
    assert app.session_state["comparison_result_v3"][-1]["run_id"] == saved["run_id"]
    assert app.session_state["comparison_result_v3"][-1]["prompt_tokens_per_request"] == 1201
    by_label(app.number_input, "Number of requests").set_value(120).run()
    assert_healthy(app)
    assert not any("Selected batch" in item.value for item in app.warning)
    assert any("Submitted batch" in item.value for item in app.warning)
    assert app.session_state["comparison_result_v3"][-1]["request_count"] == 7


@pytest.mark.parametrize("prompt,outside", [(74, False), (88, True)])
@pytest.mark.parametrize("count,different", [(32, False), (1, True)])
def test_calibration_in_download_payloads(app, monkeypatch, prompt, outside, count, different):
    import io
    import json
    import streamlit as st
    from calibration import CALIBRATION_FIELDS

    payloads = {}
    original = st.download_button

    def capture(label, data, *args, **kwargs):
        payloads[kwargs.get("key")] = data
        return original(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)
    app.radio(key="profile_kind").set_value("estimated").run()
    app.selectbox(key="estimated_task").set_value("synth").run()
    app.number_input(key="estimated_prompt_synth").set_value(prompt).run()
    by_label(app.number_input, "Number of requests").set_value(count).run()
    assert any("Selected batch" in item.value for item in app.warning) is different
    submit(app)
    assert_healthy(app)
    metadata = app.session_state["comparison_result_v3"][-1]
    assert metadata["prompt_outside_measured_range"] is outside
    assert metadata["prompt_tokens_per_request"] == prompt
    assert metadata["request_count"] == count
    assert metadata["measured_batch_size"] == 32
    assert metadata["batch_size_differs_from_measurement"] is different
    assert any("Submitted batch" in item.value for item in app.warning) is different
    fields = (*CALIBRATION_FIELDS, "run_id", "prompt_tokens_per_request", "request_count")
    params = json.loads(payloads["params_json"])
    for key in fields:
        assert params[key] == metadata[key]
    for name in ("estimated_profile_csv", "days_csv", "summary_csv"):
        frame = pd.read_csv(io.BytesIO(payloads[name]))
        assert len(frame) > 0
        for key in fields:
            assert frame[key].eq(metadata[key]).all(), (name, key)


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


@pytest.fixture(scope="module")
def benchmark_result():
    from test_benchmark_profiles import producer_result
    return producer_result()


@pytest.mark.parametrize("energy", ["wall", "marginal"])
def test_benchmark_import_uses_shared_scheduler(app, monkeypatch, benchmark_result, energy):
    import hashlib
    import io
    import json
    from types import SimpleNamespace
    import streamlit as st
    from benchmark_profiles import benchmark_export, read_benchmark, benchmark_schedule_profile

    raw = json.dumps(benchmark_result).encode("utf-8")
    uploaded = {"raw": raw}
    payloads = {}
    original_download = st.download_button

    def upload(*args, **kwargs):
        # AppTest has no portable file-upload setter across Streamlit versions.
        # Mock only the UploadedFile boundary; parsing, controls and engine are real.
        return SimpleNamespace(size=len(uploaded["raw"]), getvalue=lambda: uploaded["raw"])

    def capture(label, data, *args, **kwargs):
        payloads[kwargs.get("key")] = data
        return original_download(label, data, *args, **kwargs)

    monkeypatch.setattr(st, "file_uploader", upload)
    monkeypatch.setattr(st, "download_button", capture)
    app.radio(key="profile_kind").set_value("benchmark").run()
    assert_healthy(app)
    assert not any(button.label == "Run strategy comparison" for button in app.button)
    digest = hashlib.sha256(raw).hexdigest()
    app.checkbox(key=f"confirm_benchmark_{digest}").set_value(True).run()
    assert_healthy(app)
    app.radio(key="sim_energy").set_value(energy)
    submit(app)
    assert_healthy(app)
    parsed = read_benchmark(raw)
    expected = benchmark_schedule_profile(parsed["benchmark_rows"], energy).loc["full"]
    table = result_table(app)
    assert set(table["Strategy"]) == STRATEGIES
    immediate = table.loc[table["Strategy"] == "Immediate"].iloc[0]
    assert immediate["Runtime (s)"] == pytest.approx(expected.duration_s)
    assert immediate["Energy (Wh)"] == pytest.approx(expected.energy_kwh * 1000, abs=1e-5)
    metadata = app.session_state["comparison_result_v3"][-1]
    assert metadata["profile_kind"] == "benchmark"
    assert metadata["benchmark_sha256"] == digest
    assert metadata["benchmark_setting"] == "lgc_1200"
    assert metadata["size"] == 1
    assert metadata["energy"] == energy
    assert "model_sha256" not in metadata
    assert not metadata["benchmark_overhead_included"]
    assert not metadata["benchmark_intervals_used_for_scheduling"]
    assert "private" not in payloads["params_json"]
    assert json.loads(payloads["params_json"])["benchmark_rows"] == metadata["benchmark_rows"]
    for key in ("benchmark_profile_csv", "days_csv", "summary_csv"):
        frame = pd.read_csv(io.BytesIO(payloads[key]), dtype={"benchmark_source_setting": str})
        for field, expected_value in benchmark_export(metadata).items():
            if field == "benchmark_excluded_settings" and not expected_value:
                assert frame[field].isna().all()
            elif isinstance(expected_value, float):
                assert all(value == pytest.approx(expected_value) for value in frame[field])
            else:
                assert frame[field].eq(expected_value).all(), (key, field)
        assert frame.run_id.eq(metadata["run_id"]).all()
        assert frame.energy_basis.eq(energy).all()

    # Editing/replacing the upload requires a new confirmation and hides the prior run.
    uploaded["raw"] = raw + b" "
    app.run()
    assert_healthy(app)
    new_digest = hashlib.sha256(uploaded["raw"]).hexdigest()
    assert not app.checkbox(key=f"confirm_benchmark_{new_digest}").value
    assert not any(item.value == "Strategy totals" for item in app.subheader)
    app.checkbox(key=f"confirm_benchmark_{new_digest}").set_value(True).run()
    assert_healthy(app)
    assert any("Configuration or source data changed" in item.value for item in app.warning)
    assert not any(item.value == "Strategy totals" for item in app.subheader)
    select_source(app, "pc-2")
    assert not any(widget.label == "How would you like to define the job?" for widget in app.radio)
    assert not any(item.value == "Strategy totals" for item in app.subheader)


def test_benchmark_invalid_upload_and_energy_basis(app, monkeypatch, benchmark_result, tmp_path):
    import copy
    import hashlib
    import json
    from types import SimpleNamespace
    import streamlit as st
    from test_benchmark_profiles import remove_energy
    import benchmark_ui

    # A broken explicit upload must not silently fall back to a valid local file.
    monkeypatch.setattr(benchmark_ui, "RUNS_DIR", tmp_path)
    (tmp_path / "benchmark_saved.json").write_text(json.dumps(benchmark_result), encoding="utf-8")
    uploaded = {"raw": b"not JSON"}
    monkeypatch.setattr(st, "file_uploader",
                        lambda *args, **kwargs: SimpleNamespace(size=len(uploaded["raw"]),
                                                                getvalue=lambda: uploaded["raw"]))
    app.radio(key="profile_kind").set_value("benchmark").run()
    assert not app.exception
    assert any("Invalid benchmark JSON" in item.value for item in app.error)
    assert not any(button.label == "Run strategy comparison" for button in app.button)
    data = copy.deepcopy(benchmark_result)
    remove_energy(next(row for row in data["settings"] if row["setting"] == "full"))
    uploaded["raw"] = json.dumps(data).encode("utf-8")
    app.run()
    assert_healthy(app)
    digest = hashlib.sha256(uploaded["raw"]).hexdigest()
    app.checkbox(key=f"confirm_benchmark_{digest}").set_value(True).run()
    assert_healthy(app)
    assert by_label(app.button, "Run strategy comparison").proto.disabled
    assert any("Full-speed energy is unavailable" in item.value for item in app.warning)
    app.radio(key="sim_energy").set_value("wall").run()
    assert_healthy(app)
    assert not by_label(app.button, "Run strategy comparison").proto.disabled
    submit(app)
    assert_healthy(app)
    assert len(result_table(app)) == 6


def test_auto_benchmark_discovery_and_replacement(app, monkeypatch, tmp_path, benchmark_result):
    import hashlib
    import json
    import benchmark_ui

    monkeypatch.setattr(benchmark_ui, "RUNS_DIR", tmp_path)
    first = json.dumps(benchmark_result).encode("utf-8")
    (tmp_path / "benchmark_first.json").write_bytes(first)
    app.radio(key="profile_kind").set_value("benchmark").run()
    assert_healthy(app)
    assert any("benchmark_first.json" in item.value for item in app.caption)
    digest = hashlib.sha256(first).hexdigest()
    assert not app.checkbox(key=f"confirm_benchmark_{digest}").value
    app.checkbox(key=f"confirm_benchmark_{digest}").set_value(True).run()
    submit(app)
    assert_healthy(app)
    assert app.session_state["comparison_result_v3"][-1]["benchmark_sha256"] == digest
    # Replacing the saved local result must invalidate confirmation and hide old results.
    updated = first + b" "
    (tmp_path / "benchmark_first.json").write_bytes(updated)
    app.run()
    assert_healthy(app)
    digest2 = hashlib.sha256(updated).hexdigest()
    assert not app.checkbox(key=f"confirm_benchmark_{digest2}").value
    assert not any(item.value == "Strategy totals" for item in app.subheader)
