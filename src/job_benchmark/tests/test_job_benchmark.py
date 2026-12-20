import csv
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from estimate import estimate_job
import evaluate_sampling
import evaluate_transfer
import run_benchmark
from transfer import (PROFILE_MODEL, energy_estimate, estimate_all_settings, load_hardware, load_power,
                      power_spread, run_to_run_sd, speed_ratios, unavailable_settings)

TEMPLATE_EXTRA = 7  # tokens the fake completion endpoint counts beyond /apply-template + /tokenize
SERVER = {"count_tokens": True, "completions": 0, "thinking": None}  # count_tokens False: no /apply-template,
# counting fails; thinking "tag" or "reasoning": completions contain thinking


def sample_frame(prompt_tokens, output_tokens, prefill=0.001, decode=0.02, overhead=0.05):
    prompt_tokens, output_tokens = np.asarray(prompt_tokens, float), np.asarray(output_tokens, float)
    prompt_s, output_s = prefill * prompt_tokens, decode * output_tokens
    return pd.DataFrame({"prompt_tokens": prompt_tokens, "output_tokens": output_tokens, "prompt_s": prompt_s,
                         "output_s": output_s, "wall_s": prompt_s + output_s + overhead})


def test_identical_requests_give_the_exact_total_with_no_spread():
    sample = sample_frame([100] * 5, [10] * 5)
    for method in ("mean", "tokens"):
        result = estimate_job(sample, [100] * 50, method=method)
        assert result["duration_s"] == pytest.approx(50 * (0.1 + 0.2 + 0.05))
        assert result["low_s"] == pytest.approx(result["high_s"])


def test_token_method_scales_the_prompt_part_with_each_request():
    sample = sample_frame([100, 100, 100], [10, 10, 10])
    job = [100, 100, 100, 1000, 1000]
    tokens = estimate_job(sample, job, method="tokens")["duration_s"]
    mean = estimate_job(sample, job, method="mean")["duration_s"]
    expected = 0.001 * sum(job) + 5 * (0.2 + 0.05)
    assert tokens == pytest.approx(expected)
    assert mean < expected


def test_sampling_the_whole_job_leaves_no_uncertainty():
    sample = sample_frame([100, 200, 300, 400], [5, 50, 20, 9])
    result = estimate_job(sample, sample.prompt_tokens, method="tokens")
    assert result["duration_s"] == pytest.approx(sample.wall_s.sum())
    assert result["high_s"] - result["low_s"] == pytest.approx(0, abs=1e-9)


def test_interval_covers_about_the_stated_share_of_jobs():
    rng = np.random.default_rng(1)
    job_prompt = rng.integers(100, 1000, 400)
    job_output = rng.integers(20, 160, 400)
    full = sample_frame(job_prompt, job_output)
    truth = full.wall_s.sum()
    covered = 0
    for _ in range(400):
        pick = rng.choice(400, 20, replace=False)
        result = estimate_job(full.iloc[pick], job_prompt, confidence=0.9)
        covered += result["low_s"] <= truth <= result["high_s"]
    assert 0.84 <= covered / 400 <= 0.96


@pytest.mark.parametrize("change", [
    dict(job=[100]), dict(sample=sample_frame([100], [10])), dict(method="median"), dict(confidence=1.0),
    dict(sample=sample_frame([100, -1], [10, 10])), dict(sample=sample_frame([100, 100], [10, 10]).drop(columns="wall_s")),
])
def test_invalid_input_is_rejected(change):
    arguments = dict(sample=sample_frame([100, 120, 140], [10, 12, 14]), job=[100] * 10, method="tokens", confidence=0.9)
    arguments.update(change)
    with pytest.raises(ValueError):
        estimate_job(arguments["sample"], arguments["job"], method=arguments["method"],
                     confidence=arguments["confidence"])


def test_load_runs_reads_every_complete_measured_run():
    runs = evaluate_sampling.load_runs()
    assert len(runs) == 54 and len({run["run_id"] for run in runs}) == 54
    for run in runs:
        server_s = run["prompt_s"].sum() + run["output_s"].sum()
        assert run["overhead_s"] == pytest.approx((run["wall_s"] - server_s) / len(run["prompt_tokens"]))


def test_replay_of_identical_requests_has_no_error():
    run = {"task": "summarize", "clock": "900", "run_id": "r1", "prompt_tokens": np.full(30, 500.0),
           "output_tokens": np.full(30, 100.0), "prompt_s": np.full(30, 0.5), "output_s": np.full(30, 0.9),
           "overhead_s": 0.1, "wall_s": 30 * 1.5}
    table = evaluate_sampling.summarize(evaluate_sampling.replay([run], [5, 10], draws=5, seed=0))
    assert (table.median_abs_error_pct < 1e-9).all() and (table.interval_coverage_pct == 100).all()


def test_scales_multiply_the_prompt_and_output_parts_only():
    sample = sample_frame([100] * 4, [10] * 4)  # 0.1 s prompt, 0.2 s output, 0.05 s overhead per request
    for method in ("mean", "tokens"):
        result = estimate_job(sample, [100] * 20, method=method, prompt_scale=2.0, output_scale=3.0)
        assert result["duration_s"] == pytest.approx(20 * (2 * 0.1 + 3 * 0.2 + 0.05))
    with pytest.raises(ValueError):
        estimate_job(sample, [100] * 20, prompt_scale=0)


HARDWARE = {  # two tasks, two settings: "slow" reads 2x and writes 1.5x slower per token than "fast"
    "a": {"fast": ([0.05, 0.001], [-0.02, 0.02]), "slow": ([0.10, 0.002], [-0.04, 0.03])},
    "b": {"fast": ([0.07, 0.001], [-0.05, 0.02]), "slow": ([0.14, 0.002], [-0.10, 0.03])},
}


def test_speed_ratios_follow_the_profile():
    ratios = speed_ratios(HARDWARE, [300, 500], "fast")
    assert ratios["fast"] == ([1.0], [1.0])  # the benchmark's own setting needs no ratio
    assert ratios["slow"][0] == pytest.approx([2.0, 2.0]) and ratios["slow"][1] == pytest.approx([1.5, 1.5])
    with pytest.raises(ValueError):
        speed_ratios(HARDWARE, [300], "medium")


def test_a_zero_slope_leaves_that_task_out_of_the_ratios():
    hardware = {**HARDWARE, "b": {"fast": ([0.07, 0.001], [-0.05, 0.0]), "slow": ([0.14, 0.002], [-0.10, 0.03])}}
    ratios = speed_ratios(hardware, [300, 500], "fast")
    assert ratios["slow"][1] == pytest.approx([1.5])  # only task "a" has a usable output slope
    assert len(ratios["slow"][0]) == 2
    sample = sample_frame([300, 400, 500], [40, 60, 80])
    assert len(estimate_all_settings(sample, [300, 400, 500] * 5, "fast", hardware)) == 2
    only_b = {"b": hardware["b"]}
    assert set(speed_ratios(only_b, [300], "fast")) == {"fast"}
    assert "positive output speed" in unavailable_settings(only_b, "fast")["slow"]


def test_a_task_without_a_setting_is_left_out_of_that_setting():
    hardware = {"a": HARDWARE["a"],
                "b": {"fast": HARDWARE["b"]["fast"], "medium": ([0.10, 0.0015], [-0.07, 0.025])}}
    ratios = speed_ratios(hardware, [300, 500], "fast")
    assert len(ratios["slow"][0]) == 1 and len(ratios["medium"][0]) == 1  # from "a" and "b" only
    assert unavailable_settings(hardware, "fast") == {}
    assert set(speed_ratios(hardware, [300], "slow")) == {"slow", "fast"}
    assert "both slow and medium" in unavailable_settings(hardware, "slow")["medium"]
    rows = {row["setting"]: row for row in estimate_all_settings(sample_frame([300, 400], [40, 60]), [300, 400] * 5,
                                                                 "fast", hardware)}
    assert rows["fast"]["ratio_tasks"] == 0 and rows["slow"]["ratio_tasks"] == 1


def test_all_settings_from_one_benchmark():
    sample = sample_frame([300, 400, 500, 600], [40, 60, 80, 100])
    job = [300, 400, 500, 600] * 10
    rows = {row["setting"]: row for row in estimate_all_settings(sample, job, "fast", HARDWARE)}
    assert rows["fast"]["duration_s"] == pytest.approx(estimate_job(sample, job)["duration_s"])
    expected_slow = 2 * 0.001 * sum(job) + 40 * (1.5 * 0.02 * 70 + 0.05)
    assert rows["slow"]["duration_s"] == pytest.approx(expected_slow)
    wider = {row["setting"]: row for row in estimate_all_settings(sample, job, "fast", HARDWARE, run_to_run=0.02)}
    assert wider["slow"]["high_s"] - wider["slow"]["low_s"] > rows["slow"]["high_s"] - rows["slow"]["low_s"]


POWER = {"a": {"fast": (120.0, 20.0), "slow": (80.0, 20.0)}, "b": {"fast": (130.0, 30.0), "slow": (90.0, 30.0)}}


def test_energy_is_duration_times_the_mean_power():
    energy = energy_estimate(3600.0, 3600.0, 3600.0, POWER, "fast")
    assert energy["energy_wh"] == pytest.approx(125.0) and energy["above_idle_wh"] == pytest.approx(100.0)
    assert energy["power_w"] == pytest.approx(125.0) and energy["idle_w"] == pytest.approx(25.0)
    assert energy["energy_low_wh"] < 125.0 < energy["energy_high_wh"]  # the tasks' power differs
    assert energy_estimate(3600.0, 3600.0, 3600.0, {"a": POWER["a"]}, "fast")["energy_high_wh"] == pytest.approx(120.0)
    assert energy_estimate(100.0, 90.0, 110.0, POWER, "medium") is None


def test_power_spread_is_pooled_over_the_settings():
    deviations = [120 / 125 - 1, 130 / 125 - 1, 80 / 85 - 1, 90 / 85 - 1]
    assert power_spread(POWER) == pytest.approx(np.sqrt(np.sum(np.square(deviations)) / 2))
    assert power_spread({"a": POWER["a"]}) == 0.0


def test_all_settings_carry_energy_when_power_is_given():
    sample = sample_frame([300, 400, 500, 600], [40, 60, 80, 100])
    power = {"a": {"fast": (120.0, 20.0)}, "b": {"fast": (130.0, 30.0)}}  # no power measured at "slow"
    rows = {row["setting"]: row for row in estimate_all_settings(sample, [300, 400, 500, 600] * 10, "fast",
                                                                 HARDWARE, power=power)}
    assert rows["fast"]["energy_wh"] == pytest.approx(125.0 * rows["fast"]["duration_s"] / 3600)
    assert rows["slow"]["energy_wh"] is None and rows["slow"]["duration_s"] > rows["fast"]["duration_s"]


def test_profile_power_matches_the_model():
    power = load_power()
    assert set(power) == {"classify", "summarize", "synth"}
    assert all(wall > idle > 0 for task in power.values() for wall, idle in task.values())


def test_run_to_run_is_the_pooled_relative_spread(tmp_path):
    path = tmp_path / "job_profile.csv"
    pd.DataFrame({"job": ["llm_a_10", "llm_a_10", "llm_b_5", "llm_c_7"], "n_runs": [3, 3, 1, 3],
                  "duration_s": [100.0, 200.0, 50.0, 10.0], "duration_sd_s": [3.0, 8.0, 5.0, 1.0]}).to_csv(path, index=False)
    assert run_to_run_sd(["a", "b"], path) == pytest.approx(np.sqrt((0.03 ** 2 + 0.04 ** 2) / 2))
    assert run_to_run_sd(["z"], path) == 0.0


def test_leave_one_task_out_on_the_measured_runs():
    groups, _, caps = evaluate_transfer.job_profiler.read_request_csv(evaluate_transfer.REQUEST_DIR)
    readings = evaluate_transfer.meter_readings(groups)
    table = evaluate_transfer.summarize(evaluate_transfer.replay(groups, sorted(caps), k=20, draws=2, seed=0,
                                                                 readings=readings))
    errors = table.pivot(index="task", columns="method", values="median_abs_error_pct")
    assert (errors.transfer < 10).all() and (errors.transfer < errors.no_transfer).all()
    energy = table.pivot(index="task", columns="method", values="energy_median_abs_error_pct")
    assert (energy.transfer < 10).all() and (table.energy_comparisons > 0).all()


def copy_requests(directory, remove, tasks=("summarize",)):
    """The measured request tables with the runs of `tasks` at 900 MHz either removed ("runs") or
    missing their first request ("one_request")."""
    lines = {name: (evaluate_transfer.REQUEST_DIR / name).read_text(encoding="utf-8-sig").splitlines()
             for name in ("llm_requests.csv", "llm_request_runs.csv")}
    runs = list(csv.DictReader(lines["llm_request_runs.csv"]))
    targets = {r["run_id"] for r in runs if r["task"] in tasks and r["clock_mhz"] == "900"
               and r["role"] == "measured"}
    column = lines["llm_requests.csv"][0].split(",").index("run_id")
    requests, dropped = [lines["llm_requests.csv"][0]], set()
    for line in lines["llm_requests.csv"][1:]:
        run_id = line.split(",")[column]
        if run_id in targets and (remove == "runs" or run_id not in dropped):
            dropped.add(run_id)
            continue
        requests.append(line)
    run_lines = lines["llm_request_runs.csv"]
    if remove == "runs":
        run_lines = [run_lines[0]] + [line for line, r in zip(run_lines[1:], runs) if r["run_id"] not in targets]
    (directory / "llm_requests.csv").write_text("\n".join(requests) + "\n", encoding="utf-8")
    (directory / "llm_request_runs.csv").write_text("\n".join(run_lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize("remove", ["runs", "one_request"])
def test_leave_one_task_out_with_missing_measurements(tmp_path, remove):
    """No runs (or only incomplete runs) of summarize at 900 MHz: no crash, the methods are compared on
    the same estimates, and the unusable runs are listed."""
    copy_requests(tmp_path, remove)
    groups, _, caps = evaluate_transfer.job_profiler.read_request_csv(tmp_path)
    tasks = sorted(caps)
    hardware, overhead = evaluate_transfer.fits_without(groups, tasks, "classify")
    assert ("900" in hardware["summarize"]) == (remove == "one_request") and "900" not in overhead["summarize"]
    assert evaluate_transfer.missing_runs(groups, tasks) == [("summarize", "900", r) for r in (1, 2, 3)]
    table = evaluate_transfer.summarize(evaluate_transfer.replay(groups, tasks, k=20, draws=1, seed=0))
    assert (table.groupby("task").comparisons.nunique() == 1).all()  # every method on the same estimates
    assert (table[table.method == "transfer"].median_abs_error_pct < 10).all()


def test_benchmark_setting_without_any_other_task_is_unavailable(tmp_path):
    """No classify or summarize runs at 900 MHz: with synth held out, no other task can carry a
    benchmark at 900, so those transfer estimates are reported as unavailable instead of failing."""
    copy_requests(tmp_path, "runs", tasks=("classify", "summarize"))
    groups, _, caps = evaluate_transfer.job_profiler.read_request_csv(tmp_path)
    table = evaluate_transfer.summarize(evaluate_transfer.replay(groups, sorted(caps), k=20, draws=1, seed=0))
    synth = table[table.task == "synth"].set_index("method")
    assert synth.loc["transfer", "unavailable"] > 0 and synth.loc["no_transfer", "unavailable"] == 0
    assert synth.comparisons.nunique() == 1  # every method on the same estimates
    assert (table[table.method == "transfer"].median_abs_error_pct < 10).all()


def test_task_without_shared_estimates_stays_in_the_summary():
    """If one method can never estimate a task, the task keeps its rows, with 0 comparisons and its
    unavailable counts, instead of disappearing from the table."""
    rows, comparison = [], 0
    for task in ("a", "b"):
        for _ in range(3):
            comparison += 1
            for method in ("transfer", "no_transfer", "profile_only"):
                available = not (task == "b" and method == "transfer")
                rows.append({"task": task, "measured_at": "full", "setting": "900", "same_setting": False,
                             "method": method, "comparison": comparison, "available": available,
                             "error_pct": 5.0 if available else np.nan, "covered": available,
                             "energy_error_pct": np.nan, "energy_covered": np.nan})
    table = evaluate_transfer.summarize(pd.DataFrame(rows)).set_index(["task", "method"])
    assert (table.loc["a"].comparisons == 3).all() and (table.loc["a"].unavailable == 0).all()
    b = table.loc["b"]
    assert set(b.index) == {"transfer", "no_transfer", "profile_only"}
    assert (b.comparisons == 0).all() and b.median_abs_error_pct.isna().all()
    assert b.loc["transfer", "unavailable"] == 3 and b.loc["no_transfer", "unavailable"] == 0


# A fake llama-server: one token per word, timings proportional to the token counts.
@pytest.fixture
def fake_server():
    class Handler(BaseHTTPRequestHandler):
        def reply(self, payload, status=200):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply({"status": "ok"})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/apply-template" and not SERVER["count_tokens"]:
                self.reply({"error": "not found"}, status=404)
            elif self.path == "/apply-template":
                self.reply({"prompt": " ".join(m["content"] for m in body["messages"])})
            elif self.path == "/tokenize":
                self.reply({"tokens": list(range(len(body["content"].split())))})
            else:
                SERVER["completions"] += 1
                prompt = len(" ".join(m["content"] for m in body["messages"]).split()) + TEMPLATE_EXTRA
                output = 12
                message = {"content": "Three sentences."}
                if SERVER["thinking"] == "tag":
                    message["content"] = "<think>Let me see.</think>" + message["content"]
                elif SERVER["thinking"] == "reasoning":
                    message["reasoning_content"] = "Let me see."
                self.reply({"choices": [{"message": message, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": prompt, "completion_tokens": output},
                            "timings": {"prompt_ms": 0.5 * prompt, "predicted_ms": 20.0 * output}})

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def job_file(tmp_path, n=30):
    path = tmp_path / "summarize_job.jsonl"
    rows = [{"id": str(i), "product": "Mortgage", "issue": "Late fee",
             "text": " ".join(["word"] * (20 + 10 * i))} for i in range(n)]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_benchmark_against_a_fake_server(fake_server, tmp_path):
    out = tmp_path / "out"
    code = run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                               "--sample-size", "8", "--out-dir", str(out)])
    assert code == 0
    saved = json.loads(next(out.glob("benchmark_summarize_*.json")).read_text())
    assert saved["method"] == "tokens" and saved["token_count_offset"] == pytest.approx(TEMPLATE_EXTRA)
    assert saved["requests"] == 30 and len(saved["sample"]) == 8
    assert saved["low_s"] <= saved["duration_s"] <= saved["high_s"]
    assert saved["benchmark_elapsed_s"] >= saved["sample_s"] > 0  # includes the warm-up and token counting
    assert all("text" not in row and "output" not in row for row in saved["sample"])


def test_benchmark_estimates_every_setting(fake_server, tmp_path):
    out = tmp_path / "out"
    run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                        "--sample-size", "8", "--setting", "full", "--out-dir", str(out)])
    saved = json.loads(next(out.glob("benchmark_summarize_*.json")).read_text())
    durations = {row["setting"]: row["duration_s"] for row in saved["settings"]}
    assert set(durations) == {"900", "1200", "1500", "1800", "2100", "full"}
    assert durations["900"] > durations["full"]
    for row in saved["settings"]:
        assert row["energy_low_wh"] <= row["energy_wh"] <= row["energy_high_wh"]
        assert 0 < row["above_idle_wh"] < row["energy_wh"]
    with pytest.raises(SystemExit):
        run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                            "--sample-size", "8", "--setting", "3000", "--out-dir", str(out)])


def test_without_token_counts_the_ratios_use_the_sample_tokens(fake_server, tmp_path, monkeypatch):
    monkeypatch.setitem(SERVER, "count_tokens", False)
    out = tmp_path / "out"
    run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                        "--sample-size", "8", "--setting", "full", "--out-dir", str(out)])
    saved = json.loads(next(out.glob("benchmark_summarize_*.json")).read_text())
    assert saved["method"] == "mean"
    sample_tokens = [row["prompt_tokens"] for row in saved["sample"]]
    expected = np.mean(speed_ratios(load_hardware(), sample_tokens, "full")["900"][0])
    slow = next(row for row in saved["settings"] if row["setting"] == "900")
    assert slow["prompt_scale"] == pytest.approx(expected)
    assert slow["prompt_scale"] != pytest.approx(np.mean(speed_ratios(load_hardware(), [0] * 30, "full")["900"][0]))


def profile_without(tmp_path, removals):
    """A copy of the repository's profile model without some (task, setting) fits."""
    model = json.loads(PROFILE_MODEL.read_text(encoding="utf-8"))
    for task, setting in removals:
        del model["tasks"][task]["settings"][setting]
    path = tmp_path / "model.json"
    path.write_text(json.dumps(model), encoding="utf-8")
    return path


def test_benchmark_with_a_profile_missing_a_task_at_the_setting(fake_server, tmp_path):
    """summarize has no 900 MHz fit: classify and synth still carry a benchmark at 900 to every setting."""
    out = tmp_path / "out"
    model = profile_without(tmp_path, [("summarize", "900")])
    run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                        "--sample-size", "8", "--setting", "900", "--profile-model", str(model), "--out-dir", str(out)])
    saved = json.loads(next(out.glob("benchmark_summarize_*.json")).read_text())
    assert {row["setting"] for row in saved["settings"]} == {"900", "1200", "1500", "1800", "2100", "full"}
    assert saved["unavailable_settings"] == {}


def test_unusable_setting_is_refused_before_any_request(fake_server, tmp_path, monkeypatch):
    monkeypatch.setitem(SERVER, "completions", 0)
    model = profile_without(tmp_path, [(task, "900") for task in ("classify", "summarize", "synth")])
    with pytest.raises(SystemExit):
        run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                            "--sample-size", "8", "--setting", "900", "--profile-model", str(model),
                            "--out-dir", str(tmp_path / "out")])
    assert SERVER["completions"] == 0


def test_settings_that_cannot_be_reached_are_reported(fake_server, tmp_path):
    out = tmp_path / "out"
    model = profile_without(tmp_path, [("classify", "900"), ("summarize", "900"), ("synth", "full")])
    run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                        "--sample-size", "8", "--setting", "full", "--profile-model", str(model), "--out-dir", str(out)])
    saved = json.loads(next(out.glob("benchmark_summarize_*.json")).read_text())
    assert "900" in saved["unavailable_settings"]
    assert "900" not in {row["setting"] for row in saved["settings"]}


@pytest.mark.parametrize("thinking", ["tag", "reasoning"])
def test_thinking_outputs_stop_the_benchmark(fake_server, tmp_path, monkeypatch, thinking):
    """The task runs count thinking outputs as failed, so the benchmark refuses them too."""
    monkeypatch.setitem(SERVER, "thinking", thinking)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="thinking"):
        run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path)), "--server-url", fake_server,
                            "--sample-size", "8", "--out-dir", str(out)])
    assert not list(out.glob("benchmark_*"))


def test_too_large_sample_is_rejected(fake_server, tmp_path):
    with pytest.raises(SystemExit):
        run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path, 5)),
                            "--server-url", fake_server, "--sample-size", "6"])


@pytest.mark.parametrize("count_tokens", [True, False])
def test_benchmark_output_imports_into_panel(fake_server, tmp_path, monkeypatch, count_tokens):
    """Verify that the panel accepts the actual benchmark CLI output."""
    monkeypatch.setitem(SERVER, "count_tokens", count_tokens)
    out = tmp_path / "out"

    assert run_benchmark.main([
        "--task", "summarize",
        "--input", str(job_file(tmp_path)),
        "--server-url", fake_server,
        "--sample-size", "8",
        "--setting", "full",
        "--out-dir", str(out),
    ]) == 0

    result_path = next(out.glob("benchmark_summarize_*.json"))
    panel_dir = Path(__file__).resolve().parents[2] / "panel"

    # Isolate the benchmark and panel profiler imports.
    code = """
import json
import math
import sys
from pathlib import Path

from benchmark_profiles import read_benchmark, benchmark_schedule_profile

raw = Path(sys.argv[1]).read_bytes()
original = json.loads(raw)
parsed = read_benchmark(raw)

assert parsed["request_count"] == original["requests"]
assert parsed["benchmark_method"] == original["method"]
assert parsed["benchmark_setting"] == "full"

for basis, column in (("wall", "energy_wh"), ("marginal", "above_idle_wh")):
    profile = benchmark_schedule_profile(parsed["benchmark_rows"], basis)
    assert len(profile) == len(original["settings"])
    for row in original["settings"]:
        setting = "full" if row["setting"] == "full" else "lgc_" + row["setting"]
        assert math.isclose(profile.loc[setting, "duration_s"], row["duration_s"])
        assert math.isclose(profile.loc[setting, "energy_kwh"], row[column] / 1000)
"""

    subprocess.run(
        [sys.executable, "-c", code, str(result_path)],
        cwd=panel_dir,
        check=True,
        timeout=60,
    )
