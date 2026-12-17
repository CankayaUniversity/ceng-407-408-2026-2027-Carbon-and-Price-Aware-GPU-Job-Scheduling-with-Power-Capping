import csv
import json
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
from transfer import estimate_all_settings, load_hardware, run_to_run_sd, speed_ratios

TEMPLATE_EXTRA = 7  # tokens the fake completion endpoint counts beyond /apply-template + /tokenize
SERVER = {"count_tokens": True}  # False: the fake server has no /apply-template, so counting fails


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


def test_replay_of_logged_runs(tmp_path):
    runs = pd.DataFrame({"task": ["summarize"], "run_id": ["r1"], "clock_mhz": ["900"], "role": ["measured"],
                         "n_items": [30], "n_failed": [0], "wall_clock_seconds": [30 * 1.5]})
    requests = pd.DataFrame({"task": "summarize", "run_id": "r1", "request_index": range(30),
                             "prompt_tokens": 500, "completion_tokens": 100,
                             "prompt_ms": 500.0, "predicted_ms": 900.0})
    runs.to_csv(tmp_path / "llm_request_runs.csv", index=False)
    requests.to_csv(tmp_path / "llm_requests.csv", index=False)
    loaded = evaluate_sampling.load_runs(tmp_path)
    assert loaded[0]["overhead_s"] == pytest.approx(0.1)
    table = evaluate_sampling.summarize(evaluate_sampling.replay(loaded, [5, 10], draws=5, seed=0))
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
    assert ratios["fast"] == ([1.0, 1.0], [1.0, 1.0])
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
    with pytest.raises(ValueError, match="no positive output speed"):
        speed_ratios({"b": hardware["b"]}, [300], "fast")


def test_all_settings_from_one_benchmark():
    sample = sample_frame([300, 400, 500, 600], [40, 60, 80, 100])
    job = [300, 400, 500, 600] * 10
    rows = {row["setting"]: row for row in estimate_all_settings(sample, job, "fast", HARDWARE)}
    assert rows["fast"]["duration_s"] == pytest.approx(estimate_job(sample, job)["duration_s"])
    expected_slow = 2 * 0.001 * sum(job) + 40 * (1.5 * 0.02 * 70 + 0.05)
    assert rows["slow"]["duration_s"] == pytest.approx(expected_slow)
    wider = {row["setting"]: row for row in estimate_all_settings(sample, job, "fast", HARDWARE, run_to_run=0.02)}
    assert wider["slow"]["high_s"] - wider["slow"]["low_s"] > rows["slow"]["high_s"] - rows["slow"]["low_s"]


def test_run_to_run_is_the_pooled_relative_spread(tmp_path):
    path = tmp_path / "job_profile.csv"
    pd.DataFrame({"job": ["llm_a_10", "llm_a_10", "llm_b_5", "llm_c_7"], "n_runs": [3, 3, 1, 3],
                  "duration_s": [100.0, 200.0, 50.0, 10.0], "duration_sd_s": [3.0, 8.0, 5.0, 1.0]}).to_csv(path, index=False)
    assert run_to_run_sd(["a", "b"], path) == pytest.approx(np.sqrt((0.03 ** 2 + 0.04 ** 2) / 2))
    assert run_to_run_sd(["z"], path) == 0.0


def test_leave_one_task_out_on_the_measured_runs():
    groups, _, caps = evaluate_transfer.job_profiler.read_request_csv(evaluate_transfer.REQUEST_DIR)
    table = evaluate_transfer.summarize(evaluate_transfer.replay(groups, sorted(caps), k=20, draws=2, seed=0))
    errors = table.pivot(index="task", columns="method", values="median_abs_error_pct")
    assert (errors.transfer < 10).all() and (errors.transfer < errors.no_transfer).all()


def test_leave_one_task_out_with_an_incomplete_run(tmp_path):
    """One request missing from a run: that run has no wall time and is skipped, the rest still works."""
    for name in ("llm_requests.csv", "llm_request_runs.csv"):
        (tmp_path / name).write_bytes((evaluate_transfer.REQUEST_DIR / name).read_bytes())
    with (tmp_path / "llm_request_runs.csv").open(encoding="utf-8-sig") as stream:
        target = next(r["run_id"] for r in csv.DictReader(stream) if r["task"] == "summarize"
                      and r["clock_mhz"] == "900" and r["role"] == "measured" and r["repeat"] == "2")
    lines = (tmp_path / "llm_requests.csv").read_text(encoding="utf-8-sig").splitlines()
    column = lines[0].split(",").index("run_id")
    first = next(i for i, line in enumerate(lines) if i and line.split(",")[column] == target)
    (tmp_path / "llm_requests.csv").write_text("\n".join(lines[:first] + lines[first + 1:]) + "\n", encoding="utf-8")

    groups, _, caps = evaluate_transfer.job_profiler.read_request_csv(tmp_path)
    hardware, overhead = evaluate_transfer.fits_without(groups, sorted(caps), "classify")
    assert np.isfinite(overhead["summarize"]["900"])
    table = evaluate_transfer.summarize(evaluate_transfer.replay(groups, sorted(caps), k=20, draws=1, seed=0))
    assert (table[table.method == "transfer"].median_abs_error_pct < 10).all()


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
                prompt = len(" ".join(m["content"] for m in body["messages"]).split()) + TEMPLATE_EXTRA
                output = 12
                self.reply({"choices": [{"message": {"content": "Three sentences."}, "finish_reason": "stop"}],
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


def test_too_large_sample_is_rejected(fake_server, tmp_path):
    with pytest.raises(SystemExit):
        run_benchmark.main(["--task", "summarize", "--input", str(job_file(tmp_path, 5)),
                            "--server-url", fake_server, "--sample-size", "6"])
