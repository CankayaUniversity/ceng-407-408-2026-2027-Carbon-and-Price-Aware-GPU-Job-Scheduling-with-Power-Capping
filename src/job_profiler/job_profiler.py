"""Train and apply the CO2RE request-duration and wall-energy profiles."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from io import TextIOWrapper
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median
from zipfile import ZipFile


CLOCKS = ("900", "1200", "1500", "1800", "2100", "full")
EXPECTED = {"classify": 480, "summarize": 120, "synth": 32}
CONTEXT = 4096
REPO = Path(__file__).resolve().parents[2]
SHELLY = REPO / "test/shelly-plug-test"


def regress(x, y):
    x_bar, y_bar = mean(x), mean(y)
    variance = sum((value - x_bar) ** 2 for value in x)
    slope = sum((a - x_bar) * (b - y_bar) for a, b in zip(x, y)) / variance if variance else 0
    return [y_bar - slope * x_bar, slope]


def estimate(coefficients, tokens):
    intercept, slope = coefficients
    return max(0, intercept + slope * tokens)


def read_archive(path):
    groups, audit, caps = defaultdict(list), {}, defaultdict(set)
    with ZipFile(path) as archive:
        manifest, = (name for name in archive.namelist() if name.endswith("/MANIFEST.csv"))
        root = manifest.rsplit("/", 1)[0]
        with TextIOWrapper(archive.open(manifest), encoding="utf-8-sig") as stream:
            entries = list(csv.DictReader(stream))
        seen = set()
        for entry in entries:
            task, clock, role = (entry[key] for key in ("task", "clock_mhz", "role"))
            expected = EXPECTED[task]
            counts = audit.setdefault(task, Counter())
            base = f"{root}/{task}/{entry['file']}"
            if role == "measured":
                key = task, clock, int(entry["repeat"])
                if clock not in CLOCKS or key[2] not in (1, 2, 3) or key in seen or not entry["run_id"]:
                    raise ValueError(f"Invalid manifest entry: {entry}")
                seen.add(key)
                counts["expected"] += expected
            elif role != "warmup":
                raise ValueError(f"Unknown manifest role: {role}")

            rows, identifiers = [], set()
            total = 0
            try:
                with TextIOWrapper(archive.open(base), encoding="utf-8-sig") as stream:
                    for line in stream:
                        if not line.strip():
                            continue
                        total += 1
                        try:
                            item = json.loads(line)
                            identifier = str(item["id"])
                            values = [float(item[field]) for field in (
                                "prompt_tokens", "completion_tokens", "prompt_ms", "predicted_ms"
                            )]
                            if (item.get("task") != task or item.get("finish_reason") not in ("stop", "length")
                                or any(not isfinite(value) or value < 0 for value in values)
                                or identifier in identifiers):
                                raise ValueError("Invalid or duplicate request")
                        except (KeyError, TypeError, ValueError):
                            counts[f"{role}_invalid"] += 1
                            continue
                        identifiers.add(identifier)
                        rows.append((identifier, values[0], values[1], values[2] / 1000, values[3] / 1000))
                        counts[f"{role}_capped"] += item["finish_reason"] == "length"
            except KeyError:
                counts[f"{role}_missing_files"] += 1
            counts[f"{role}_rows"] += total
            counts[f"{role}_valid"] += len(rows)
            counts[f"{role}_missing"] += max(0, expected - total)
            counts[f"{role}_extra"] += max(0, total - expected)
            if role == "warmup":
                continue
            try:
                summary = json.loads(archive.read(base.removesuffix(".jsonl") + "_summary.json"))
            except KeyError:
                counts["missing_summaries"] += 1
                summary = {}
            counts["summary_failed"] += summary.get("n_failed", 0)
            if "request_parameters" in summary:
                caps[task].add(summary["request_parameters"]["max_tokens"])
            wall = summary.get("wall_clock_seconds") if len(rows) == expected and not summary.get("n_failed") else None
            overhead = (wall - sum(row[3] + row[4] for row in rows)) / len(rows) if wall else None
            groups[task, clock].append(dict(rows=rows, wall=wall, overhead=overhead, run_id=entry["run_id"]))
        for task, expected in EXPECTED.items():
            counts = audit[task]
            counts["measured_missing_runs"] = 18 - sum(key[0] == task for key in seen)
            counts["measured_missing"] += counts["measured_missing_runs"] * expected
            counts["expected"] = 18 * expected
            if len(caps[task]) != 1:
                raise ValueError(f"{task}: expected one consistent output limit, found {caps[task]}")
    return groups, audit, {task: values.pop() for task, values in caps.items()}


def fits(rows):
    _, prompt, output, read, write = zip(*rows)
    return regress(prompt, read), regress(output, write)


def output_fit(rows):
    # Weight each document equally, even if it has a different number of observations.
    documents = defaultdict(list)
    for identifier, prompt, output, *_ in rows:
        documents[identifier].append((prompt, output))
    examples = [(mean(x for x, _ in v), mean(y for _, y in v)) for v in documents.values()]
    x, y = zip(*examples)
    return [mean(y), 0], regress(x, y)


def bounded_output(fit, prompt, cap):
    return min(cap, max(1, round(estimate(fit, prompt))))


def fold(identifier):
    return int.from_bytes(sha256(identifier.encode()).digest()[:4], "big") % 5


def duration(read, write, prompt, output):
    return estimate(read, prompt) + estimate(write, output)


def validate_documents(settings, all_rows, cap):
    errors = defaultdict(lambda: defaultdict(list))
    for part in range(5):
        average, linear = output_fit([row for row in all_rows if fold(row[0]) != part])
        for clock, runs in settings.items():
            rows = [row for run in runs for row in run["rows"]]
            train = [row for row in rows if fold(row[0]) != part]
            read, write = fits(train)
            baseline = mean(row[3] + row[4] for row in train)
            for identifier, prompt, output, prompt_s, output_s in rows:
                if fold(identifier) != part:
                    continue
                actual = prompt_s + output_s
                predicted = {name: bounded_output(fit, prompt, cap)
                             for name, fit in (("mean", average), ("linear", linear))}
                for name, value in predicted.items():
                    errors[clock][f"{name}_output_mae_tokens"].append(abs(value - output))
                    errors[clock][f"{name}_output_mae_s"].append(
                        abs(duration(read, write, prompt, value) - actual))
                errors[clock]["actual_output_mae_s"].append(abs(duration(read, write, prompt, output) - actual))
                errors[clock]["constant_duration_mae_s"].append(abs(baseline - actual))
    return {clock: {name: mean(values) for name, values in metrics.items()}
            for clock, metrics in errors.items()}


def validate_runs(runs, cap):
    errors = []
    for held in runs:
        others = [run for run in runs if run is not held and run["overhead"] is not None]
        if not others or held["wall"] is None:
            continue
        rows = [row for run in others for row in run["rows"]]
        read, write = fits(rows)
        average, _ = output_fit(rows)
        overhead = max(0, mean(run["overhead"] for run in others))
        predicted = sum(duration(read, write, row[1], bounded_output(average, row[1], cap)) + overhead
                        for row in held["rows"])
        errors.append(abs(predicted - held["wall"]))
    return {"n": len(errors), "mae_s": mean(errors) if errors else None}


def raw_power(path):
    """Integrate sample-and-hold wall watts over load intervals (Shelly convention)."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    idle, seconds, watt_seconds, watts = [], 0.0, 0.0, None
    for row, following in zip(rows, rows[1:]):
        if row["wall_w"]:
            watts = float(row["wall_w"])
            if row["phase"] == "idle1":
                idle.append(watts)
        if row["phase"] == "load":
            start, end = (datetime.fromisoformat(r["ts_utc"].replace("Z", "+00:00")) for r in (row, following))
            gap = (end - start).total_seconds()
            if watts is None or not isfinite(watts) or watts < 0 or not 0 < gap <= 5:
                raise ValueError(f"Invalid wall meter sample or gap in {path.name}")
            seconds += gap
            watt_seconds += watts * gap
    if not seconds:
        raise ValueError(f"No measured load in {path.name}")
    return watt_seconds / seconds, median(idle) if idle else None


def train(archive, meter_dir, proxy_path):
    groups, audit, caps = read_archive(archive)
    proxy = {}
    if proxy_path:
        with proxy_path.open(newline="", encoding="utf-8-sig") as stream:
            proxy = {row["setting"]: row for row in csv.DictReader(stream)
                     if row["job"] == "llm_qwen35_9b_27req"}
    baselines = {}
    baseline_path = SHELLY / "results/job_profile.csv"
    if baseline_path.is_file() and meter_dir.resolve() == (SHELLY / "data/raw/sweeps").resolve():
        with baseline_path.open(encoding="utf-8-sig") as stream:
            baselines = {(r["job"], r["setting"]): float(r["idle_w"]) for r in csv.DictReader(stream)
                     if r.get("idle_w")}
    model = {"version": 1, "gpu": "RTX 4060 Laptop", "context_tokens": CONTEXT, "tasks": {}}
    report = {"audit": audit, "validation": {}}
    for task, cap in caps.items():
        settings = {clock: groups[task, clock] for clock in CLOCKS}
        all_rows = [row for runs in settings.values() for run in runs for row in run["rows"]]
        metrics = validate_documents(settings, all_rows, cap)
        average, linear = output_fit(all_rows)
        # Keep the mean unless linear improves duration across all settings.
        method = "linear" if all(m["linear_output_mae_s"] < m["mean_output_mae_s"]
                                 for m in metrics.values()) else "mean"
        task_model = {"output_cap": cap, "mean": average, "linear": linear,
                      "output_method": method, "settings": {}}
        model["tasks"][task] = task_model
        report["validation"][task] = {"documents": metrics, "runs": {}, "energy": {},
                                      "output_method": method, "mean_output_tokens": average[0]}
        for clock, runs in settings.items():
            rows = [row for run in runs for row in run["rows"]]
            read, write = fits(rows)
            overheads = [run["overhead"] for run in runs if run["overhead"] is not None]
            config = {"read": read, "write": write, "overhead_s": max(0, mean(overheads)) if overheads else 0}
            power, idle, sources = [], [], []
            for run in runs:
                path = meter_dir / f"run_{run['run_id']}.csv"
                if path.is_file():
                    watts, idle_w = raw_power(path)
                    power.append(watts)
                    if idle_w is not None:
                        idle.append(idle_w)
                    sources.append(path.name.split("_", 2)[-1])
            key = "full" if clock == "full" else f"lgc_{clock}"
            config.update(wall_w=mean(power) if power else None, idle_w=mean(idle) if idle else None,
                          power_kind="matched_wall_meter" if power else "unavailable",
                          power_sources=sources, meter_runs=len(power))
            job_name = f"llm_{task}_{EXPECTED[task]}"
            if power and (job_name, key) in baselines:
                config["idle_w"] = baselines[job_name, key]
            if not power and key in proxy:
                sample = proxy[key]
                config.update(wall_w=float(sample["avg_wall_w"]),
                              idle_w=(float(sample["energy_wh"]) - float(sample["above_idle_wh"]))
                              * 3600 / float(sample["duration_s"]),
                              power_kind="llama_bench_proxy",
                              power_sources=[f"{proxy_path.name}:llm_qwen35_9b_27req:{key}"])
            task_model["settings"][clock] = config
            report["validation"][task]["runs"][clock] = validate_runs(runs, cap)
            report["validation"][task]["energy"][clock] = {
                "matched_runs": sources, "expected_runs": 3, "power_kind": config["power_kind"],
                "overhead_runs": len(overheads), "overhead_s": config["overhead_s"]}
    return model, report


def predict(model, task, requests, job=None, energy_basis="above_idle"):
    if model["version"] != 1 or not requests or energy_basis not in ("wall", "above_idle"):
        raise ValueError("Invalid model version, request list or energy basis")
    profile = model["tasks"][task]
    tokens = []
    for prompt, output, cap in requests:
        cap = profile["output_cap"] if cap is None else cap
        if not 0 < prompt or not 0 < cap or prompt + cap > model["context_tokens"]:
            raise ValueError("Prompt plus configured output limit must fit the context")
        output = bounded_output(profile[profile["output_method"]], prompt, cap) if output is None else output
        if not 0 <= output <= cap:
            raise ValueError("Estimated output exceeds the configured server limit")
        tokens.append((prompt, output))
    rows = []
    for clock, config in profile["settings"].items():
        seconds = sum(duration(config["read"], config["write"], x, y) + config["overhead_s"] for x, y in tokens)
        watts, idle = config["wall_w"], config["idle_w"]
        if energy_basis == "above_idle" and watts is not None:
            watts = max(0, watts - idle) if idle is not None else None
        wh = watts * seconds / 3600 if watts is not None else None
        rows.append(dict(job=job or task, task=task, gpu=model["gpu"],
                         setting="full" if clock == "full" else f"lgc_{clock}",
                         clock_mhz=None if clock == "full" else int(clock), duration_s=seconds,
                         energy_wh=wh, energy_kwh=wh / 1000 if wh is not None else None,
                         energy_basis=energy_basis, power_w=watts, power_kind=config["power_kind"],
                         power_source="; ".join(config["power_sources"]), n_runs=config["meter_runs"],
                         requests=len(tokens), estimated_output_tokens=sum(y for _, y in tokens)))
    return rows


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("train")
    fit.add_argument("--archive", type=Path, required=True)
    fit.add_argument("--meter-dir", type=Path, default=SHELLY / "data/raw/sweeps")
    fit.add_argument("--benchmark-proxy", type=Path)
    fit.add_argument("--model", type=Path, required=True)
    fit.add_argument("--report", type=Path, required=True)
    inference = commands.add_parser("predict")
    inference.add_argument("--model", type=Path, required=True)
    inference.add_argument("--task", choices=EXPECTED, required=True)
    inputs = inference.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt-tokens", type=int)
    inputs.add_argument("--requests-json", type=Path, help="List of [prompt tokens, output estimate, server cap]")
    inference.add_argument("--output-tokens", type=int)
    inference.add_argument("--energy-basis", choices=("wall", "above_idle"), default="above_idle")
    inference.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.command == "train":
        model, report = train(args.archive, args.meter_dir, args.benchmark_proxy)
        write_json(args.model, model)
        write_json(args.report, report)
        return
    model = json.loads(args.model.read_text(encoding="utf-8"))
    if args.requests_json:
        requests = json.loads(args.requests_json.read_text(encoding="utf-8-sig"))
    else:
        requests = [(args.prompt_tokens, args.output_tokens, None)]
    rows = predict(model, args.task, requests, energy_basis=args.energy_basis)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
