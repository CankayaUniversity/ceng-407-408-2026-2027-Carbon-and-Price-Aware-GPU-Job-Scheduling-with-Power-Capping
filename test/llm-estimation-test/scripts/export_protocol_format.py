"""Exports the LLM prefill/decode jobs in the file format of test/shelly-plug-test.

The measurement protocol (MEASUREMENT_PROTOCOL.md, section 8) asks for the same
files on every computer. This folder records in its own format (one recorder
run per GPU setting, many jobs inside), so this script cuts it into the
protocol's files, one per job:

  runs.csv          one row per job, columns as in shelly-plug-test runs.csv
  run_<run_id>.csv  1 s samples of the job, with --pad-s seconds before
                    (phase idle1) and after (phase idle2)

Energy values are taken from results/measurement_summary.csv, so they are the
same numbers as in the rest of this folder. Run build_summary.py first.

Differences from a protocol sweep (kept, not hidden):
  - no control run and no cool-down below 50 C before each job
  - idle phases are the 10 s pauses between jobs, not 30 s
  - idle_w is the separate idle run of the session (NVML off), because NVML
    polling raises idle power on this laptop (observer effect)

Example:
  python scripts/export_protocol_format.py   -> results/protocol_format/
"""

import argparse
import csv
import json
import os

from analyze_job import load_samples, ts

DEVICE = "pc-2"
RUNS_COLUMNS = ["run_id", "device", "label", "mode", "cpu_load", "start_utc",
                "end_utc", "duration_s", "work_done", "idle_w",
                "wall_energy_wh", "above_idle_wh", "gpu_energy_wh",
                "avg_clock_mhz", "max_temp_c", "log_file"]
SAMPLE_COLUMNS = ["ts_utc", "device", "label", "phase", "wall_w",
                  "wall_energy_wh", "gpu_power_w", "gpu_util_pct",
                  "gpu_temp_c", "gpu_clock_mhz", "work_done"]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--summary", default="results/measurement_summary.csv")
  p.add_argument("--raw", default="data/raw")
  p.add_argument("--out", default="results/protocol_format")
  p.add_argument("--pad-s", type=float, default=10,
                 help="Seconds of samples kept before and after each job")
  a = p.parse_args()

  with open(a.summary, encoding="utf-8") as f:
    jobs = [r for r in csv.DictReader(f)
            if r["job_type"].startswith("llm_") and r["valid"] == "True"]
  # Job start/end times are in job_log.jsonl (the summary row only has the
  # start of the recorder run).
  with open(os.path.join(a.raw, "job_log.jsonl"), encoding="utf-8") as f:
    windows = {r["tag"]: r for r in map(json.loads, f)}
  os.makedirs(a.out, exist_ok=True)

  out_rows, cache = [], {}
  for j in jobs:
    if j["run_id"] not in cache:  # read each recorder run only once
      cache[j["run_id"]] = load_samples(os.path.join(a.raw, j["run_id"]))
    samples = cache[j["run_id"]]
    run_id = f"{DEVICE}_{j['job_tag']}"
    log_file = f"run_{run_id}.csv"
    w = windows[j["job_tag"]]
    t0, t1 = ts(w["start_utc"]), ts(w["end_utc"])

    with open(os.path.join(a.out, log_file), "w", newline="",
              encoding="utf-8") as f:
      wr = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
      wr.writeheader()
      for s in samples:
        t = ts(s["t_utc"])
        if not t0 - a.pad_s <= t <= t1 + a.pad_s:
          continue
        phase = "idle1" if t < t0 else ("idle2" if t > t1 else "load")
        wr.writerow({
            "ts_utc": s["t_utc"], "device": DEVICE, "label": j["job_tag"],
            "phase": phase, "wall_w": s["wall_w"],
            "wall_energy_wh": s["wall_energy_wh"],
            "gpu_power_w": s["gpu_w_sensor"], "gpu_util_pct": s["gpu_util_pct"],
            "gpu_temp_c": s["gpu_temp_c"], "gpu_clock_mhz": s["gpu_clk_mhz"],
            "work_done": j["tokens_total"] if phase != "idle1" else 0})
    out_rows.append({
        "run_id": run_id, "device": DEVICE, "label": j["job_tag"],
        "mode": "command", "cpu_load": False,
        "start_utc": w["start_utc"], "end_utc": w["end_utc"],
        "duration_s": j["duration_s"], "work_done": j["tokens_total"],
        "idle_w": j["idle_ref_w"], "wall_energy_wh": j["gross_wh"],
        "above_idle_wh": j["net_wh"], "gpu_energy_wh": j["gpu_wh"],
        "avg_clock_mhz": round(float(j["gpu_clk_mean"])),
        "max_temp_c": j["gpu_temp_max"], "log_file": log_file})

  with open(os.path.join(a.out, "runs.csv"), "w", newline="",
            encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=RUNS_COLUMNS)
    wr.writeheader()
    wr.writerows(out_rows)
  print(f"{len(out_rows)} jobs -> {a.out}/runs.csv and run_*.csv")


if __name__ == "__main__":
  main()
