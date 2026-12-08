"""Analysis of the LLM task sweeps on pc-2, with the same code as pc-1.

task_sweep.py records in this folder's format (recorder.py samples.csv, one
folder per run). This script:

  1. cuts every run of a sweep into test/shelly-plug-test's run file format
     (phases idle1 / load / idle2) -> results/task_sweeps/<task>/run_<run_id>.csv
  2. runs Efe's analysis functions (shelly-plug-test/scripts/analyze_sweep.py,
     imported, not changed) on them -> results/task_sweeps/<task>_runs.csv and
     <task>_summary.csv, same columns as shelly-plug-test/results/
  3. adds the second idle definition of this folder: the separate idle run
     with NVML off of the same day (columns *_nvml_off), because NVML polling raises idle power
     on this laptop
  4. prefill/decode speed per clock from the tokens and times of run_tasks.py
     -> results/task_sweeps/<task>_tokens.csv
  5. checks that the answers are the same at every clock (like Efe's
     <task>_output_check.csv) -> results/task_sweeps/<task>_output_check.csv
  6. job profile for the scheduler (shelly-plug-test format)
     -> results/task_sweeps/job_profile_pc-2.csv
  7. compares the % change against full speed with pc-1
     -> results/task_sweeps/compare_pc1_pc2.csv and compare_pc1_pc2.png

Needs pandas and matplotlib (as shelly-plug-test). Run from
test/llm-estimation-test:
  python scripts/task_analysis.py
"""

import argparse
import csv
import glob
import json
import os
import shutil
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from analyze_job import load_samples, ts

HERE = os.path.dirname(os.path.abspath(__file__))
EFE = os.path.normpath(os.path.join(HERE, "..", "..", "shelly-plug-test"))
sys.path.insert(0, os.path.join(EFE, "scripts"))
import analyze_sweep as efe  # noqa: E402
import build_job_profile as efe_profile  # noqa: E402

DEVICE = "pc-2"
SAMPLE_COLUMNS = ["ts_utc", "device", "label", "phase", "wall_w",
                  "wall_energy_wh", "gpu_power_w", "gpu_util_pct",
                  "gpu_temp_c", "gpu_clock_mhz", "work_done"]
CLOCK_ORDER = ["900", "1200", "1500", "1800", "2100", "full"]
PC1, PC2, INK, MUTED, GRID = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b", "#e6e6e6"


def job_records(log):
  """Last job_log record per tag (a tag is written once per run)."""
  with open(log, encoding="utf-8") as f:
    return {r["tag"]: r for r in map(json.loads, f) if r.get("job_type", "").startswith("task_")}


def export_runs(task, raw, jobs, out):
  """Writes run_<run_id>.csv in shelly-plug-test format and the plan file."""
  os.makedirs(out, exist_ok=True)
  plan = list(csv.DictReader(open(os.path.join(raw, f"{task}_{DEVICE}_plan.csv"), encoding="utf-8")))
  for p in plan:
    if p["status"] != "done":
      continue
    job = jobs[p["label"]]
    t0, t1 = ts(job["start_utc"]), ts(job["end_utc"])
    with open(os.path.join(out, f"run_{p['run_id']}.csv"), "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=SAMPLE_COLUMNS)
      w.writeheader()
      for s in load_samples(os.path.join(raw, p["run_id"])):
        t = ts(s["t_utc"])
        phase = "idle1" if t < t0 else ("idle2" if t > t1 else "load")
        w.writerow({"ts_utc": s["t_utc"], "device": DEVICE, "label": p["label"],
                    "phase": phase, "wall_w": s["wall_w"],
                    "wall_energy_wh": s["wall_energy_wh"],
                    "gpu_power_w": s["gpu_w_sensor"], "gpu_util_pct": s["gpu_util_pct"],
                    "gpu_temp_c": s["gpu_temp_c"], "gpu_clock_mhz": s["gpu_clk_mhz"],
                    "work_done": 0 if phase == "idle1" else 1})
  shutil.copy(os.path.join(raw, f"{task}_{DEVICE}_plan.csv"), os.path.join(out, f"{task}_plan.csv"))
  return plan


def nvml_off_idle_w(raw, run_ids, skip_s):
  """Median wall power of the separate idle runs (NVML off), first skip_s s left out."""
  vals = []
  for run_id in run_ids:
    rows = load_samples(os.path.join(raw, run_id))
    vals += [float(r["wall_w"]) for r in rows[skip_s:] if r["wall_w"]]
  return st.median(vals)


def analyze(task, folder, idle_off_w, res):
  """Efe's analysis, unchanged, plus the NVML-off idle columns."""
  runs = efe.drop_invalid(efe.load_runs(folder, f"{task}_plan.csv"))
  runs, idle_w, _ = efe.add_energy_columns(runs)
  summary = efe.add_idle_column(efe.summarize(runs), idle_w)
  runs["above_idle_nvml_off_wh"] = runs.wall_energy_wh - idle_off_w * runs.duration_s / 3600
  extra = runs.groupby("clock").above_idle_nvml_off_wh.mean()
  summary["above_idle_nvml_off_wh"] = extra
  summary["above_idle_nvml_off_wh_diff_pct"] = 100 * (extra / extra["full"] - 1)
  summary["idle_nvml_off_w"] = idle_off_w
  runs.round(4).to_csv(os.path.join(res, f"{task}_runs.csv"), index=False)
  summary.round(3).to_csv(os.path.join(res, f"{task}_summary.csv"))
  return summary


def tokens(task, plan, jobs, res):
  """Prefill (input) and decode (output) speed per clock, from run_tasks.py."""
  rows = []
  for clock in [c for c in CLOCK_ORDER if any(p["clock"] == c for p in plan)]:
    js = [jobs[p["label"]] for p in plan if p["clock"] == clock and p["status"] == "done"]
    rows.append({"clock": clock, "n": len(js),
                 "n_requests": js[0]["n_requests"], "n_failed": sum(j["n_failed"] for j in js),
                 "tokens_in": js[0]["tokens_in"], "tokens_out": js[0]["tokens_out"],
                 "duration_s": st.mean(j["duration_s"] for j in js),
                 "prefill_s": st.mean(j["prefill_s"] for j in js),
                 "decode_s": st.mean(j["decode_s"] for j in js)})
  full = rows[-1]
  for r in rows:
    r["prefill_tps"] = r["tokens_in"] / r["prefill_s"]
    r["decode_tps"] = r["tokens_out"] / r["decode_s"]
    r["other_s"] = r["duration_s"] - r["prefill_s"] - r["decode_s"]
    # token model: duration = a * input + b * output + c * requests
    r["a_s_per_1k_in"] = 1000 * r["prefill_s"] / r["tokens_in"]
    r["b_s_per_1k_out"] = 1000 * r["decode_s"] / r["tokens_out"]
    r["c_s_per_request"] = r["other_s"] / r["n_requests"]
    for k in ["duration_s", "prefill_s", "decode_s"]:
      r[k.replace("_s", "_slowdown_pct")] = 100 * (r[k] / full[k] - 1)
  df = pd.DataFrame(rows)
  df.round(3).to_csv(os.path.join(res, f"{task}_tokens.csv"), index=False)
  return df


def output_check(task, plan, out_root, res):
  """Answers of every run vs. the first full-speed run (same id -> same text?)."""
  def answers(label):
    f = sorted(glob.glob(os.path.join(out_root, task, label, "*.jsonl")))[-1]
    return {r["id"]: r["output"] for r in map(json.loads, open(f, encoding="utf-8")) if r.get("id")}
  ref_label = sorted(p["label"] for p in plan if p["clock"] == "full")[0]
  ref = answers(ref_label)
  rows = []
  for p in sorted(plan, key=lambda p: p["label"]):
    a = answers(p["label"])
    rows.append({"label": p["label"], "clock": p["clock"], "reference": ref_label,
                 "n": len(a), "identical": sum(a.get(k) == v for k, v in ref.items())})
  pd.DataFrame(rows).to_csv(os.path.join(res, f"{task}_output_check.csv"), index=False)
  return rows


PROFILE_JOBS = {
    "classify": ("llm_classify_480", "classification of 480 CFPB complaints (classify_test.jsonl)"),
    "summarize": ("llm_summarize_120", "three-sentence summaries of 120 CFPB complaints (summarize_test.jsonl)"),
    "synth": ("llm_synth_32", "32 synthetic CFPB-style complaints (synth_spec.jsonl)"),
}


def job_profile(tasks, res):
  """Scheduler input for pc-2, same job names and columns as shelly-plug-test's
  job_profile.csv (built with its build_job_profile.py function)."""
  path = os.path.join(res, f"job_profile_{DEVICE}.csv")
  with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f, lineterminator=chr(13) + chr(10))  # CRLF, as build_job_profile.py
    w.writerow(efe_profile.COLUMNS)
    for task in tasks:
      job, what = PROFILE_JOBS[task]
      desc = f"Qwen3.5-4B Q4_K_M on {DEVICE} (RTX 3060 Laptop), {what}, llama-server, run_tasks.py"
      w.writerows(efe_profile.profile_rows(job, task, desc, res))
  return path


def compare(tasks, summaries, res):
  rows = []
  for task in tasks:
    pc1 = pd.read_csv(os.path.join(EFE, "results", f"{task}_summary.csv"), dtype={"clock": str}).set_index("clock")
    pc2 = summaries[task]
    for clock in CLOCK_ORDER:
      if clock not in pc1.index:
        continue
      r = {"task": task, "clock": clock}
      for dev, s in [("pc1", pc1), ("pc2", pc2)]:
        has = clock in s.index
        r[f"{dev}_mhz"] = round(s.loc[clock, "mhz"]) if has else None
        r[f"{dev}_duration_s"] = s.loc[clock, "duration_s"] if has else None
        r[f"{dev}_duration_pct"] = 100 * (s.loc[clock, "duration_ratio"] - 1) if has else None
        for col in ["wall_energy_wh", "above_idle_wh", "gpu_energy_wh"]:
          r[f"{dev}_{col}_pct"] = s.loc[clock, f"{col}_diff_pct"] if has else None
      rows.append(r)
  df = pd.DataFrame(rows)
  df.round(2).to_csv(os.path.join(res, "compare_pc1_pc2.csv"), index=False)
  return df


def plot(df, tasks, path):
  names = {"classify": "Classification", "synth": "Synthetic data", "summarize": "Summarization"}
  fig, axes = plt.subplots(len(tasks), 2, figsize=(10, 3.6 * len(tasks)), dpi=150, squeeze=False)
  for i, task in enumerate(tasks):
    d = df[df.task == task]
    for ax, col, title in [(axes[i][0], "duration_pct", "duration"),
                           (axes[i][1], "wall_energy_wh_pct", "wall energy")]:
      xpos = {c: i for i, c in enumerate(CLOCK_ORDER)}
      for dev, color, label in [("pc1", PC1, "pc-1 (RTX 4060, 9B)"), ("pc2", PC2, "pc-2 (RTX 3060, 4B)")]:
        e = d[d[f"{dev}_mhz"].notna()]
        x = e.clock.map(xpos)
        ax.plot(x, e[f"{dev}_{col}"], color=color, lw=2, marker="o", ms=7,
                markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        lab = e[e.clock == "1200"]
        if len(lab):
          v = lab.iloc[0][f"{dev}_{col}"]
          ax.annotate(f"{v:+.0f}%", (xpos["1200"], v), textcoords="offset points",
                      xytext=(10, 4), ha="left", fontsize=8, color=INK)
      full = d[d.clock == "full"].iloc[0]
      ax.set_xticks(range(len(CLOCK_ORDER)))
      ax.set_xticklabels(CLOCK_ORDER[:-1] + [
          f"full\n(pc-1 {full.pc1_mhz:.0f},\npc-2 {full.pc2_mhz:.0f})"])
      ax.axhline(0, color=MUTED, lw=0.8)
      ax.set_title(f"{names.get(task, task)}: {title} vs. full speed", fontsize=10, color=INK, loc="left")
      ax.set_ylabel("% change", fontsize=8, color=MUTED)
      ax.set_xlabel("GPU clock setting (MHz); pc-2 has no 1800/2100 (its full speed is lower)",
                    fontsize=8, color=MUTED)
      ax.grid(axis="y", color=GRID, lw=0.8)
      ax.set_axisbelow(True)
      for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
      for side in ["left", "bottom"]:
        ax.spines[side].set_color(GRID)
      ax.tick_params(colors=MUTED, labelsize=8)
      ax.legend(fontsize=7, frameon=False)
  fig.text(0.01, 0.005, "Means of 3 runs per clock, same task files and run_tasks.py settings on both "
           "computers. Numbers: 1200 MHz.", fontsize=7, color=MUTED)
  fig.tight_layout(rect=(0, 0.02, 1, 1))
  fig.savefig(path)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--tasks", nargs="+", default=["classify", "synth", "summarize"])
  p.add_argument("--raw", default="data/raw")
  p.add_argument("--outputs", default="outputs", help="run_tasks.py answers (not in git)")
  p.add_argument("--res", default="results/task_sweeps")
  p.add_argument("--idle-skip-s", type=int, default=20)
  a = p.parse_args()

  os.makedirs(a.res, exist_ok=True)
  jobs = job_records(os.path.join(a.raw, "job_log.jsonl"))
  with open(os.path.join(a.raw, "notes.json"), encoding="utf-8") as f:
    notes = json.load(f)
  pd.set_option("display.width", 200)
  summaries = {}
  for task in a.tasks:
    plan = export_runs(task, a.raw, jobs, os.path.join(a.res, task))
    # separate NVML-off idle runs of the same day as the sweep, valid in notes.json
    day = plan[0]["run_id"][:8]
    idle_runs = [os.path.basename(d) for d in sorted(glob.glob(os.path.join(a.raw, f"{day}T*_idle_nogpu")))
                 if notes.get(os.path.basename(d), {}).get("valid", True)]
    idle_off = nvml_off_idle_w(a.raw, idle_runs, a.idle_skip_s)
    print(f"Idle, NVML off ({', '.join(idle_runs)}): {idle_off:.1f} W")
    summaries[task] = analyze(task, os.path.join(a.res, task), idle_off, a.res)
    print(f"== {task} ==  idle (Efe's definition): {summaries[task].idle_w.iloc[0]:.1f} W")
    print(summaries[task][["n", "mhz", "duration_s", "duration_ratio", "wall_energy_wh",
                           "wall_energy_wh_diff_pct", "above_idle_wh_diff_pct",
                           "above_idle_nvml_off_wh_diff_pct", "gpu_energy_wh_diff_pct",
                           "max_temp_c"]].round(2).to_string())
    tk = tokens(task, plan, jobs, a.res)
    print(tk[["clock", "tokens_in", "tokens_out", "prefill_tps", "decode_tps", "other_s",
              "prefill_slowdown_pct", "decode_slowdown_pct", "a_s_per_1k_in", "b_s_per_1k_out", "c_s_per_request"]].round(3).to_string(index=False))
    if os.path.isdir(os.path.join(a.outputs, task)):
      chk = output_check(task, plan, a.outputs, a.res)
      print("answers identical to reference:",
            ", ".join(f"{r['label']} {r['identical']}/{r['n']}" for r in chk))
    print()
  print("Scheduler profile:", job_profile(a.tasks, a.res))
  df = compare(a.tasks, summaries, a.res)
  plot(df, a.tasks, os.path.join(a.res, "compare_pc1_pc2.png"))
  print(df.round(1).to_string(index=False))


if __name__ == "__main__":
  main()
