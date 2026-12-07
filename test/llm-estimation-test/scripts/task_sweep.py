"""Clock sweep of one LLM job, following the team's measurement protocol.

Same design as test/shelly-plug-test/scripts/sweep.py (MEASUREMENT_PROTOCOL.md),
built from the tools of this folder so it runs on pc-2:

  1. control run: a fixed matmul job at full speed (matmul_job.py), compared
     with this computer's own reference energy (limit +-5 %)
  2. warm-up run of the job at full speed (not used)
  3. every setting x repeats in a shuffled order (seed 42); each run:
     cool down below 50 C -> 30 s idle -> job -> 30 s idle, with its own
     recorder run (NVML on, like sweep.py)
  4. a plan file with the same columns as sweep.py, so an interrupted sweep
     continues where it stopped

The job is any command, e.g. Efe's run_tasks.py against a running
llama-server. Its start/end time goes to data/raw/job_log.jsonl. When the
command is run_tasks.py, its token counts and per-request prefill/decode times
are read from the output folder (--out-dir in the command).

The GPU clock needs an administrator PowerShell. Run from test/llm-estimation-test.

Example:
  python scripts/task_sweep.py --ip <PLUG_IP> --name classify --out-dir outputs/classify \
    --command "python ../shelly-plug-test/scripts/run_tasks.py --task classify --input ../shelly-plug-test/data/tasks/classify_test.jsonl --server-url http://127.0.0.1:8080 --out-dir {out}" \
    --reference 2.05
"""

import argparse
import csv
import glob
import json
import os
import random
import statistics as st
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

from analyze_job import load_samples, window_analysis

HERE = os.path.dirname(os.path.abspath(__file__))
PLAN_FIELDS = ["order", "label", "clock", "repeat", "status", "run_id"]


def utc_now():
  return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def smi(*args):
  r = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True)
  return r.returncode, (r.stdout + r.stderr).strip()


def set_clock(clock):
  code, out = smi("-rgc") if clock == "full" else smi("-lgc", f"{clock},{clock}")
  if code != 0 or "not supported" in out.lower():
    raise SystemExit(f"Could not set clock {clock}. Administrator PowerShell?\n{out}")


def gpu_temp():
  code, out = smi("--query-gpu=temperature.gpu", "--format=csv,noheader,nounits")
  return int(out.splitlines()[0]) if code == 0 else 0


def append_jsonl(path, rec):
  with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def task_tokens(out_dir):
  """Token counts and prefill/decode times from run_tasks.py output, if any."""
  files = sorted(glob.glob(os.path.join(out_dir, "*.jsonl")), key=os.path.getmtime)
  if not files:
    return {}
  rows = [json.loads(l) for l in open(files[-1], encoding="utf-8") if l.strip()]
  num = lambda v: float(v) if v not in ("", None) else 0.0  # noqa: E731
  return {"n_requests": len(rows),
          "tokens_in": sum(int(r.get("prompt_tokens") or 0) for r in rows),
          "tokens_out": sum(int(r.get("completion_tokens") or 0) for r in rows),
          "prefill_s": round(sum(num(r.get("prompt_ms")) for r in rows) / 1000, 3),
          "decode_s": round(sum(num(r.get("predicted_ms")) for r in rows) / 1000, 3),
          "n_failed": sum(1 for r in rows if r.get("error"))}


def measured_run(a, label, clock, job_type, command, out_dir=None):
  """One protocol run with its own recorder run. Returns (run_id, job record)."""
  set_clock(clock)
  try:
    while gpu_temp() >= a.cool_below:
      print(f"   GPU {gpu_temp()} C, cooling below {a.cool_below} C ...", flush=True)
      time.sleep(5)
    stop = os.path.join(tempfile.gettempdir(), f"task_sweep_stop_{os.getpid()}")
    started = time.time()
    rec = subprocess.Popen([sys.executable, os.path.join(HERE, "recorder.py"),
                            "--ip", a.ip, "--label", label, "--stop-file", stop,
                            "--note", f"{a.name} sweep ({a.device}), clock {clock}"],
                           stdout=subprocess.DEVNULL)
    try:
      time.sleep(a.idle_s)                                   # idle1
      if out_dir:
        os.makedirs(out_dir, exist_ok=True)
      job = {"tag": label, "job_type": job_type, "clock": clock,
             "mhz": 0 if clock == "full" else int(clock), "device": a.device,
             "start_utc": utc_now()}
      t0 = time.perf_counter()
      r = subprocess.run(command, shell=True)
      job["duration_s"] = round(time.perf_counter() - t0, 3)
      job["end_utc"] = utc_now()
      job["returncode"] = r.returncode
      if out_dir:
        job.update(task_tokens(out_dir))
      time.sleep(a.idle_s)                                   # idle2
    finally:
      open(stop, "w").close()
      rec.wait(timeout=60)
      os.remove(stop)
  finally:
    smi("-rgc")
  runs = sorted(d for d in glob.glob(os.path.join(a.raw, f"*_{label}"))
                if os.path.getmtime(d) >= started - 5)
  return os.path.basename(runs[-1]), job


def control(a):
  """Fixed matmul job at full speed; gross wall energy vs. the reference."""
  label = f"control_{datetime.now():%m%d_%H%M%S}"
  cmd = (f'"{sys.executable}" "{os.path.join(HERE, "matmul_job.py")}" '
         f"--iters {a.control_iters} --tag {label} --log {a.log}")
  run_id, _ = measured_run(a, label, "full", "control_matmul", cmd)
  with open(a.log, encoding="utf-8") as f:
    job = [json.loads(l) for l in f if l.strip() and json.loads(l).get("tag") == label][-1]
  wh = window_analysis(load_samples(os.path.join(a.raw, run_id)), job, 0.0)["wall_wh_gross"]
  dev = 100 * (wh / a.reference - 1) if a.reference else None
  passed = dev is not None and abs(dev) <= a.tolerance
  path = os.path.join(a.raw, "control_history.csv")
  new = not os.path.exists(path)
  with open(path, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if new:
      w.writerow(["run_id", "device", "iters", "wall_energy_wh", "reference_wh",
                  "deviation_pct", "passed"])
    w.writerow([run_id, a.device, a.control_iters, round(wh, 4), a.reference,
                None if dev is None else round(dev, 2), passed])
  print(f"\n*** CONTROL {wh:.3f} Wh, reference {a.reference}, "
        f"deviation {dev if dev is None else round(dev, 1)} % -> "
        f"{'PASSED' if passed else 'NOT PASSED'} ***\n")
  return wh, passed


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--ip", required=True, help="Plug IP or hostname")
  p.add_argument("--name", help="Job name, e.g. classify (plan: data/raw/<name>_<device>_plan.csv)")
  p.add_argument("--command", help="Job command; {out} is replaced by --out-dir")
  p.add_argument("--out-dir", default=None, help="Output folder of run_tasks.py (one subfolder per run)")
  p.add_argument("--clocks", nargs="+", default=["900", "1200", "1500", "full"])
  p.add_argument("--repeats", type=int, default=3)
  p.add_argument("--seed", type=int, default=42)
  p.add_argument("--device", default="pc-2")
  p.add_argument("--idle-s", type=int, default=30)
  p.add_argument("--cool-below", type=int, default=50)
  p.add_argument("--control-iters", type=int, default=10000)
  p.add_argument("--reference", type=float, default=None,
                 help="Control energy of this computer (Wh); median of 3 --control-only runs")
  p.add_argument("--tolerance", type=float, default=5.0)
  p.add_argument("--control-only", action="store_true")
  p.add_argument("--raw", default="data/raw")
  a = p.parse_args()
  a.log = os.path.join(a.raw, "job_log.jsonl")
  set_clock("full")

  if a.control_only:
    control(a)
    return
  if not (a.name and a.command and a.reference):
    raise SystemExit("--name, --command and --reference are needed for a sweep")

  plan_path = os.path.join(a.raw, f"{a.name}_{a.device}_plan.csv")
  if os.path.exists(plan_path):
    plan = list(csv.DictReader(open(plan_path, encoding="utf-8")))
    print(f"Plan found: {sum(r['status'] == 'done' for r in plan)}/{len(plan)} done, continuing.")
  else:
    runs = [(c, r) for c in a.clocks for r in range(1, a.repeats + 1)]
    random.Random(a.seed).shuffle(runs)
    plan = [{"order": i + 1, "label": f"{a.name}_{c}_r{r}", "clock": c, "repeat": r,
             "status": "pending", "run_id": ""} for i, (c, r) in enumerate(runs)]

  def write_plan():
    with open(plan_path, "w", newline="", encoding="utf-8") as f:
      w = csv.DictWriter(f, fieldnames=PLAN_FIELDS)
      w.writeheader()
      w.writerows(plan)
  write_plan()
  if all(r["status"] == "done" for r in plan):
    print(f"Sweep {a.name} is already complete.")
    return

  _, passed = control(a)
  if not passed:
    raise SystemExit("Control run did not pass; sweep not started. Find the cause and run again.")

  def cmd_for(label):
    out = os.path.join(a.out_dir, label) if a.out_dir else None
    return (a.command.replace("{out}", out) if out else a.command), out

  cmd, out = cmd_for(f"{a.name}_warmup_{datetime.now():%m%d_%H%M}")
  print("### warm-up run (not used) ###")
  run_id, job = measured_run(a, f"{a.name}_warmup", "full", f"warmup_{a.name}", cmd, out)
  append_jsonl(a.log, job | {"tag": f"{a.name}_warmup"})

  todo = [r for r in plan if r["status"] != "done"]
  for i, row in enumerate(todo, 1):
    print(f"\n### {i}/{len(todo)}  {row['label']}  (clock {row['clock']}) ###", flush=True)
    cmd, out = cmd_for(row["label"])
    run_id, job = measured_run(a, row["label"], row["clock"], f"task_{a.name}", cmd, out)
    append_jsonl(a.log, job)
    if job["returncode"] != 0:
      raise SystemExit(f"{row['label']}: command failed (code {job['returncode']})")
    row["status"], row["run_id"] = "done", run_id
    write_plan()
    print(f"   -> {job['duration_s']:.0f} s, tokens in/out "
          f"{job.get('tokens_in')}/{job.get('tokens_out')}")
  print(f"\nSweep {a.name} done. Plan: {plan_path}")


if __name__ == "__main__":
  main()
