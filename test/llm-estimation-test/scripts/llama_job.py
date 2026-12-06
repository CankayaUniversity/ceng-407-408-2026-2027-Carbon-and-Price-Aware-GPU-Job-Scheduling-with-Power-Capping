"""Runs one llama-bench job (prefill only or decode only) and logs its window.

prefill: the model reads --tokens input tokens (llama-bench -p N -n 0)
decode : the model writes --tokens output tokens (llama-bench -p 0 -n N)
Each job repeats the test --reps times. The job's start and end time (UTC)
go to data/raw/job_log.jsonl, so the recorder's samples can be cut to the
job window, exactly like matmul_job.py. The raw llama-bench JSON is kept in
data/raw/llama_raw/<tag>.json.

The window includes model loading (a few seconds); llama-bench's own
tokens/s excludes it.

Example:
  python scripts/llama_job.py --kind prefill --tokens 1024 --reps 60 --clock full --tag llm_full_pp_r1
"""

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
import time

BENCH = r"C:\llama\bin\llama-bench.exe"
MODEL = r"C:\llama\models\Qwen3.5-4B-Q4_K_M.gguf"


def utc_now():
  return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def parse_bench(stdout):
  """llama-bench -o json prints a list with one entry per test."""
  start = stdout.find("[")
  data = json.loads(stdout[start:])
  return data[0]


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--kind", choices=["prefill", "decode"], required=True)
  p.add_argument("--tokens", type=int, required=True,
                 help="Tokens read (prefill) or written (decode) per repetition")
  p.add_argument("--reps", type=int, required=True)
  p.add_argument("--clock", required=True,
                 help="GPU setting label: full, or the locked MHz, e.g. 1200")
  p.add_argument("--tag", required=True)
  p.add_argument("--bench", default=BENCH)
  p.add_argument("--model", default=MODEL)
  p.add_argument("--log", default="data/raw/job_log.jsonl")
  p.add_argument("--raw-dir", default="data/raw/llama_raw")
  a = p.parse_args()

  pp, tg = (a.tokens, 0) if a.kind == "prefill" else (0, a.tokens)
  cmd = [a.bench, "-m", a.model, "-ngl", "99", "-p", str(pp), "-n", str(tg),
         "-r", str(a.reps), "-o", "json"]

  start_utc = utc_now()
  t0 = time.perf_counter()
  r = subprocess.run(cmd, capture_output=True, text=True)
  dur = time.perf_counter() - t0
  end_utc = utc_now()

  os.makedirs(a.raw_dir, exist_ok=True)
  with open(os.path.join(a.raw_dir, f"{a.tag}.json"), "w",
            encoding="utf-8") as f:
    f.write(r.stdout)

  rec = {"tag": a.tag, "job_type": f"llm_{a.kind}",
         "clock": a.clock, "mhz": 0 if a.clock == "full" else int(a.clock),
         "tokens_per_rep": a.tokens, "reps": a.reps,
         "tokens_total": a.tokens * a.reps,
         "model": os.path.basename(a.model),
         "start_utc": start_utc, "end_utc": end_utc,
         "duration_s": round(dur, 3), "returncode": r.returncode}
  try:
    b = parse_bench(r.stdout)
    rec["tps"] = round(b["avg_ts"], 2)
    rec["tps_sd"] = round(b["stddev_ts"], 2)
    rec["build"] = b.get("build_number")
  except (ValueError, KeyError, IndexError) as e:
    rec["parse_error"] = repr(e)

  print(json.dumps(rec, ensure_ascii=False))
  with open(a.log, "a", encoding="utf-8") as f:
    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
  if r.returncode != 0:
    print(r.stderr[-2000:])
    raise SystemExit(r.returncode)


if __name__ == "__main__":
  main()
