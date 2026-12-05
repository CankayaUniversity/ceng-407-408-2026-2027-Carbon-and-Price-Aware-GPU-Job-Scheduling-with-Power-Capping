"""Per-clock prefill/decode profile from the LLM rows of measurement_summary.csv.

For every GPU setting (full, 1500, 1200, 900) and job type (llm_prefill,
llm_decode) it averages the repeated jobs and reports:
  - tokens/s (llama-bench) and seconds per token (input for the token model
    t = a*N_in + b*N_out + c*N_req: a = s/token of prefill, b = of decode)
  - wall power, GPU power, gross/net/GPU energy per 1000 tokens
  - change against full speed (slowdown and energy change, in %)

Energy per token uses the whole job window, which also holds model loading
(a few seconds); the window is the same at every clock, so the comparison
between clocks stays fair.

Example:
  python scripts/llm_token_profile.py   -> results/llm_token_profile.csv
"""

import argparse
import csv
import statistics as st

ORDER = ["0", "1500", "1200", "900"]          # mhz; 0 = full speed
METRICS = ["duration_s", "tps", "wall_w_mean", "gpu_w_mean", "gpu_clk_mean",
           "gross_wh", "net_wh", "gpu_wh"]


def mean_sd(values):
  return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--summary", default="results/measurement_summary.csv")
  p.add_argument("--out", default="results/llm_token_profile.csv")
  a = p.parse_args()

  with open(a.summary, encoding="utf-8") as f:
    rows = [r for r in csv.DictReader(f)
            if r["job_type"].startswith("llm_") and r["valid"] == "True"]

  out = []
  for kind in ["llm_prefill", "llm_decode"]:
    full = None
    for mhz in ORDER:
      jobs = [r for r in rows if r["job_type"] == kind and r["mhz"] == mhz]
      if not jobs:
        continue
      tokens = float(jobs[0]["tokens_total"])
      m = {k: mean_sd([float(r[k]) for r in jobs]) for k in METRICS}
      row = {
          "job_type": kind, "clock": "full" if mhz == "0" else mhz,
          "n_jobs": len(jobs), "tokens_per_job": int(tokens),
          "tps": round(m["tps"][0], 1), "tps_sd": round(m["tps"][1], 1),
          "s_per_1k_tokens": round(1000 / m["tps"][0], 3),
          "duration_s": round(m["duration_s"][0], 2),
          "gpu_clk_mean": round(m["gpu_clk_mean"][0]),
          "wall_w": round(m["wall_w_mean"][0], 1),
          "gpu_w": round(m["gpu_w_mean"][0], 1),
          "gross_wh_per_1k_tokens": round(m["gross_wh"][0] / tokens * 1000, 4),
          "net_wh_per_1k_tokens": round(m["net_wh"][0] / tokens * 1000, 4),
          "gpu_wh_per_1k_tokens": round(m["gpu_wh"][0] / tokens * 1000, 4),
          "gross_wh_sd_pct": round(100 * m["gross_wh"][1] / m["gross_wh"][0], 1),
      }
      if full is None:
        full = row
      for k, name in [("s_per_1k_tokens", "slowdown_pct"),
                      ("gross_wh_per_1k_tokens", "gross_change_pct"),
                      ("net_wh_per_1k_tokens", "net_change_pct"),
                      ("gpu_wh_per_1k_tokens", "gpu_change_pct")]:
        row[name] = round(100 * (row[k] / full[k] - 1), 1)
      out.append(row)

  with open(a.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
  for r in out:
    print(f"{r['job_type']:12} {r['clock']:>5}  {r['tps']:>7} t/s  "
          f"slow {r['slowdown_pct']:>+5}%  gross {r['gross_change_pct']:>+5}%  "
          f"net {r['net_change_pct']:>+5}%  gpu {r['gpu_change_pct']:>+5}%")
  print(f"{len(out)} rows -> {a.out}")


if __name__ == "__main__":
  main()
