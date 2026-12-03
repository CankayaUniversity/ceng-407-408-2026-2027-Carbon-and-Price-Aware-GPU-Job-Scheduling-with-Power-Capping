"""Build results/job_profile.csv, the scheduler input, from the sweep summaries.

One row per job and GPU setting. Run from the folder that contains scripts/ and results/
after analyze_sweep.py has written results/<prefix>_summary.csv for every sweep.
"""
import argparse
import csv

import pandas as pd

JOBS = [
    ("llm_qwen35_9b_27req", "llm",
     "Qwen3.5-9B Q4_K_M, 27 requests x (1024 prompt + 256 generated tokens), llama-bench -pg"),
    ("matmul_1990", "matmul",
     "1990 x 6144x6144 fp32 matrix multiplications (synthetic, compute-bound)"),
    ("llm_classify_480", "classify",
     "Qwen3.5-9B Q4_K_M, classification of 480 CFPB complaints (classify_test.jsonl), llama-server, run_tasks.py"),
    ("llm_summarize_120", "summarize",
     "Qwen3.5-9B Q4_K_M, three-sentence summaries of 120 CFPB complaints (summarize_test.jsonl), llama-server, run_tasks.py"),
    ("llm_synth_32", "synth",
     "Qwen3.5-9B Q4_K_M, 32 synthetic CFPB-style complaints (synth_spec.jsonl), llama-server, run_tasks.py"),
]

COLUMNS = ["job", "setting", "clock_mhz", "n_runs", "duration_s", "duration_sd_s", "duration_h",
           "energy_wh", "energy_sd_wh", "energy_kwh", "idle_w", "above_idle_wh", "avg_wall_w",
           "max_gpu_temp_c", "job_description"]


def profile_rows(job, prefix, description, results_dir):
    summary = pd.read_csv(f"{results_dir}/{prefix}_summary.csv", dtype={"clock": str})
    for _, s in summary.iterrows():
        yield [
            job,
            "full" if s.clock == "full" else f"lgc_{s.clock}",
            f"{round(s.mhz):d}",
            f"{int(s.n):d}",
            f"{s.duration_s:.1f}",
            f"{s.duration_sd_s:.1f}",
            f"{s.duration_s / 3600:.5f}",
            f"{s.wall_energy_wh:.3f}",
            f"{s.wall_energy_sd_wh:.3f}",
            f"{s.wall_energy_wh / 1000:.6f}",
            f"{s.idle_w:.1f}",
            f"{s.above_idle_wh:.3f}",
            f"{s.mean_wall_w:.1f}",
            f"{int(s.max_temp_c):d}",
            description,
        ]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--out", default="results/job_profile.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\r\n")
        writer.writerow(COLUMNS)
        for job, prefix, description in JOBS:
            writer.writerows(profile_rows(job, prefix, description, args.results_dir))
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
