# Per-request LLM logs (numbers only)

Built from the detail logs of the three LLM task sweeps (`outputs/sweep_classify`, `outputs/sweep_summarize_v2`, `outputs/sweep_synth`), which are not in git. Model answers and prompts are left out; only token counts and timings are kept.

| File | Rows | Content |
|---|---|---|
| `llm_requests.csv` | 12,008 | one row per request (11,376 measured + 632 warm-up) |
| `llm_request_runs.csv` | 57 | one row per run (54 measured + 3 warm-up) |

- `role = warmup`: first run of each task (loads the model); do not use in analysis.
- `run_id` joins to `../sweeps/run_<run_id>.csv` (wall power) and to the sweep plan files.
- The first summarize sweep (28 Nov) is excluded (screen dimmed mid-sweep); only v2 is included.
- `prompt_ms` = prefill time, `predicted_ms` = decode time (llama-server timings). `wall_clock_seconds` (runs file) is the task runner's total time; the difference to the sum of request times is per-request overhead.
- Outputs are identical across clocks and repeats (`outputs_sha256` is the same for all runs of a task).
