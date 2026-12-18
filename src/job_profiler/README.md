# CO₂RE job profiler

## What it does

Estimates how long an LLM job takes and how much energy it uses, from its token
counts. It gives one estimate per GPU setting (clock).

## Quick start

Run from the repository root in PowerShell with Python 3.10+ (standard library
only).

```powershell
python src/job_profiler/job_profiler.py train --model src/job_profiler/co2re_job_model.json --report src/job_profiler/co2re_job_validation.json
python src/job_profiler/job_profiler.py predict --model src/job_profiler/co2re_job_model.json --task summarize --prompt-tokens 600 --csv src/job_profiler/co2re_job_example.csv
```

- `--prompt-tokens`: input length, including instruction and chat template.
- `--output-tokens`: fixed output length for a single request (else estimated).
- `--requests-json`: several sequential requests, as
  `[prompt_tokens, estimated_output_tokens, configured_max_tokens]` triplets;
  `null` means estimate or use the task's cap.
- `--energy-basis`: `marginal` (default) or `wall`.
- `--request-dir` / `--archive`: train from another CSV directory or the
  original detail-log ZIP.

## Data

- Setup: Qwen3.5-9B Q4_K_M GGUF, llama.cpp, one slot, 4096 context tokens;
  summarize output limit: 160 tokens.
- Source: request and run CSVs under `test/shelly-plug-test/data/raw/requests/`.
- Measured requests: 8,640 classify, 2,160 summarize, 576 synth.

See [`test/shelly-plug-test/README.md`](../../test/shelly-plug-test/README.md)
for how the data was measured.

## How the model works

Per GPU setting, duration = prefill time + decode time, both linear in tokens,
plus a per-task intercept and the mean run overhead. If no output length is
given, summarize estimates it linearly from the input; classify and synth use
the task mean. Energy = average measured watts × predicted time.

Output columns: `energy_wh` / `energy_kwh` (wall energy), `above_idle_wh`
(above idle), `selected_energy_wh` (picked by `--energy-basis`) and
`duration_at_output_cap_s` (every request hits its output cap).

## Validation

The report has three checks per task and setting:

- **Document validation** (`documents`): five folds hold out all settings and
  repeats of a document together. It compares measured prefill plus decode,
  because the request logs have no per-request wall time. Each MAE
  (`*_mae_s`) has a matching MAPE (`*_mape_pct`).
- **Run repeatability** (`runs.mae_s`): holds out one repeat at a time and
  compares predicted and measured wall time. The held-out documents also
  appear in training, so this measures run-to-run repeatability only.
- **Document-grouped run validation** (`runs.run_doc_grouped_*`): no document
  is in both train and test. This is the generalization metric.

Across tasks and clocks, grouped run MAPE is 0.06–2.51 % for duration and
0.13–3.42 % for energy. For summarize, the linear output estimate (duration
MAE 0.35 s) beat the mean (0.37 s) and a constant duration (0.41 s) in all six
settings.

See [`co2re_job_validation.json`](co2re_job_validation.json) for per-task,
per-setting values.

## Limitations

- **Batch sizes:** assumes similar average power at other batch sizes; not yet
  validated.
- **Long documents:** split-and-merge workflows need their own measurements.
- **Synth:** measured inputs were only 74–87 tokens, so synth is no better than
  a constant-duration baseline and estimates outside that range are not
  validated.

See the [project wiki](https://github.com/CankayaUniversity/ceng-407-408-2026-2027-Carbon-and-Price-Aware-GPU-Job-Scheduling-with-Power-Capping/wiki)
for project background.
