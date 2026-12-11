# CO₂RE job profiler

Run from the repository root in PowerShell with Python 3.10 or newer. Training
and prediction use the standard library.

```powershell
python src/job_profiler/job_profiler.py train --model src/job_profiler/co2re_job_model.json --report src/job_profiler/co2re_job_validation.json
python src/job_profiler/job_profiler.py predict --model src/job_profiler/co2re_job_model.json --task summarize --prompt-tokens 600 --csv src/job_profiler/co2re_job_example.csv
```

`--prompt-tokens` includes the rendered instruction and chat template. Use
`--output-tokens` to override the estimated output length for a single
request. The estimate and the server's configured output cap are separate.
For sequential requests, `--requests-json` takes a list of
`[prompt_tokens, estimated_output_tokens, configured_max_tokens]` triplets.
Use JSON null to infer the output length or use the measured task's cap.

The experiment documentation specifies Qwen3.5-9B Q4_K_M GGUF under llama.cpp
with one slot and 4096 context tokens. The measured summarization requests used a 160-token output limit. For a
job with multiple requests, supply the already planned token counts via
`--requests-json`. Validation covers individual documents and repeated batches
of independent requests. Long-document split-and-merge workflows need their
own measurements.

Training reads the numeric request and run CSVs under
`test/shelly-plug-test/data/raw/requests/` by default. Use `--request-dir`
for another CSV directory or `--archive` for the original detail-log ZIP.

## Validation

The training data joins requests and runs by task and source file and records the
clock, repeat and run ID. Measured counts are 8,640 classify, 2,160 summarize
and 576 synth. There are 632 warm-up rows and zero missing or failed measured
requests. The 54 capped summarization responses are valid observations of the
160-token limit. Raw inputs and responses are excluded from the model and report.

The profiler shares nonnegative prefill and decode slopes across tasks within
each GPU setting and fits a separate intercept per task. Expected output tokens
can be fractional and stay unrounded in the duration estimate. It adds mean run residual per request at inference. Five document
folds hold out all settings and repeats of any document together. Per-document
MAE compares measured prefill plus decode because the request logs contain
no per-request wall time. The run test holds out one repeat at a time and
compares predicted and measured wall time using the selected output method
and overhead learned from the other repeats. Its documents recur in the other
repeats. The report records fold-level batch bias and held-out wall-energy
bias. The energy check uses the other repeats to estimate load power.

For summarize, the mean output is 120.98 tokens. Six-setting mean duration MAE
is about 0.35 s using the learned linear output budget, 0.37 s using the mean
output budget, 0.41 s with a constant duration and 0.02 s with observed output
tokens. The linear budget was selected for summarize because it improved duration MAE across all six
settings. Classify and synth use the mean budget.
`duration_at_output_cap_s` estimates runtime if every request reaches its
configured output limit.
The JSON report contains per-task, per-setting duration, output and run MAEs.

## Estimated energy

All 54 measured runs match raw Shelly traces by manifest run ID. For each
task and setting, the model averages the three time-weighted load powers.
Energy estimates use watts times predicted seconds divided by 3600 for Wh
and 3,600,000 for kWh. Both energy definitions are always exported. The
`energy_wh` and `energy_kwh` columns report gross wall energy.
`above_idle_wh` reports marginal energy using the matching idle baseline
from the repository job profile. The default `marginal` basis and
`--energy-basis wall` determine which value is echoed in
`selected_energy_wh`. The simulator reads the corresponding fixed column
for its selected basis.
The model assumes comparable average power at other batch sizes. Independent
validation at different batch sizes remains necessary.

The saved JSON model supports prediction without the private training archive.
The validation report covers held-out documents and repeated runs separately.
