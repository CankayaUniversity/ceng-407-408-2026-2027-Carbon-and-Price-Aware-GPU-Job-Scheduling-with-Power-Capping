# CO₂RE job profiler

Run from the repository root in PowerShell with Python 3.10 or newer. Training
and prediction use the standard library.

```powershell
$archive = "$env:USERPROFILE\Downloads\co2re_detail_logs_20261207.zip"
python src/job_profiler/job_profiler.py train --archive $archive --model data/processed/co2re_job_model.json --report data/processed/co2re_job_validation.json
python src/job_profiler/job_profiler.py predict --model data/processed/co2re_job_model.json --task summarize --prompt-tokens 600 --csv data/processed/co2re_job_example.csv
```

`--prompt-tokens` includes the rendered instruction and chat template. Use
`--output-tokens` to override the estimated output length for a single
request. The estimate and the server's configured output cap are separate.
For sequential requests, `--requests-json` takes a list of
`[prompt_tokens, estimated_output_tokens, configured_max_tokens]` triplets.
Use JSON null to infer the output length or use the measured task's cap.

The experiment documentation specifies Qwen3.5-9B Q4_K_M GGUF under llama.cpp
with one slot and 4096 context tokens. The measured summaries record
`max_tokens=160` for summarization. With that server running locally,
`--summary-text document.txt` uses the model's tokenizer and chat template
and checks the server's effective context. Server APIs are described in the
[llama.cpp server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

Offline paragraph planning takes same-tokenizer paragraph counts with
separator overhead and separate frame counts for the summary and merge.
Split any overlong paragraph into tokenizer-counted spans. For example,
`--paragraph-tokens 2600 2600 2600 --frame-tokens 60 --merge-frame-tokens 70
--merge-cap 300` plans four requests and estimates 600 output tokens. Set
`--merge-cap` to the actual limit used for merge requests. The default 160
rejects that example because its final request estimates 300 tokens. Hierarchical
merges shorten groups of intermediate estimates when the final input is too large.
These are planning budgets. Recheck the rendered merge prompt with the summaries
that actually arrive. The training archive covers single requests only.

## Validation

The manifest joins request logs and summaries by task and file and records the
clock, repeat and run ID. Measured counts are 8,640 classify, 2,160 summarize
and 576 synth. There are 632 warm-up rows and zero missing or failed measured
requests. The 54 capped summarization responses are valid observations of the
160-token limit. Raw inputs and responses are excluded from the model and report.

The profiler learns separate affine prefill and decode functions for each task
and setting. It adds mean run residual per request at inference. Five document
folds hold out all settings and repeats of any document together. Per-document
MAE compares measured prefill plus decode because the request logs contain
no per-request wall time. The run test holds out one repeat at a time and
compares predicted and measured wall time, using a train-repeat mean output
estimate and overhead. Its documents recur in the other repeats.

For summarize, the mean output is 120.98 tokens. Six-setting mean duration MAE
is about 0.35 s using the learned linear output budget, 0.37 s using the mean
output budget, 0.40 s with a constant duration and 0.02 s with observed output
tokens. The linear budget was selected for classify and summarize because it
improved duration MAE across all six settings. Synth uses the mean budget.
The JSON report contains per-task, per-setting duration, output and run MAEs.

## Estimated wall energy

All 54 measured runs match raw Shelly traces by manifest run ID. For each
task and setting, the model averages the three time-weighted load powers.
Energy estimates use watts times predicted seconds divided by 3600 for Wh
and 3,600,000 for kWh. The default is whole-system wall energy.
For above-idle estimates use --energy-basis above_idle. The repository
job profile supplies the idle baseline for matching job and setting rows.
The model assumes comparable average power at other batch sizes. Independent
validation at different batch sizes remains necessary.

The saved JSON model supports prediction without the private training archive.
The validation report covers held-out documents and repeated runs separately.
