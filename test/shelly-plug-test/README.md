# CO₂RE – Carbon- and Price-Aware GPU Job Scheduling with Power Capping

Çankaya University · Computer Engineering · CENG 407–408 · 2026–2027

This repository contains the measurement scripts, raw measurements and first results of the CO₂RE capstone project. The project studies how deferrable GPU jobs can be scheduled using hourly electricity price and carbon-intensity data from Türkiye's grid, choosing a start time and a GPU power setting for each job while meeting its deadline.

> **Status:** Term 1 (CENG 407). The repository currently covers wall-power measurement, GPU clock sweeps and data preparation. Forecasting and scheduling code will be added later.

## Hardware and setup

All measurements so far were made on **one laptop**, not on a desktop PC as written in the project proposal.

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB |
| Operating system | Windows; NVIDIA driver 610.91 |
| Wall meter | Shelly Plug M Gen3 smart plug, read once per second over its local HTTP API |
| GPU telemetry | NVML (`nvidia-ml-py`), once per second |
| GPU setting | Clock lock with `nvidia-smi -lgc` (the power-limit option `-pl` is not available on this GPU) |
| Language model | Qwen3.5-9B, Q4_K_M GGUF, served with llama.cpp b11960 |

**Battery.** Because a laptop battery can store or release energy, the plug could miss or add energy. In all plug validation tests (`data/raw/plug_validation/`), the battery state was logged every second and stayed `Idle` for the whole test. Sweeps before December 2026 did not log the battery state; since then `measure_run.py` logs it every second in the run file (columns `batt_status`, `batt_charge_mw`, `batt_discharge_mw`, Windows only) and warns at the end of a run if the battery was charging or discharging.

**Idle power.** A first idle baseline of the whole computer was about 26.9 W (median of three 10-minute blocks, 29 Oct 2026; `data/raw/idle/`). Idle power changes from day to day, so each sweep now uses its own idle power (see *Data notes*). The browser was closed during measurements, because a browser using the GPU kept idle power near 41 W. Reading the GPU with NVML once per second does not raise idle power on this laptop: three 5-minute blocks without NVML (`plug_check.py`), with NVML (`idle_baseline.py`) and without NVML again gave medians of 24.1, 24.9 and 25.1 W (9 Dec 2026, `data/raw/idle/`); the GPU stayed at about 2.2 W while polled. On the second laptop NVML polling did raise idle power (`test/llm-estimation-test`).

## Repository structure

```
scripts/                 measurement and analysis scripts
data/raw/plug_validation plug readings during the first validation tests
data/raw/sweeps          one CSV per run (1 s samples), runs.csv, sweep plans, llama-bench logs
data/raw/idle            idle baseline log and summary
data/tasks/              task files created by prepare_data.py from the CFPB archive
results/                 summary tables and plots computed from data/raw
```

## Scripts

| Script | Purpose |
|---|---|
| `plug_check.py` | Logs plug power (and battery state on Windows) for 5 minutes to validate the plug |
| `idle_baseline.py` | Measures the idle power of the computer in several blocks |
| `measure_run.py` | Runs one job (a fixed number of matrix multiplications, or an external command) with idle phases before and after, and logs plug, GPU and battery readings every second. Keeps Windows awake with the screen on (no sleep, no dimming) while it runs |
| `sweep.py` | Runs a shuffled, repeated sweep over GPU clock settings, with a control run before the sweep. Keeps Windows awake with the screen on for the whole sweep |
| `analyze_sweep.py` | Recomputes energy and duration for every valid run in a plan and writes summary tables and a plot |
| `plot_comparison.py` | Compares the matrix job and the language-model job in one figure |
| `build_job_profile.py` | Builds `results/job_profile.csv` (scheduler input) from the sweep summaries |
| `prepare_data.py` | Builds the classification, summarization and synthetic-data task files from the CFPB complaint archive |

The plug IP address is required on every script that reads the plug:

```bash
python plug_check.py --plug-ip <PLUG_IP>
python idle_baseline.py --plug-ip <PLUG_IP>
python measure_run.py --plug-ip <PLUG_IP> --label test --work 1990
python sweep.py --plug-ip <PLUG_IP> --plan llm_plan.csv --clocks 900 1200 1500 1800 2100 full --command "<llama-bench command>"
```

`sweep.py` must be run from the folder that contains `measure_run.py` (and `plug_check.py`, which it uses to read the battery), in a PowerShell window opened as administrator (needed for the clock lock). New runs are written to the current folder.

To recompute the results from the raw data:

```bash
python scripts/analyze_sweep.py --folder data/raw/sweeps --plan matmul_plan.csv --prefix matmul --out-dir results
python scripts/analyze_sweep.py --folder data/raw/sweeps --plan llm_plan.csv --prefix llm --out-dir results --job-name "Qwen3.5-9B, 27 requests (1024 tokens read + 256 tokens written)"
python scripts/analyze_sweep.py --folder data/raw/sweeps --plan classify_plan.csv --prefix classify --out-dir results --job-name "Qwen3.5-9B Q4_K_M, classification of 480 CFPB complaints (classify_test.jsonl), llama-server, run_tasks.py"
python scripts/analyze_sweep.py --folder data/raw/sweeps --plan summarize_v2_plan.csv --prefix summarize --out-dir results --job-name "Qwen3.5-9B Q4_K_M, three-sentence summaries of 120 CFPB complaints (summarize_test.jsonl), llama-server, run_tasks.py"
python scripts/analyze_sweep.py --folder data/raw/sweeps --plan synth_plan.csv --prefix synth --out-dir results --job-name "Qwen3.5-9B Q4_K_M, 32 synthetic CFPB-style complaints (synth_spec.jsonl), llama-server, run_tasks.py"
python scripts/build_job_profile.py
cd results && python ../scripts/plot_comparison.py
```

## First results

Two jobs were run at fixed GPU clocks and at unlocked full speed, three times each in shuffled order. The same amount of work was done in every run. Values are means of three runs, relative to full speed.

**Language-model job** (Qwen3.5-9B, 27 requests × (1024 prompt + 256 generated tokens), `llama-bench`):

| GPU clock | Duration | Wall energy | GPU energy (NVML) |
|---|---|---|---|
| 900 MHz | +43% | −12% | −35% |
| 1200 MHz | +14% | −25% | −41% |
| 1500 MHz | +7% | −25% | −37% |
| 1800 MHz | +5% | −19% | −29% |
| 2100 MHz | −1% | −15% | −21% |
| full speed | 0 | 0 | 0 |

**Matrix job** (1990 × 6144×6144 fp32 matrix multiplications, compute-bound):

| GPU clock | Duration | Wall energy | GPU energy (NVML) |
|---|---|---|---|
| 900 MHz | +117% | +17% | −25% |
| 1200 MHz | +62% | −3% | −28% |
| 1500 MHz | +30% | −8% | −22% |
| 1800 MHz | +8% | −4% | −8% |
| full speed | 0 | 0 | 0 |

Two observations so far:
- Savings measured by NVML are always larger than savings measured at the wall, because the rest of the computer keeps drawing power while the job takes longer.
- The language-model job tolerates lower clocks much better than the compute-bound matrix job. For the matrix job, the lowest clock uses more wall energy than full speed.

**Limitations:** one computer, one model, Windows; `llama-bench` uses random tokens, so the job structure is realistic but the content is not; the duration includes model loading (a few seconds).

## LLM task sweeps

Three real tasks on the complaint data (see *Task data*), run with `run_tasks.py` on llama-server (Qwen3.5-9B Q4_K_M, temperature 0, thinking disabled), 6 settings × 3 runs in shuffled order. Values are wall energy / duration relative to full speed, means of three runs:

| GPU clock | Classification (480) | Summarization (120) | Synthetic data (32) |
|---|---|---|---|
| 900 MHz | +5% / +68% | −9% / +44% | −6% / +37% |
| 1200 MHz | −10% / +37% | −23% / +16% | −20% / +11% |
| 1500 MHz | −15% / +20% | −23% / +7% | −19% / +5% |
| 1800 MHz | −13% / +11% | −17% / +3% | −14% / +1% |
| 2100 MHz | −10% / +5% | −11% / +1% | −8% / +1% |
| full speed (duration) | 184 s | 391 s | 203 s |
| tokens per job (input / output) | 129,967 / 2,661 | 67,970 / 14,518 | 2,506 / 8,416 |

- Every task uses the least wall energy at 1200–1500 MHz. 900 MHz uses more energy than 1200 MHz; for classification it uses more than full speed.
- From 900 to 1800 MHz, tasks with a larger share of input tokens slow down more: at 1200 MHz synthetic data (77% of tokens are output) +11%, summarization (18%) +16%, classification (2%) +37%. At 2100 MHz summarization and synthetic data are both within about 1% of full speed, so their order is not resolved.
- At every clock the outputs were identical to the full-speed reference (`results/<task>_output_check.csv`).

## Data notes

- **Run IDs** keep the labels used during the measurements: `tam` = full speed, `isinma` = warm-up, `kontrol` = control run, `deneme` = trial. Raw file names contain these IDs and are not renamed.
- `runs.csv` lists every run, including early tests, warm-ups and control runs. Only runs listed as `done` in a plan file (`matmul_plan.csv`, `llm_plan.csv`, `classify_plan.csv`, `summarize_v2_plan.csv`, `synth_plan.csv`) are used in the results.
- The first `f1800_r3` run of the matrix sweep (`run_pc-1_20261028_160846_f1800_r3.csv`) was disturbed by a paused console window and was repeated. It is kept in the raw data but is not in the plan file, so it is not used.
- The first summarization sweep (`summarize_plan.csv`, 28 Nov 2026) is not used: the screen was dimmed during the sweep, which lowered the rest-of-system power by about 5 W. The whole sweep was repeated in one session on 2 Dec 2026 (`summarize_v2_plan.csv`). The raw files of the first sweep stay in `data/raw/sweeps/`.
- `analyze_sweep.py` also drops any run with a logging gap longer than 5 s. This checks the log rows, not the plug readings: when the plug misses a reading, the last value is held. In 5 of the 54 LLM task runs the plug missed more than 5 s in a row (longest 33 s, summarization `f1500_r1`). These runs are kept: GPU power stayed steady during the gaps and their energy is within the spread of the other repeats at the same clock.
- **Idle power per sweep** (`idle_w` in `results/<task>_summary.csv` and `job_profile.csv`): the idle power of the computer with the GPU clock unlocked, estimated from the `idle1` phase of that sweep's runs. The clock lock raises only the GPU's idle power (by 2–5 W), so the rest of the system is the median of wall minus GPU power over all runs, and the GPU part is the median of the unlocked runs. Values: matrix 25.8 W, llama-bench 24.6 W, classification 26.3 W, summarization 23.0 W, synthetic data 21.2 W. `above_idle_wh` and `equal_window_wh` use this value, so the cost of keeping the clock locked counts as part of the job. The `idle2` phase is not used: right after a job it is about 4.5 W higher (fans, warm GPU).
- **GPU energy** in all results is NVML power readings × time. Since December 2026 the run file also has `gpu_energy_mj`, NVML's cumulative energy counter (blank if the GPU does not report it), and `measure_run.py` prints the load's GPU energy from the counter next to power × time. A first check on pc-1 (matrix job, one run per setting, 9 Dec 2026) shows that power × time understates GPU energy more at low clocks: 4% below the counter at full speed and 16% below at 900 MHz, so the GPU saving at 900 MHz is 29% by power × time but 19% by the counter. On the second laptop power × time was about 10% above the counter (`test/llm-estimation-test`, Test 4), but there too it showed larger GPU savings. **GPU savings in the result tables above are therefore too large;** wall energy, the main result, does not depend on NVML.
- `job_profile.csv` is the per-job summary used as input for the scheduler.

## Task data

The task files in `data/tasks/` come from the **CFPB Consumer Complaint Database** narrative archive (FOIA Electronic Reading Room), file `CCDB_Export_16_March_2026.zip` (22 MB; SHA-256 `0d337dac973d1fdf874c1d9cd5909502bb29a71334543572f0b1aedcd5a58d24`). The ZIP is not stored in this repository; the task files can be recreated from it with:

```bash
python scripts/prepare_data.py --zip CCDB_Export_16_March_2026.zip --out data/tasks
```

Word limits were chosen from the length distribution of all narratives (10th percentile 50 words, median 158, 75th percentile 270, 99th percentile 984): classification uses complaints of 50–269 words, summarization 270–1,000 words. With seed 42 the script produces the same files every time; `manifest.json` records the parameters and the SHA-256 of the source ZIP and of every output file.

| File | Rows | Use |
|---|---|---|
| `classify_test.jsonl` | 480 | routing (8 products × 60) |
| `classify_dev.jsonl` | 80 | prompt development only (8 × 10) |
| `summarize_test.jsonl` | 120 | case summaries |
| `summarize_dev.jsonl` | 10 | prompt development only |
| `synth_spec.jsonl` | 32 | synthetic complaints (4 most frequent issues per product) |
| `tr_subset.jsonl` | 50 | Turkish side measurement (to be translated) |

## Running the tasks

These tools send sequential requests to an already running llama-server. They do not
start the server, change GPU clocks, or read the plug. Use the fixed Qwen3.5-9B
Q4_K_M GGUF and llama.cpp build b11960 for the intended experiment. Start the
server yourself, with all model layers on the GPU (replace the model placeholder):

```powershell
llama-server -m <MODEL_PATH> -ngl 99 -c 4096 --parallel 1 --seed 42 --jinja --host 127.0.0.1 --port 8080
```

The GGUF path belongs to this server command. The runner takes `--server-url` and
optionally `--model` for a server model identifier; it never loads a model file.
Install dependencies with `python -m pip install -r requirements.txt` in an
environment appropriate for the measurement scripts. The task tools themselves
need only Python and `requests`; their tests additionally need `pytest`.

Run the following commands from `test/shelly-plug-test/`. Start with the dev files:

```powershell
python scripts/run_tasks.py --task classify --input data/tasks/classify_dev.jsonl --out-dir outputs --limit 5
python scripts/run_tasks.py --task summarize --input data/tasks/summarize_dev.jsonl --out-dir outputs --limit 5
python scripts/run_tasks.py --task synth --input data/tasks/synth_spec.jsonl --out-dir outputs --limit 5
```

There is no separate synth dev file. The last command uses five existing specs
without changing them. Full runs use:

```powershell
python scripts/run_tasks.py --task classify --input data/tasks/classify_test.jsonl --server-url http://127.0.0.1:8080 --out-dir outputs
python scripts/run_tasks.py --task summarize --input data/tasks/summarize_test.jsonl --server-url http://127.0.0.1:8080 --out-dir outputs
python scripts/run_tasks.py --task synth --input data/tasks/synth_spec.jsonl --server-url http://127.0.0.1:8080 --out-dir outputs
```

Classification loads the eight products from `labels.json` next to the input;
`--labels <path>` overrides it. Each request uses temperature 0, seed 42,
`cache_prompt=false`, `enable_thinking=false`, and a token cap of 16, 160 or 400
for classify, summarize or synth respectively. Requests run one at a time. The
per-attempt timeout defaults to 300 seconds and is configurable with `--timeout`.
Before the first request the runner waits up to `--wait-server` seconds (default 120)
for `GET /health` to return 200, so a job started while the model is still loading
fails cleanly instead of producing error rows. A failed HTTP request or malformed
completion is retried at most twice, after waits of 2 and 4 seconds. A
completion containing `<think>`, or a non-empty `reasoning_content` field (llama-server can
move thinking text there), is recorded as a failed item without retrying it.
Token-limit completions retain their `finish_reason`; quality checks happen later.

Each invocation writes `<task>_<YYYYmmdd_HHMMSS>.jsonl` (UTC) and a sibling
`_summary.json`. The runner refuses to overwrite an existing output filename.
Every input item has a row, including explicit `error` rows for failed requests;
the command exits nonzero if any item failed. Summary token totals cover accepted
responses; failed attempts may consume additional server work. The summary
records input and output hashes, all effective messages and request parameters,
counts, and request-loop wall time. The output hash is SHA-256 of stripped texts
concatenated in input order as UTF-8, without separators. Model outputs and these
summaries are ignored by Git.

Evaluate after the job, outside measurement. Replace the output placeholders with
the paths printed by the runner:

```powershell
python scripts/evaluate_outputs.py <CLASSIFY_OUTPUT.jsonl> --input data/tasks/classify_test.jsonl
python scripts/evaluate_outputs.py <SUMMARIZE_OUTPUT.jsonl> --input data/tasks/summarize_test.jsonl
python scripts/evaluate_outputs.py <SYNTH_OUTPUT.jsonl> --input data/tasks/synth_spec.jsonl
python scripts/evaluate_outputs.py <SUMMARIZE_OUTPUT.jsonl> --input data/tasks/summarize_test.jsonl --reclassify --server-url http://127.0.0.1:8080
python scripts/evaluate_outputs.py <SYNTH_OUTPUT.jsonl> --input data/tasks/synth_spec.jsonl --reclassify --server-url http://127.0.0.1:8080
python scripts/compare_outputs.py <RUN_A.jsonl> <RUN_B.jsonl>
```

Evaluation writes `<outputs.jsonl>_eval.json` and a short table. Rows join by id;
missing inputs, failed items, and unparseable labels are reported. Classification
accuracy includes failed outputs as incorrect; macro-F1 averages all eight labels,
assigning zero where there is no support or prediction. Sentence counts use a
punctuation heuristic that preserves decimal numbers but may split abbreviations.
Synthetic near duplicates share the first 200 characters after case and whitespace
normalization; exact duplicates match the complete saved text. Optional
reclassification makes additional GPU requests, and must run outside measurement.
With `--limit`, evaluate against the same input file; `n_missing` reports its
unprocessed rows. A comparison exits zero only for matching id sets and identical
valid text for every id. Passing it demonstrates equality for those runs only;
temperature 0 and a fixed seed do not establish equality across GPU settings.

For a later, explicitly authorized measurement, run from `scripts/` in an
administrator PowerShell window. The server must already be running:

```powershell
python sweep.py --plug-ip <IP> --plan classify_plan.csv --clocks 900 1200 1500 1800 2100 full --command "python run_tasks.py --task classify --input ..\data\tasks\classify_test.jsonl --server-url http://127.0.0.1:8080 --out-dir ..\outputs"
```

This example uses existing hardware measurement scripts; no sweep is required to
test the task tools. The existing control run still uses the matrix workload.
Job timing for these tasks excludes server startup and model loading because the
server stays up. Do not compare it directly to earlier llama-bench timings that
included model loading without stating this difference.

GPU-free tests use a local fake HTTP server with canned completions:

```powershell
python -m pytest tests -q
```

The same tests also run with `python -m unittest discover -s tests -v` when
pytest is unavailable.

## Team

See the project wiki.
