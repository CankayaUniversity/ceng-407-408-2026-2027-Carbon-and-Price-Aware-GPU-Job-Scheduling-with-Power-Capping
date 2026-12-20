# CO₂RE Streamlit dashboard

Historical research prototype for CENG 407. Explore EPİAŞ prices and actual/planned average carbon intensity, measured GPU energy–runtime trade-offs, and compare the six strategies in [`src/simulation`](../simulation/README.md). The dashboard does not execute jobs or control GPUs.

## Run from the repository root

Use the shared project environment described in the [root README](../../README.md). From the repository root:

```bash
python -m streamlit run src/panel/app.py
```

No EPİAŞ credentials, GPU or smart plug are needed for historical visualization.

## Features

- **Guided interface:** a brief introduction with Get started, an immediately accessible scheduling comparison, grouped job/time/goal controls, advanced research settings, and expandable analysis details. Research assumptions are collected under **Assumptions & limits**; warnings about unavailable data or missed deadlines remain inline.
- **Shared market loading:** `app.py` renders the three tabs in separate functions and caches the canonical `src/simulation/model.py` market loader once per source-file version. The display converts only the selected day to local timestamps and TRY/MWh; the scheduler retains timezone-aware timestamps and TRY/kWh. Files remain the data source; no database or extra dependency is introduced.

- **Market data:** hourly PTF, actual and KGÜP planned carbon intensity, daily comparison and CSV, plus a selectable year’s mean historical price/carbon by local hour (only available observations; not a forecast). Planned data begins in 2023; missing values are not filled.
- **Measured configuration:** select PC-1 or PC-2 in the sidebar. Measured jobs use only the selected configuration's CSV; the PC-1 estimator uses its separately calibrated model. Results are shown only for the matching configuration, profile kind and source version. The LLM models differ, so these are not isolated GPU benchmarks.
- **GPU profiles:** wall/above-idle energy, runtime and energy differences against the same configuration and workload's full-speed reference, and non-dominated runtime–energy settings based on measured averages. Runtime and energy charts include mean ± one sample SD. Wall and duration SD come from the profile CSV; above-idle SD is calculated from the corresponding individual runs (`*_runs.csv`). The mean-based Pareto labels are descriptive, not evidence of statistically significant differences. The profile CSV includes the SDs, configuration, workload, energy basis and fingerprints of both source files. Above-idle is the default. Positive runtime change means slower; positive energy saving means lower consumption.
- **Scheduling comparison:** calls the shared engine's `simulate` and `summarize` functions directly, with date range, arrival hour, deadline window (including overnight), workload copies, energy basis, objective, candidate interval, naive/planned carbon information and duration margin. Results include all six strategies, cost, carbon, energy, deadline misses and daily scheduling decisions. Export daily and summary CSVs (original engine units: kWh, kg CO₂, TRY), plus a JSON file with all submitted parameters, the selected configuration, GPU/model identity, source paths and SHA-256 fingerprints of the market data and the measured, token-estimated or benchmark-based profile. All three files share a run ID derived from the submitted parameters and input fingerprints. Keep them together for reproducibility. Oracle is a hindsight reference. Missed deadlines are shown, not hidden. By default the comparison covers up to seven historical arrivals. Summary cards highlight lower and higher simulated totals versus Immediate, with the same units and absolute differences. Non-positive baselines use absolute differences rather than misleading percentages; measured GPU cards show energy and runtime for the same lowest-energy setting versus full speed. Display scaling does not change workload, values or exports. Daily decision context uses Istanbul clock labels and shows arrival-time price/carbon signals alongside historical values. The selected-day carbon MAE is the unweighted mean absolute difference across finite paired hourly estimates (g CO₂/kWh); any partial final hour counts once. It is local to that window, not a general forecast evaluation. Historical carbon intensity is itself estimated from generation data.

- **Estimated jobs:** PC-1 can estimate a new LLM batch from task, input tokens per request and request count using the saved [job profiler](../job_profiler/README.md). Estimates feed the same six-strategy engine and are clearly distinguished from measurements. The GPU profiles tab remains measured-only. The generated profile, model fingerprint and request parameters are included in the exports; no job is executed.

- **Sample measurement:** PC-1 can also use the JSON result produced by a previously run [job benchmark](../job_benchmark/README.md). This is a third scheduling input, separate from measured workloads and token-based estimates.

### Using a sample measurement

1. Generate a result outside the dashboard with the benchmark CLI and the actual GPU setting (for example, `--setting full`). Use the matching PC-1 GPU, Qwen3.5-9B model, profiler model and job-profile data.
2. In the dashboard select PC-1, then **Scheduling comparison → Use a sample measurement**. The latest valid producer result in `src/job_benchmark/runs/` is selected by its recorded UTC timestamp; invalid results are skipped with a warning. Alternatively upload a generated `benchmark_*.json` (maximum 5 MiB). An explicit upload takes precedence, and an invalid upload is not silently replaced. Confirm the configuration. The current benchmark format does not contain a hardware/model fingerprint, so this confirmation is not automatic verification.
3. Choose the energy basis, historical arrival window and objective, then run the strategy comparison. The file represents the whole sequential batch; no workload multiplier is applied.

The panel validates the imported estimates, their intervals and setting identifiers. Benchmark clock names such as `1200` are mapped to the simulation's `lgc_1200`. All strategies require a full-speed baseline; unavailable settings or settings without the selected energy estimate are excluded rather than imputed. If full-speed energy is unavailable for the selected basis, select an available basis or regenerate the benchmark. PC-2 remains measured-only.

The preview includes the nominal interval level, duration, wall/above-idle energy intervals, reference power, and reference-task counts. Statistical lower bounds may be negative; they are shown as reported, not used as physical quantities. A single-task speed ratio lacks between-task ratio uncertainty. The scheduler uses only point estimates (with the existing optional runtime safety margin); the intervals do not guarantee deadline satisfaction. Energy is inferred from reference-task power, not a plug measurement of the new job.

Comparisons assume the benchmark is already complete when the simulated job arrives and reuse the imported job estimates for each historical day. The benchmark performs extra inference; its answers are not reused. Its elapsed time is reported, but the benchmark's time, energy, carbon and cost are excluded from strategy totals. These results are not net savings after benchmarking.

The run JSON contains the upload SHA-256, validated setting estimates and intervals, sample count, confidence, benchmark time and configuration-confirmation basis. The profile CSV lists which settings were used, and the profile, daily and summary CSVs carry the benchmark fingerprint and relevant provenance. The file's original input path, sample request IDs and server parameters are not exported. Keep the original JSON and the run exports together to reproduce the comparison. Changing the selected result contents requires a new confirmation and hides results from the old file. The panel does not execute inference, check a live server, or alter GPU clocks.

### Measured input range, context limit and batch size

The input field allows the task-specific context limit (4096 minus the output cap),
but warns immediately when the prompt length is outside the measured range.
Defaults are rounded medians of measured request lengths, excluding warm-up rows.
Estimated controls update independently so prompt edits do not leave other
controls in an unsubmitted form. Only the Run strategy comparison button starts
an estimate and scheduling comparison; displayed results remain tied to the last
submitted parameters. Measured workloads still use a batched form.

| Task | Measured input tokens | Default input | Measured batch size (default) | Measured requests across runs |
|---|---:|---:|---:|---:|
| Classify | 133–549 | 270 | 480 | 8,640 |
| Summarize | 354–1,200 | 513 | 120 | 2,160 |
| Synth | 74–87 | 77 | 32 | 576 |

These bounds describe the observed PC-1 request data, not a guarantee of accuracy.
Each task has 18 measured runs (six GPU settings, three repeats). Batch defaults
match those runs; different batch sizes remain available but produce a separate
warning because they have not been independently validated. Even matching the
measured size does not reproduce the original mixed-length workload.
Out-of-range prompt inputs and different batch sizes are flagged before submission
and on the submitted results. The estimated-profile, daily and summary CSVs and
run JSON preserve the input range, request count, measured batch size, both flags
and calibration source fingerprints.
The snapshot in `calibration.py` is derived from `llm_requests.csv` and
`llm_request_runs.csv` under `test/shelly-plug-test/data/raw/requests/` and tied
to the saved model's canonical JSON fingerprint. Recompute the snapshot and review
its source-parity tests when the calibrated model or training data changes.

## Tests

From the repository root, run each component's tests separately:

```bash
cd src/panel
python -m pytest -v
cd ../..
cd src/simulation
python -m pytest -v
cd ../..
```

Profile calculations, presentation helpers and adapter parity tests use small deterministic fixtures. Benchmark import tests exercise the real estimation/transfer functions, invalid and incomplete files, energy units and all six strategies without a GPU or server. Streamlit AppTest checks the actual dashboard with committed datasets, both measured configurations, estimated and imported benchmark jobs, scheduling results, stale-result handling and invalid dates; no browser or GPU is required.

## Data and limitations

- `data/processed/hourly.parquet`: historical PTF (TRY/MWh) and estimated average carbon intensity (kg CO₂/kWh).
- `test/shelly-plug-test/results/job_profile.csv`: PC-1, RTX 4060 Laptop GPU; Qwen3.5-9B Q4_K_M for LLM workloads.
- `test/llm-estimation-test/results/task_sweeps/job_profile_pc-2.csv`: PC-2, RTX 3060 Laptop GPU; Qwen3.5-4B Q4_K_M for LLM workloads.
- Both profile files report measured duration and wall/above-idle energy. GPU clock locking is not direct watt-based power control. No extrapolation to unmeasured hardware or models.
- KGÜP publication hour 23 is a conservative simulation assumption, not a verified first-publication time. Beyond the available plan, the engine repeats the same hour of the latest published plan.
- One job per day; linear size scaling and uniform energy distribution; decisions are made once at arrival. No live predictions or scheduling execution. Actual carbon data is used to score decisions, not to inform non-oracle strategies. Cost is a wholesale-price scenario, and carbon estimates are not verified avoided emissions.

Follow [CONTRIBUTING.md](../../CONTRIBUTING.md) for changes and review.
