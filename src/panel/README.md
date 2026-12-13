# CO₂RE Streamlit dashboard

Historical research prototype for CENG 407. Explore EPİAŞ prices and actual/planned average carbon intensity, measured GPU energy–runtime trade-offs, and compare the six strategies in [`src/simulation`](../simulation/README.md). The dashboard does not execute jobs or control GPUs.

## Run from the repository root

Use the shared project environment described in the [root README](../../README.md). From the repository root:

```bash
python -m streamlit run src/panel/app.py
```

No EPİAŞ credentials, GPU or smart plug are needed for historical visualization.

## Features

- **Guided interface:** friendly workload and goal labels, concise input help, a glossary, result headlines, grouped scheduling controls and a collapsed Advanced section. Research assumptions are collected under **Assumptions & limits**; warnings about unavailable data or missed deadlines remain inline.
- **Shared market loading:** `app.py` renders the three tabs in separate functions and caches the canonical `src/simulation/model.py` market loader once per source-file version. The display converts only the selected day to local timestamps and TRY/MWh; the scheduler retains timezone-aware timestamps and TRY/kWh. Files remain the data source; no database or extra dependency is introduced.

- **Market data:** hourly PTF, actual and KGÜP planned carbon intensity, daily comparison and CSV. Planned data begins in 2023; missing values are not filled.
- **Measured configuration:** select PC-1 or PC-2 in the sidebar. Measured jobs use only the selected configuration's CSV; the PC-1 estimator uses its separately calibrated model. Results are shown only for the matching configuration, profile kind and source version. The LLM models differ, so these are not isolated GPU benchmarks.
- **GPU profiles:** wall/above-idle energy, runtime and energy differences against the same configuration and workload's full-speed reference, and non-dominated runtime–energy settings based on measured averages. Runtime and energy charts include mean ± one sample SD. Wall and duration SD come from the profile CSV; above-idle SD is calculated from the corresponding individual runs (`*_runs.csv`). The mean-based Pareto labels are descriptive, not evidence of statistically significant differences. The profile CSV includes the SDs, configuration, workload, energy basis and fingerprints of both source files. Above-idle is the default. Positive runtime change means slower; positive energy saving means lower consumption.
- **Scheduling comparison:** calls the shared engine's `simulate` and `summarize` functions directly, with date range, arrival hour, deadline window (including overnight), workload copies, energy basis, objective, candidate interval, naive/planned carbon information and duration margin. Results include all six strategies, cost, carbon, energy, deadline misses and daily scheduling decisions. Export daily and summary CSVs (original engine units: kWh, kg CO₂, TRY), plus a JSON file with all submitted parameters, the selected configuration, GPU/model identity, source paths and SHA-256 fingerprints of the market data and the measured or estimated profile. All three files share a run ID derived from the submitted parameters and input fingerprints. Keep them together for reproducibility. Oracle is a hindsight reference. Missed deadlines are shown, not hidden. Expand the daily decision context to inspect the engine's arrival-time price/carbon signals alongside historical hindsight values.

- **Estimated jobs:** PC-1 can estimate a new LLM batch from task, input tokens per request and request count using the saved [job profiler](../job_profiler/README.md). Estimates feed the same six-strategy engine and are clearly distinguished from measurements. The GPU profiles tab remains measured-only. The generated profile, model fingerprint and request parameters are included in the exports; no job is executed.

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

Profile calculations, presentation helpers and adapter parity tests use small deterministic fixtures. Streamlit AppTest checks the actual dashboard with committed datasets, both measured configurations, estimated jobs, scheduling results, stale-result handling and invalid dates; no browser or GPU is required.

## Data and limitations

- `data/processed/hourly.parquet`: historical PTF (TRY/MWh) and estimated average carbon intensity (kg CO₂/kWh).
- `test/shelly-plug-test/results/job_profile.csv`: PC-1, RTX 4060 Laptop GPU; Qwen3.5-9B Q4_K_M for LLM workloads.
- `test/llm-estimation-test/results/task_sweeps/job_profile_pc-2.csv`: PC-2, RTX 3060 Laptop GPU; Qwen3.5-4B Q4_K_M for LLM workloads.
- Both profile files report measured duration and wall/above-idle energy. GPU clock locking is not direct watt-based power control. No extrapolation to unmeasured hardware or models.
- KGÜP publication hour 23 is a conservative simulation assumption, not a verified first-publication time. Beyond the available plan, the engine repeats the same hour of the latest published plan.
- One job per day; linear size scaling and uniform energy distribution; decisions are made once at arrival. No live predictions or scheduling execution. Actual carbon data is used to score decisions, not to inform non-oracle strategies. Cost is a wholesale-price scenario, and carbon estimates are not verified avoided emissions.

Follow [CONTRIBUTING.md](../../CONTRIBUTING.md) for changes and review.
