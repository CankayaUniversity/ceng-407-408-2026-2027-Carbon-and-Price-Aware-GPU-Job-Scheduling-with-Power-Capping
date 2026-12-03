# CO₂RE — Carbon- and Price-Aware GPU Job Scheduling with Power Capping

**Çankaya University · Computer Engineering · CENG 407–408 · 2026–2027**

CO₂RE is a capstone project investigating how **deferrable GPU workloads** can be scheduled to reduce estimated electricity cost and grid-related carbon emissions while respecting job deadlines. The project combines electricity market data from Türkiye, measured GPU workload profiles, runtime estimation, and scheduling decisions.

> \*\*Project status — CENG 407 prototype (December 2026):\*\* Historical market data processing, GPU measurement experiments, and an initial Streamlit dashboard are available. The dashboard's scheduling feature is a demonstration, \*\*not a deployed scheduler\*\*. Forecasting, runtime estimation, automatic GPU-setting selection, and full scheduler integration remain ongoing or planned work.

## Project at a glance

|Component|Purpose|Current status|
|-|-|-|
|Electricity and carbon data|Prepare hourly electricity price and estimated average grid carbon-intensity data|Historical dataset available|
|GPU workload measurements|Measure execution time and energy at different GPU clock settings|Initial experiments and LLM task sweeps available|
|Runtime and energy estimation|Estimate the requirements of future workloads|Under development / planned|
|Scheduling|Choose when to run a workload and, eventually, which GPU setting to use|Historical demonstration only|
|Streamlit dashboard|Explore datasets and measured profiles; demonstrate scheduling options|Initial prototype available|

## How the components fit together

```text
Historical EPİAŞ data ───────────────────────┐
                                            │
GPU workload measurements ──> Job profiles ─┼──> Scheduling logic ──> Results / dashboard
                                            │         (in progress)
Runtime / energy estimation (planned) ──────┘
```

The intended final system will evaluate possible start times and GPU operating settings against an application's deadline and compare cost and carbon objectives. The current prototype only evaluates **hourly start times for a user-selected, already-measured GPU setting**, using historical data.

## Repository structure

```text
.
├── data/processed/             # Prepared historical hourly dataset
├── notebooks/                  # Data exploration and analysis
├── src/
│   ├── data\_pipeline/          # EPİAŞ data collection and processing
│   └── panel/                  # Streamlit prototype
├── test/
│   ├── llm-estimation-test/     # LLM estimation experiments
│   └── shelly-plug-test/       # GPU power measurements, raw logs and analysis
├── CONTRIBUTING.md             # Team development guidelines
└── README.md
```

For component-specific methodology and usage instructions, see:

* [Data pipeline](src/data_pipeline/README.md)
* [Streamlit dashboard](src/panel/README.md)
* [GPU measurements and LLM task sweeps](test/shelly-plug-test/README.md)
* [Contribution guidelines](CONTRIBUTING.md)

## Run the Streamlit prototype

The dashboard runs on existing repository datasets; **you do not need an NVIDIA GPU, a Shelly plug, or EPİAŞ credentials** to view the historical demonstration.

**Windows (PowerShell)** — run from the repository root:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r src/panel/requirements.txt
.\\.venv\\Scripts\\python.exe -m streamlit run src/panel/app.py
```

**Linux / macOS:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r src/panel/requirements.txt
.venv/bin/python -m streamlit run src/panel/app.py
```

Open **http://localhost:8501** and use the three tabs:

1. **Market data:** historical day-ahead prices and estimated grid carbon intensity.
2. **GPU profiles:** measured runtime and wall energy across GPU clock settings.
3. **Scheduling demo:** compare eligible hourly start times under cost, carbon, or balanced objectives for a fixed measured workload and GPU setting.

See the [panel documentation](src/panel/README.md) for details and troubleshooting.

## Datasets and experiments

### Electricity market data

The dashboard reads [`data/processed/hourly.parquet`](data/processed/hourly.parquet), containing historical hourly timestamps, EPİAŞ day-ahead electricity prices (`ptf\_try`, TRY/MWh), and estimated **average** grid carbon intensity (`ci`, kgCO₂/kWh). The current panel documentation covers January 2021 through September 2026. These values are **historical inputs**, not live forecasts.

### GPU measurements

The measurement experiments use an **NVIDIA RTX 4060 Laptop GPU** and a **Shelly smart plug** to record power at the wall, alongside GPU telemetry. Experiments compare a set of fixed GPU clock settings with unlocked full speed. Workloads include matrix operations and local Qwen3.5-9B language-model tasks (classification, summarization, and synthetic text generation).

Processed job profiles are available in [`test/shelly-plug-test/results/job\_profile.csv`](test/shelly-plug-test/results/job_profile.csv). Raw measurements, sweep plans, detailed procedures, and plots are documented in the [measurement README](test/shelly-plug-test/README.md).

**Hardware-control note:** Existing experiments use GPU **clock locking (MHz)**. The tested laptop does not support changing the watt-based GPU power limit via `nvidia-smi -pl`. Despite the project's broader power-capping goal, these results must not be presented as direct watt-limit experiments.

## Current limitations

* Scheduling is a **historical proof of concept**, not live, automatic, or production-ready job scheduling.
* The panel does **not** execute GPU workloads, change GPU clocks, or control the smart plug.
* The demo uses previously measured runtime and energy for fixed job sizes; it does not yet predict arbitrary workloads.
* Its current scheduling comparison searches hourly candidate starts for **one selected GPU setting**, rather than jointly optimizing start time and GPU setting.
* Carbon intensity is an estimated **average grid indicator**; it does not quantify marginal emissions or verified avoided CO₂.
* Cost calculations use historical day-ahead market prices, **not retail electricity bills**.
* The initial measurements come from a limited hardware and workload setup; results are not yet generalized across GPUs.

## Next steps

* Develop and validate runtime and energy estimates for additional GPU jobs.
* Implement a deadline-aware scheduling algorithm that can consider both start time and GPU operating configuration.
* Compare baseline, cost-aware, carbon-aware, and balanced scheduling strategies on consistent test scenarios.
* Connect the scheduler and estimators to the dashboard and evaluate the integrated prototype.
* Report experimental assumptions, limitations, and reproducible evaluation results.

## Contributing

Development takes place on feature branches, with pull requests reviewed by at least one teammate before merging. Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes. Avoid committing credentials, model weights, personal data, or unnecessary generated files.

\---

**CO₂RE** is an academic capstone project. The material in this repository documents prototype development and experimental work; it is not a claim of validated real-world electricity or carbon savings.

