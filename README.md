
# CO₂RE — Carbon- and Price-Aware GPU Job Scheduling with Power Capping

**Çankaya University · Computer Engineering · CENG 407–408 · 2026–2027**

CO₂RE is a capstone research project investigating how **deferrable GPU workloads** can be scheduled with awareness of electricity prices, estimated grid carbon intensity, execution time, and energy consumption. The goal is to study the trade-offs between estimated electricity cost, grid-related emissions, and job deadlines using historical market data and measured GPU workload profiles.

> **Project status — CENG 407 prototype (December 2026):** Historical electricity market data, GPU measurement experiments, and an initial Streamlit dashboard are available. The dashboard includes a **historical scheduling demonstration, not a deployed or fully integrated scheduler**. Runtime and energy estimation experiments are available, but forecasting, automatic GPU-setting selection, and integration of the final scheduler remain ongoing or planned work.

## Project at a glance

| Component | Purpose | Current status |
| --- | --- | --- |
| Electricity and carbon data | Prepare hourly electricity prices and estimated average grid carbon intensity for Türkiye | Historical dataset available |
| GPU workload measurements | Measure runtime and wall energy at different GPU clock settings | Initial experiments and LLM task sweeps available |
| Runtime and energy estimation | Estimate requirements of future GPU workloads | Preliminary experiments available; not integrated into the dashboard |
| Scheduling | Select a start time and, eventually, a GPU operating configuration subject to deadlines | Historical start-time demonstration only |
| Streamlit dashboard | Explore market data, measured GPU profiles, and scheduling choices | Initial prototype available |

## System architecture

```mermaid
flowchart LR
    market["Historical EPİAŞ market data"] --> demo["Historical scheduling demo"]
    profiles["Measured GPU job profiles"] --> demo
    market --> dashboard["Streamlit dashboard"]
    profiles --> dashboard
    demo --> dashboard

    profiles -.-> estimator["Runtime and energy estimation"]
    estimator -.-> scheduler["Integrated deadline-aware scheduler"]
    market -.-> scheduler
    scheduler -.-> dashboard
```

**Diagram legend:** Solid arrows represent data flows in the current prototype. Dashed arrows represent planned integrations, including the estimation model and final scheduler. Some estimation experiments already exist, but these components are **not yet connected** to the Streamlit dashboard.

The intended final system will evaluate possible start times and GPU operating configurations against a job's deadline and compare cost and carbon objectives. **The current scheduling demonstration evaluates hourly candidate start times for one user-selected, previously measured GPU setting.** It does not jointly optimize start time and GPU settings.

## Repository structure

| Path | Description |
| --- | --- |
| [`data/processed/hourly.parquet`](data/processed/hourly.parquet) | Historical hourly electricity market and estimated carbon-intensity dataset |
| `notebooks/` | Data exploration and analysis |
| [`src/data_pipeline/`](src/data_pipeline/README.md) | EPİAŞ data collection and processing |
| [`src/panel/`](src/panel/README.md) | Streamlit dashboard and historical scheduling demonstration |
| [`test/shelly-plug-test/`](test/shelly-plug-test/README.md) | GPU power measurements, LLM task sweeps, raw logs, and results |
| [`test/llm-estimation-test/`](test/llm-estimation-test/README.md) | Independent runtime and energy estimation experiments |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Team workflow, review rules, and repository guidelines |

Each component's README contains more detailed instructions and experimental information.

## Run the Streamlit prototype

The dashboard reads datasets already stored in this repository. **An NVIDIA GPU, Shelly smart plug, or EPİAŞ API credentials are not required** to run the historical demonstration.

Run these commands from the **repository root**.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r src/panel/requirements.txt
.\.venv\Scripts\python.exe -m streamlit run src/panel/app.py
```

### Linux / macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r src/panel/requirements.txt
.venv/bin/python -m streamlit run src/panel/app.py
```

Open **http://localhost:8501** in your browser. The dashboard has three tabs:

1. **Market data:** Explore historical day-ahead electricity prices and estimated average grid carbon intensity.
2. **GPU profiles:** Compare measured execution times and wall energy across GPU clock settings.
3. **Scheduling demo:** Explore eligible hourly start times under lowest-cost, lowest-estimated-carbon, or balanced objectives for a selected measured job and GPU setting.

See the [Streamlit panel documentation](src/panel/README.md) for component details, assumptions, and troubleshooting.

## Datasets and experiments

### Electricity market data

The panel reads [`data/processed/hourly.parquet`](data/processed/hourly.parquet), prepared by the [data pipeline](src/data_pipeline/README.md). Relevant fields include:

| Field | Unit | Meaning |
| --- | --- | --- |
| `timestamp` | Türkiye local time (`Europe/Istanbul`) | Start of the hourly interval |
| `ptf_try` | TRY/MWh | EPİAŞ day-ahead market clearing price |
| `ci` | kgCO₂/kWh | Estimated average operational grid carbon intensity |

The current historical dataset covers **January 2021 through September 2026**. These values are **not live measurements or forecasts**. The `ci` field is an estimated average indicator, not a measure of marginal emissions or verified avoided CO₂.

### GPU measurements and LLM task sweeps

The primary measurement experiments use an **NVIDIA RTX 4060 Laptop GPU** and a **Shelly smart plug** to measure power at the wall, alongside GPU telemetry. Workloads include matrix operations and local Qwen3.5-9B language-model tasks: classification, summarization, and synthetic text generation.

Experiments compare several fixed GPU clock settings with unlocked full speed. Their processed scheduling-input profiles are stored in [`test/shelly-plug-test/results/job_profile.csv`](test/shelly-plug-test/results/job_profile.csv). See the [measurement and task-sweep documentation](test/shelly-plug-test/README.md) for the experimental setup, methodology, raw measurements, and results.

Separate experiments on an **RTX 3060 Laptop GPU** investigate the accuracy of LLM-based runtime and energy predictions compared with measured results and a measurement-based formula. See the [LLM estimation experiments](test/llm-estimation-test/README.md). These experiments are not yet an integrated runtime estimator for the dashboard.

**Hardware-control distinction:** The existing experiments use **GPU clock locking (MHz)** via `nvidia-smi -lgc`, not direct watt-based power-limit control. The tested laptops do not support setting the watt-based limit using `nvidia-smi -pl`; consequently, the measurements must not be described as direct watt-limit experiments.

## Current limitations

- The Streamlit application is a **historical research prototype**, not a live or production-ready GPU scheduler.
- It does **not** execute GPU workloads, change GPU clock settings, or control the Shelly smart plug.
- The scheduling demo uses previously measured runtimes and energy for fixed workload sizes; it cannot yet predict arbitrary new jobs.
- The demo searches hourly candidate start times for **one selected GPU setting** rather than jointly optimizing start time and GPU configuration.
- The electricity data is historical. No live market-data feed or forecasting model is integrated into the panel.
- Carbon estimates use **average operational grid carbon intensity**, not marginal emissions or verified avoided CO₂.
- Cost estimates use **historical EPİAŞ day-ahead market prices**, not retail electricity tariffs or actual electricity bills.
- The demonstration assumes measured job energy is distributed uniformly throughout execution when calculating hourly cost and carbon estimates.
- Experimental results are based on a limited number of GPUs, workloads, and measurement conditions; they should not be generalized without further validation.

## Next steps

- Improve the Streamlit dashboard with clearer GPU runtime-versus-energy comparisons.
- Develop and validate runtime and energy estimates for additional GPU workloads.
- Implement a deadline-aware scheduler that evaluates both start time and GPU operating configuration.
- Compare immediate execution with cost-aware, carbon-aware, and balanced scheduling strategies on consistent scenarios.
- Integrate the scheduler and runtime estimator into the dashboard, then evaluate the combined prototype.
- Document experimental assumptions, limitations, reproducibility, and evaluation results.

## Contributing

Development takes place on feature branches. Changes are submitted through pull requests and reviewed by **at least one teammate before merging**. Follow [`CONTRIBUTING.md`](CONTRIBUTING.md) for branch conventions, commit messages, data handling, and review requirements.

Do not commit credentials, personal information, model weights, or unnecessary generated files.

---

**CO₂RE** is an academic capstone research project. Repository content documents prototype development and experimental work; it does **not** claim validated real-world electricity-cost or carbon-emission savings.
