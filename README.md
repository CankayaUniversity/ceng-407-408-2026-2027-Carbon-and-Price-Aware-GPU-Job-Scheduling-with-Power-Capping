# CO₂RE — Carbon- and Price-Aware GPU Job Scheduling with Power Capping

**Çankaya University · Computer Engineering · CENG 407–408 · 2026–2027**

CO₂RE is a capstone research project investigating energy-efficient scheduling of deferrable GPU workloads based on electricity prices, estimated grid carbon intensity, and job deadlines. The project combines historical electricity market data, measured GPU workload profiles, job duration and energy estimation, and scheduling strategies to evaluate energy, cost, carbon, and runtime trade-offs.

For project documentation, planning, and research details, see the [Project Wiki](https://github.com/CankayaUniversity/ceng-407-408-2026-2027-Carbon-and-Price-Aware-GPU-Job-Scheduling-with-Power-Capping/wiki).

## Repository Structure

| Path | Description |
| --- | --- |
| [`src/data_pipeline/`](src/data_pipeline/README.md) | EPİAŞ electricity market and carbon intensity data pipeline |
| [`src/simulation/`](src/simulation/README.md) | Historical simulation and scheduling strategy evaluation |
| [`src/job_profiler/`](src/job_profiler/README.md) | Token-based job duration and energy estimation |
| [`src/job_benchmark/`](src/job_benchmark/README.md) | Sample-based duration and energy estimation for new LLM jobs |
| [`src/panel/`](src/panel/README.md) | Interactive Streamlit dashboard |
| [`data/processed/`](data/processed/) | Processed historical market datasets |
| [`notebooks/`](notebooks/) | Exploratory data analysis and research notebooks |
| [`test/shelly-plug-test/`](test/shelly-plug-test/README.md) | GPU workload and energy measurement experiments |
| [`test/llm-estimation-test/`](test/llm-estimation-test/README.md) | Runtime and energy estimation experiments |

## Installation

Use Python 3.11 and run the following commands from the repository root.

The data pipeline, simulation engine, job profiler, and dashboard share a single virtual environment and the root `requirements.txt`. Testing and linting dependencies are installed from `requirements-test.txt` (see [Testing](#testing)).

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Hardware-specific experiments may require additional dependencies documented in their respective directories.

## Running the Components

### Streamlit Dashboard

```bash
python -m streamlit run src/panel/app.py
```

Open `http://localhost:8501` in your browser.

Explore historical market data, measured GPU profiles, and comparisons between six scheduling strategies. PC-1 also supports token-based estimates and importing a previously generated job benchmark JSON. No GPU, smart plug, or EPİAŞ credentials are required to use the dashboard.

### Historical Simulation

```bash
python src/simulation/simulate.py
```

See the [simulation documentation](src/simulation/README.md) for configuration options, strategies, assumptions, and reproducible experiment outputs.

### Job Profiler

```bash
python src/job_profiler/job_profiler.py predict --model src/job_profiler/co2re_job_model.json --task summarize --prompt-tokens 600
```

See the [job profiler documentation](src/job_profiler/README.md) for training, prediction, validation, and model limitations.

### Quick Job Benchmark

The [job benchmark](src/job_benchmark/README.md) estimates a new LLM batch from sampled requests using a running llama-server and the matching GPU profile. Generate the result with `--setting` to include per-setting duration and energy estimates. Import the resulting JSON in the dashboard as described in the [panel documentation](src/panel/README.md#importing-a-quick-benchmark).

### Data Pipeline

```bash
python src/data_pipeline/update.py          # fetch new months and rebuild
python src/data_pipeline/build_dataset.py   # rebuild only
```

Fetching new market data requires EPİAŞ credentials. See the [data pipeline documentation](src/data_pipeline/README.md) for configuration and dataset details.

## Testing

Use the activated virtual environment and install the shared test dependencies from the repository root:

```bash
python -m pip install -r requirements-test.txt
python -m pip check
```

Run the component tests with the same runner and coverage thresholds as CI:

```bash
python .github/scripts/run_component_tests.py data-pipeline
python .github/scripts/run_component_tests.py panel
python .github/scripts/run_component_tests.py simulation
python .github/scripts/run_component_tests.py job-profiler
python .github/scripts/run_component_tests.py job-benchmark
python .github/scripts/run_component_tests.py measurement
```

See [Automated Testing and Coverage](.github/TESTING.md) for CI helper tests, linting, coverage thresholds, and reports.

## Contributing

Follow [CONTRIBUTING.md](CONTRIBUTING.md) for branch conventions, commit messages, data handling, and pull request reviews.

---

CO₂RE is an academic research prototype. Historical simulation results represent estimated outcomes under documented assumptions, not verified real-world savings.
