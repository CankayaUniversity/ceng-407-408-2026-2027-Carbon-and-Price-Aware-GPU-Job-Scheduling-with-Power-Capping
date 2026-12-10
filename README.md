# CO₂RE — Carbon- and Price-Aware GPU Job Scheduling with Power Capping

**Çankaya University · Computer Engineering · CENG 407–408 · 2026–2027**

CO₂RE is a capstone research project investigating energy-efficient scheduling of deferrable GPU workloads based on electricity prices, estimated grid carbon intensity, and job deadlines. The project combines historical electricity market data, measured GPU workload profiles, and scheduling strategies to evaluate energy, cost, carbon, and runtime trade-offs.

For project documentation, planning, and research details, see the [Project Wiki](https://github.com/CankayaUniversity/ceng-407-408-2026-2027-Carbon-and-Price-Aware-GPU-Job-Scheduling-with-Power-Capping/wiki).

## Repository Structure

| Path | Description |
| --- | --- |
| [`src/data_pipeline/`](src/data_pipeline/README.md) | EPİAŞ electricity market and carbon intensity data pipeline |
| [`src/simulation/`](src/simulation/README.md) | Historical simulation and scheduling strategy evaluation |
| [`src/panel/`](src/panel/README.md) | Interactive Streamlit dashboard |
| [`data/processed/`](data/processed/) | Processed historical market datasets |
| [`notebooks/`](notebooks/) | Exploratory data analysis and research notebooks |
| [`test/shelly-plug-test/`](test/shelly-plug-test/README.md) | GPU workload and energy measurement experiments |
| [`test/llm-estimation-test/`](test/llm-estimation-test/README.md) | Runtime and energy estimation experiments |

## Installation

Use Python 3.11 and run all commands from the repository root.

The data pipeline, simulation engine, dashboard, and their tests share a single virtual environment and the root `requirements.txt`.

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

Explore historical market data, measured GPU profiles, and comparisons between six scheduling strategies. No GPU, smart plug, or EPİAŞ credentials are required.

### Historical Simulation

```bash
python src/simulation/simulate.py
```

See the [simulation documentation](src/simulation/README.md) for configuration options, strategies, assumptions, and reproducible experiment outputs.

### Data Pipeline

```bash
python src/data_pipeline/update.py          # fetch new months and rebuild
python src/data_pipeline/build_dataset.py   # rebuild only
```

Fetching new market data requires EPİAŞ credentials. See the [data pipeline documentation](src/data_pipeline/README.md) for configuration and dataset details.

## Testing

```bash
python -m pytest src/panel/tests src/simulation/tests src/data_pipeline/tests -v
```

## Contributing

Follow [CONTRIBUTING.md](CONTRIBUTING.md) for branch conventions, commit messages, data handling, and pull request reviews.

---

CO₂RE is an academic research prototype. Historical simulation results represent estimated outcomes under documented assumptions, not verified real-world savings.
