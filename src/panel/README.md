# CO₂RE Streamlit dashboard

Historical research prototype for CENG 407. Explore EPİAŞ prices and actual/planned average carbon intensity, measured GPU energy–runtime trade-offs, and compare the six strategies in [`src/simulation`](../simulation/README.md). The dashboard does not execute jobs or control GPUs.

## Run from the repository root

Use the shared project environment described in the [root README](../../README.md). From the repository root:

```bash
python -m streamlit run src/panel/app.py
```

No EPİAŞ credentials, GPU or smart plug are needed for historical visualization.

## Features

- **Market data:** hourly PTF, actual and KGÜP planned carbon intensity, daily comparison and CSV. Planned data begins in 2023; missing values are not filled.
- **GPU profiles:** all measured workloads, wall/above-idle energy, runtime and energy differences against the same workload's full-speed reference, trade-off chart and CSV with workload and energy-basis identifiers. Above-idle is the default. Positive runtime change means slower; positive energy saving means lower consumption.
- **Scheduling comparison:** calls the shared engine's `simulate` and `summarize` functions directly, with date range, arrival hour, deadline window (including overnight), workload copies, energy basis, objective, candidate interval, naive/planned carbon information and duration margin. Results include all six strategies, cost, carbon, energy, deadline misses and daily scheduling decisions. Export daily and summary CSVs (original engine units: kWh, kg CO₂, TRY), plus a JSON file with all submitted parameters and SHA-256 fingerprints of both input files. Keep all three together for reproducibility. Oracle is a hindsight reference. Missed deadlines are shown, not hidden.

## Tests

```bash
python -m pytest src/panel/tests src/simulation/tests -v
```

Profile calculations and adapter parity tests use small deterministic fixtures. The original `simulator.py` remains in the repository for the legacy prototype and existing cross-checks; the V2 interface uses the shared engine instead.

## Data and limitations

- `data/processed/hourly.parquet`: historical PTF (TRY/MWh) and estimated average carbon intensity (kg CO₂/kWh).
- `test/shelly-plug-test/results/job_profile.csv`: measured durations and wall/above-idle energy for RTX 4060 Laptop GPU workloads. GPU clock locking is not direct watt-based power control.
- One job per day; linear size scaling and uniform energy distribution; decisions are made once at arrival. No live predictions or scheduling execution. Actual carbon data is used to score decisions, not to inform non-oracle strategies. Cost is a wholesale-price scenario, and carbon estimates are not verified avoided emissions.

Follow [CONTRIBUTING.md](../../CONTRIBUTING.md) for changes and review.
