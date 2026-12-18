# Data pipeline

Builds one table with a row for every hour in Türkiye: the electricity **price** and the grid **carbon intensity** (`ci`, kg of CO₂ emitted per kWh) of that hour. The scheduler uses this table to pick cheap and clean hours for GPU jobs. All data comes from the EPİAŞ (Energy Exchange Istanbul) Transparency Platform. See [Method](#method) for how `ci` is calculated.

## How it works

```
EPİAŞ ─► update.py ─► data/raw/<call>/YYYY-MM.parquet + MANIFEST.csv ─► build_dataset.py ─► data/processed/hourly.parquet
                                                                         (checks.py first)
```

`update.py` downloads each EPİAŞ data set (a *call* in the code) month by month. `build_dataset.py` runs the checks in `checks.py`, then merges price and carbon intensity into one hourly table.

| Data set (`call`) | Contents | Used for |
|---|---|---|
| `ptf` | Day-ahead electricity price (PTF, *piyasa takas fiyatı*: market clearing price) | `ptf_try`, `ptf_eur` |
| `rt-gen` | Hourly generation of licensed power plants, per source | `ci` |
| `ren-ul-gen` | Hourly generation of small unlicensed plants (mostly solar) | `ci` |
| `kgup-v1` | Next-day generation plan (KGÜP), published the day before | `ci_planned` |

## Run

You need `pip install -r requirements.txt` and EPİAŞ credentials in `.env` (copy `.env.example` in the repository root).

```bash
python src/data_pipeline/update.py              # download new months and rebuild the table
python src/data_pipeline/update.py --full       # download every month again
python src/data_pipeline/update.py --no-build   # download only, do not rebuild
python src/data_pipeline/build_dataset.py       # rebuild the table from the files already on disk
```

On a fresh clone there are no raw files. Use the committed `hourly.parquet`, or run `update.py`.

## Output: `data/processed/hourly.parquet`

| Column | Unit | Description |
|---|---|---|
| `timestamp` (index) | Europe/Istanbul | Start of the hour; `08:00` covers 08:00–09:00 |
| `ptf_try`, `ptf_eur` | TL/MWh, EUR/MWh | Day-ahead electricity price (PTF) |
| `gen_licensed_mwh` | MWh | Generation of licensed plants: sum of the `rt-gen` source columns, imports and exports excluded |
| `gen_unlicensed_mwh` | MWh | Generation of unlicensed plants, mostly solar |
| `ci` | kgCO₂/kWh | Actual carbon intensity. **Use this one** to score results. |
| `ci_planned` | kgCO₂/kWh | Carbon intensity from the next-day plan, known the day before. Strategies may decide with it. From 2023-01-01. |
| `ci_licensed_only` | kgCO₂/kWh | `ci` without unlicensed plants. Known in real time, so strategies may decide with it; do not score results with it. |
| `unlicensed_available` | bool | Whether unlicensed data exists for that hour |

The table ends about two months in the past, because EPİAŞ publishes unlicensed generation 1–2 months late. The first line of the build report shows the end date (`dataset end: ...`).

## Raw data

Raw files (`data/raw/<call>/YYYY-MM.parquet`) are not in git. `data/raw/MANIFEST.csv` is: one row per raw file with `call`, `month`, `fetched_at` (first download of these values), `rows` / `expected_rows` (fewer rows means missing hours) and `sha256` (a fingerprint of the values). `update.py` rewrites it at the end of every run. A changed `sha256` for an old month means EPİAŞ revised it.

- **Download:** missing or incomplete months, plus the last 3 months again (`REVISION_MONTHS` in `config.py`). `kgup-v1` starts at 2023-01.
- **Download checks:** a file is replaced only if the download has the needed columns, no duplicate or out-of-month hour and no fewer rows. Failed months are retried next run.
- **Build checks** (`checks.py`): the manifest must match the files on disk and every month up to the table end must be complete.

If EPİAŞ never publishes a month, the build stops at that gap; there is no way to skip it.

## Updating the data

Only one person runs updates, so the committed files do not conflict.

1. Run `update.py`. Read its warnings and the build report.
2. Run `git diff data/raw/MANIFEST.csv` and look for changed `sha256` values of old months (see [Raw data](#raw-data)).
3. Commit `hourly.parquet` and `MANIFEST.csv`, then tag the release: `git tag data-YYYY-MM && git push origin data-YYYY-MM`.

Experiments fix their own date range and record the data tag (`data-YYYY-MM`) their results come from.

## Method

`ci` is the generation-weighted average emission factor of each hour. See [Grid Data: How Carbon Intensity Is Calculated](https://github.com/CankayaUniversity/ceng-407-408-2026-2027-Carbon-and-Price-Aware-GPU-Job-Scheduling-with-Power-Capping/wiki/Grid-Data#how-carbon-intensity-is-calculated).

## References

- Ulutaş, T. & Kurt, Ü. (2026). *Electricity*, 7(4), 123. https://doi.org/10.3390/electricity7040123
- T.C. ETKB (2025). "Türkiye Elektrik Üretimi ve Elektrik Tüketim Noktası Emisyon Faktörleri (2023)". Fossil emission factors.
- Akın, M., Orucu, T. & Fridriksson, T. (2020). "Characterizing the Declining CO2 Emissions from Turkish Geothermal Power Plants". Stanford Geothermal Workshop. Geothermal factor (0.58).
