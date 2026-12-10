# Data pipeline

Builds an hourly table of electricity price and grid carbon intensity for Türkiye from EPİAŞ Transparency Platform data.

## Run

You need `pip install -r requirements.txt` and EPİAŞ credentials in `.env`. Copy `.env.example` in the repository root to start.

```bash
python src/data_pipeline/update.py              # download new months, rebuild data/processed/hourly.parquet
python src/data_pipeline/update.py --full       # download every month again
python src/data_pipeline/update.py --no-build   # download only, do not rebuild
python src/data_pipeline/build_dataset.py       # rebuild only, from the raw files on disk
```

`update.py` downloads, for each EPİAŞ call:

- every month that is missing on disk or has missing hours,
- the last 3 complete months again (`REVISION_MONTHS` in `config.py`). `ren-ul-gen` arrives 1–2 months late, and its values can change.

A download replaces the file on disk only if it passes these checks: it has the needed columns, no hour twice, no hour outside the month (in Istanbul time), and no fewer rows than the file on disk. A month that fails, comes back empty or fails a check is listed at the end of the run. The next run tries it again. `kgup-v1` starts at 2023-01 because it is all zeros before.

The table has no fixed end date. It ends at the newest month that has every hour for every call. This is usually limited by `ren-ul-gen`. The first line of the build report shows it (`dataset end: ...`).

## Raw data

Raw data is stored in `data/raw/<call>/YYYY-MM.parquet`, one file per call and month. These files are not in git.

`data/raw/MANIFEST.csv` is in git. It has one row per raw file: `call, month, fetched_at, rows, expected_rows, sha256`.

- `rows < expected_rows` means the month has missing hours.
- `sha256` is a fingerprint of the values. It changes only when the data changes.
- `fetched_at` is when the current values were first downloaded.

`update.py` rebuilds the manifest from the files on disk at the end of every run. `build_dataset.py` stops if the manifest does not match the files, or if a month up to the table end is missing or incomplete; `update.py` re-fetches it. On a fresh clone there are no raw files. Use the committed `hourly.parquet`, or run `update.py`.

If EPİAŞ never publishes a month (it always comes back empty), the build stops at that gap. There is no way to skip it.

## Updating the data

Only one person runs updates. Two people updating at the same time produce conflicting `hourly.parquet` and `MANIFEST.csv` files.

The file is always `data/processed/hourly.parquet`. Git tracks its versions; the file name never changes.

1. Run `update.py`. Read its warnings and the build report.
2. Run `git diff data/raw/MANIFEST.csv`. A changed `sha256` for an old month means EPİAŞ changed its values.
3. Commit `hourly.parquet` and `MANIFEST.csv`. Then run `git tag data-YYYY-MM` and `git push origin data-YYYY-MM`.

Experiments must not use the whole table. Fix a date range in the experiment's config, and write down the data tag the results come from.

## Output: `data/processed/hourly.parquet`

| Column | Unit | Description |
|---|---|---|
| `timestamp` (index) | Europe/Istanbul | Start of the hour; `08:00` covers 08:00–09:00 |
| `ptf_try`, `ptf_eur` | TL/MWh, EUR/MWh | Day-ahead market clearing price (PTF) |
| `gen_licensed_mwh` | MWh | Sum of `rt-gen` source columns (excludes imports/exports) |
| `gen_unlicensed_mwh` | MWh | Unlicensed generation (`ren-ul-gen`), mostly solar |
| `ci` | kgCO₂/kWh | Carbon intensity, unlicensed generation included. **Use this one.** |
| `ci_licensed_only` | kgCO₂/kWh | Same without unlicensed generation (comparison only) |
| `ci_planned` | kgCO₂/kWh | Planned `ci` from the KGÜP generation plan (`kgup-v1`), known the day before. Includes unlicensed solar. Slightly lower than the actual `ci`. Available from 2023-01-01 |
| `unlicensed_available` | bool | Whether unlicensed data exists for that hour |

## Method

`ci = Σ (generation_i × emission_factor_i) / (licensed + unlicensed generation)`, following Ulutaş and Kurt (2026).

- Direct (operational) CO₂ only; no life-cycle emissions. Renewables, biomass and all unlicensed sources = 0.
- Geothermal = 0.58 tCO₂/MWh (measured Turkish value); Ulutaş and Kurt use 0.
- Unlicensed generation is settlement-based grid injection, a lower bound, so `ci` may be slightly overstated.
- `ci` is an average, not a marginal, intensity.
- `ci_planned` uses only the sources in both `kgup-v1` and `rt-gen` (`diger` and the `rt-gen`-only sources, ~0.5% of generation, are left out). See `notebooks/planned_ci_eda.ipynb`.

## References

- Ulutaş, T. & Kurt, Ü. (2026). *Electricity*, 7(4), 123. https://doi.org/10.3390/electricity7040123
- T.C. ETKB (2025). "Türkiye Elektrik Üretimi ve Elektrik Tüketim Noktası Emisyon Faktörleri (2023)". Fossil emission factors.
- Akın, M., Orucu, T. & Fridriksson, T. (2020). "Characterizing the Declining CO2 Emissions from Turkish Geothermal Power Plants". Stanford Geothermal Workshop. Geothermal factor (0.58).