# Data pipeline

Builds an hourly table of electricity price and grid carbon intensity for Türkiye from EPİAŞ Transparency Platform data.

## Run

Requires `pip install -r requirements.txt` and EPİAŞ credentials in `.env` (copy `.env.example` in the repository root).

```bash
python src/data_pipeline/update.py          # fetch new + recent months, rebuild data/processed/hourly.parquet
python src/data_pipeline/update.py --full   # fetch every month again
python src/data_pipeline/build_dataset.py   # rebuild only, from the raw files on disk
```

`update.py` fetches every month up to the last complete one that is missing on disk, plus the last 3 months again (`REVISION_MONTHS` in `config.py`), because `ren-ul-gen` arrives 1–2 months late and can be revised. A month that fails or comes back empty is reported and skipped; the others are kept, and the next run tries it again. A month that comes back with fewer rows than the file on disk does not replace it; it is listed at the end of the run. `kgup-v1` starts at 2023-01 (all zeros before).

There is no hard-coded end date. The table ends at the newest month that every call has data for, which is usually limited by `ren-ul-gen`. To see the current range, check the first line of the `build_dataset.py` report (`dataset end: ...`) or the newest `ren-ul-gen` month in `data/raw/MANIFEST.csv`.

## Raw data

Raw data is stored per call and month in `data/raw/<call>/YYYY-MM.parquet` and is not committed. `data/raw/MANIFEST.csv` is committed and has one row per file: `call, month, fetched_at, rows, expected_rows, sha256`. `rows < expected_rows` means the month has missing hours. `sha256` is computed from the values only (not the file or the fetch time), so downloading unchanged data keeps it unchanged.

`build_dataset.py` stops if a month inside the table range is missing from the manifest or from disk. On a fresh clone there are no raw files: use the committed `hourly.parquet`, or run `update.py`.

## Updating the data

The file is always `data/processed/hourly.parquet`; versions are tracked with git, not file names.

1. Run `update.py` and check its warnings and the build report.
2. Check `git diff data/raw/MANIFEST.csv`: a changed `sha256` for an existing month means EPİAŞ revised its values (a new `fetched_at` alone does not).
3. Commit `hourly.parquet` and `MANIFEST.csv`, then `git tag data-YYYY-MM` and `git push origin data-YYYY-MM`.

Experiments must not use the whole table: fix a date range in the experiment's own config, and state which data tag the results were produced with.

## Output: `data/processed/hourly.parquet`

| Column | Unit | Description |
|---|---|---|
| `timestamp` (index) | Europe/Istanbul | Start of the hour; `08:00` covers 08:00–09:00 |
| `ptf_try`, `ptf_eur` | TL/MWh, EUR/MWh | Day-ahead market clearing price (PTF) |
| `gen_licensed_mwh` | MWh | Sum of `rt-gen` source columns (excludes imports/exports) |
| `gen_unlicensed_mwh` | MWh | Unlicensed generation (`ren-ul-gen`), mostly solar |
| `ci` | kgCO₂/kWh | Carbon intensity, unlicensed generation included. **Use this one.** |
| `ci_licensed_only` | kgCO₂/kWh | Same without unlicensed generation (comparison only) |
| `ci_planned` | kgCO₂/kWh | Planned `ci` from the KGÜP plan (`kgup-v1`), known the day before. Includes unlicensed solar; slightly cleaner than actual `ci`. Available from 2023-01-01; `kgup-v1` is all zeros before that |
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