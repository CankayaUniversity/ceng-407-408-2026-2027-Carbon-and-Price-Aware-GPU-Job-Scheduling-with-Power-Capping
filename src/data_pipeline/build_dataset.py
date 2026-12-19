"""
Build the hourly price + carbon table from the raw EPİAŞ files.
Method: see notebooks/EPIAS_eda.ipynb and notebooks/planned_ci_eda.ipynb.
"""

import pandas as pd

import checks
import raw_store
from config import HOURLY_PATH, EMISSION_FACTORS, KGUP_TO_RTGEN

RT_GEN_META = {"date", "hour", "total", "importExport"}
REPORT_COLUMNS = ["ptf_try", "gen_licensed_mwh", "gen_unlicensed_mwh", "ci", "ci_planned"]


def load(name, end):
    """Read a call's month files up to `end`, indexed by the start of each hour (Istanbul time)."""
    df = raw_store.load_call(name, end)
    df["timestamp"] = pd.to_datetime(df["date"]).dt.tz_convert("Europe/Istanbul")
    dupes = df["timestamp"].duplicated().sum()
    assert dupes == 0, f"{name}: {dupes} duplicate timestamps"
    return df.set_index("timestamp")


def check_emission_factors(gen):
    """Every generation column must have an emission factor, and every factor a column."""
    sources = set(gen.columns) - RT_GEN_META
    assert sources == set(EMISSION_FACTORS), sources ^ set(EMISSION_FACTORS)


def align_hourly(gen, *others):
    """Put all tables on one hourly index over the rt-gen period. Missing hours become NaN."""
    index = pd.date_range(gen.index.min(), gen.index.max(), freq="h", name="timestamp")
    return index, [df.reindex(index) for df in (gen, *others)]


def compute_generation(gen, ul):
    """Return licensed generation, unlicensed generation and emissions (tCO2) per hour."""
    src = gen[list(EMISSION_FACTORS)]
    # One empty source makes the hour NaN instead of summing it as 0.
    emission_t = (src * pd.Series(EMISSION_FACTORS)).sum(axis=1, min_count=src.shape[1])
    gen_licensed = src.sum(axis=1, min_count=src.shape[1])
    gen_unlicensed = ul["toplam"]
    return gen_licensed, gen_unlicensed, emission_t


def compute_planned_ci(kgup):
    """Planned carbon intensity from kgup-v1, over the sources it shares with rt-gen."""
    src = kgup.rename(columns=KGUP_TO_RTGEN)[list(KGUP_TO_RTGEN.values())]
    # One empty source makes the hour NaN instead of summing it as 0.
    emission_t = (src * pd.Series(EMISSION_FACTORS)[src.columns]).sum(axis=1, min_count=src.shape[1])
    return emission_t / src.sum(axis=1, min_count=src.shape[1])


def build_hourly(ptf, gen, ul, ci_planned, index):
    """Combine price and carbon intensity into one hourly table."""
    gen_licensed, gen_unlicensed, emission_t = compute_generation(gen, ul)
    return pd.DataFrame({
        "ptf_try": ptf["price"],
        "ptf_eur": ptf["priceEur"],
        "gen_licensed_mwh": gen_licensed,
        "gen_unlicensed_mwh": gen_unlicensed,
        "ci": emission_t / (gen_licensed + gen_unlicensed),   # NaN if ren-ul-gen missing
        "ci_licensed_only": emission_t / gen_licensed,
        "ci_planned": ci_planned,                             # NaN if kgup-v1 missing
        "unlicensed_available": gen_unlicensed.notna(),
    }, index=index)


def save(hourly):
    raw_store.atomic_write(HOURLY_PATH, hourly.to_parquet)


def report(hourly, gen):
    print(f"period: {hourly.index.min()} -> {hourly.index.max()}  ({len(hourly)} hours)")
    for col in REPORT_COLUMNS:
        missing = hourly[col].isna().sum()
        print(f"{col:<20} missing {missing:>5} hours")
    print(f"ci available for {hourly['ci'].notna().mean():.2%} of hours (target > 95%)")
    print(f"ci_planned available for {hourly['ci_planned'].notna().mean():.2%} of hours")

    # Ulutaş and Kurt report up to 23 MWh/h difference in `total`.
    mismatch = (gen["total"] - hourly["gen_licensed_mwh"] - gen["importExport"]).abs().max()
    print(f"max |total - sources - importExport| = {mismatch:.2f} MWh")


def main():
    disk = raw_store.scan_disk()
    checks.check_manifest(disk)
    end = checks.data_end(disk)
    checks.check_gaps(disk, end)
    print(f"dataset end: {end} (newest month complete for every call)")
    ptf, gen, ul = load("ptf", end), load("rt-gen", end), load("ren-ul-gen", end)
    kgup = load("kgup-v1", end)
    check_emission_factors(gen)
    # Computed before align_hourly adds empty rows: summing after that changes the
    # last digit of some values.
    ci_planned = compute_planned_ci(kgup)

    index, (gen, ptf, ul, ci_planned) = align_hourly(gen, ptf, ul, ci_planned)
    hourly = build_hourly(ptf, gen, ul, ci_planned, index)

    save(hourly)
    report(hourly, gen)


if __name__ == "__main__":
    main()
