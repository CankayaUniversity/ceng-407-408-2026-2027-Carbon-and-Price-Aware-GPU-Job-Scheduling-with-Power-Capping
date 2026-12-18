"""Checks before the build: the manifest matches the files on disk, and no month is missing."""

import pandas as pd

from config import START, CALL_START, CALLS
from raw_store import expected_rows, read_manifest

NO_RAW_DATA = ("There are no raw files in data/raw/. To use the data, read the committed "
               "data/processed/hourly.parquet. To rebuild it, run src/data_pipeline/update.py "
               "(needs EPİAŞ credentials in .env).")


def check_manifest(disk):
    """Stop if MANIFEST.csv does not describe the files on disk (`disk` is from scan_disk)."""
    if disk.empty:
        raise SystemExit(NO_RAW_DATA)
    cols = ["call", "month", "rows", "sha256"]
    diff = disk[cols].merge(read_manifest()[cols], how="outer", indicator=True)
    diff = diff[diff["_merge"] != "both"].drop_duplicates(["call", "month"])
    if len(diff):
        months = ", ".join(diff["call"] + " " + diff["month"].astype(str))
        raise SystemExit(f"MANIFEST.csv does not match the files in data/raw/ for: {months}.\n"
                         "Run src/data_pipeline/update.py to fix it.")


def data_end(manifest):
    """Last month of the table: the newest month that is complete for every call.

    A month is complete when it has a row for every hour. This keeps late or partial
    ren-ul-gen months out of the table.
    """
    complete = manifest[manifest["rows"] == manifest["expected_rows"]]
    newest = complete.groupby("call")["month"].max()
    missing = set(CALLS) - set(newest.index)
    if missing:
        raise SystemExit(f"No complete month for {sorted(missing)}. "
                         "Run src/data_pipeline/update.py.")
    return newest[CALLS].min()


def check_gaps(manifest, end):
    """Stop if a month up to `end` is missing or incomplete, so the table never has a silent gap."""
    gaps, short = [], []
    for call in CALLS:
        rows = manifest.loc[manifest["call"] == call].set_index("month")["rows"]
        months = pd.period_range(CALL_START.get(call, START), end, freq="M")
        missing = [str(m) for m in months if m not in rows.index]
        if missing:
            gaps.append(f"  {call}: {', '.join(missing)}")
        partial = [f"{m} ({rows[m]}/{expected_rows(m)} rows)" for m in months
                   if m in rows.index and rows[m] < expected_rows(m)]
        if partial:
            short.append(f"  {call}: {', '.join(partial)}")
    problems = []
    if gaps:
        problems.append(f"Months missing up to {end}:\n" + "\n".join(gaps))
    if short:
        problems.append(f"Months incomplete up to {end}:\n" + "\n".join(short))
    if problems:
        raise SystemExit("\n".join(problems)
                         + "\nRun src/data_pipeline/update.py to fetch or re-fetch them.")
