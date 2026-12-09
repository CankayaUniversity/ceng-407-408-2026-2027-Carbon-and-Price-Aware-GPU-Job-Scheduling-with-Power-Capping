"""Monthly raw files (data/raw/<call>/YYYY-MM.parquet), the manifest, and month selection."""

import hashlib
from datetime import date

import pandas as pd
import pyarrow.parquet as pq

from config import START, CALL_START, CALLS, RAW_DIR, MANIFEST_PATH, REVISION_MONTHS

MANIFEST_COLUMNS = ["call", "month", "fetched_at", "rows", "expected_rows", "sha256"]
NO_RAW_DATA = ("No raw files in data/raw/. To use the data, read the committed "
               "data/processed/hourly.parquet; to rebuild or update it, run "
               "src/data_pipeline/update.py (needs EPİAŞ credentials in .env).")


# --- month selection --------------------------------------------------------

def last_complete_month(today=None):
    """The month before the current one; the current month is never complete."""
    today = today or date.today()
    return pd.Period(today, freq="M") - 1


def call_months(call, today=None):
    """All months that should exist for a call, from its first month to the last complete month."""
    return list(pd.period_range(CALL_START.get(call, START), last_complete_month(today), freq="M"))


def months_to_fetch(call, existing, today=None, full=False):
    """Months to download: missing ones plus the last REVISION_MONTHS (or all of them with full=True).

    ren-ul-gen is published 1-2 months late and values can be revised, so recent months are
    always fetched again. A month that came back empty has no file, so it counts as missing.
    """
    wanted = call_months(call, today)
    if full:
        return wanted
    recent = set(wanted[-REVISION_MONTHS:])
    return [m for m in wanted if m not in existing or m in recent]


def expected_rows(month):
    """Hours in the month (Türkiye has no DST since 2016)."""
    return month.days_in_month * 24


def data_end(manifest):
    """Last month of the dataset: the newest month that every call has data for.

    This makes END follow the slowest call (ren-ul-gen), so the table does not end in
    hours without carbon intensity.
    """
    has_data = manifest[manifest["rows"] > 0]
    newest = has_data.groupby("call")["month"].max()
    missing = set(CALLS) - set(newest.index)
    if missing:
        raise SystemExit(f"MANIFEST.csv has no months for {sorted(missing)}. {NO_RAW_DATA}")
    return pd.Period(newest[CALLS].min(), freq="M")


def check_complete(manifest, end):
    """Stop if a month up to `end` is missing from the manifest or from disk (no silent gaps)."""
    if not any(existing_months(call) for call in CALLS):
        raise SystemExit(NO_RAW_DATA)
    gaps = []
    for call in CALLS:
        listed = set(pd.PeriodIndex(manifest.loc[manifest["call"] == call, "month"], freq="M"))
        on_disk = existing_months(call)
        months = pd.period_range(CALL_START.get(call, START), end, freq="M")
        missing = [str(m) for m in months if m not in listed or m not in on_disk]
        if missing:
            gaps.append(f"  {call}: {', '.join(missing)}")
    if gaps:
        raise SystemExit(f"Raw months missing inside the table range (up to {end}):\n"
                         + "\n".join(gaps) + "\nRun src/data_pipeline/update.py to fetch them.")


# --- files and manifest -----------------------------------------------------

def month_path(call, month):
    return RAW_DIR / call / f"{month}.parquet"


def existing_months(call):
    return {pd.Period(p.stem, freq="M") for p in (RAW_DIR / call).glob("*.parquet")}


def existing_rows(call, month):
    """Rows in the month's file on disk, 0 if there is none."""
    path = month_path(call, month)
    return pq.ParquetFile(path).metadata.num_rows if path.exists() else 0


def data_sha256(df):
    """Hash of the values only (not of the Parquet file), so unchanged data keeps its hash.

    Numbers are hashed as floats: the API returns int64 for a month whose column is all whole
    numbers and float64 otherwise, with the same values.
    """
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
               and not pd.api.types.is_bool_dtype(df[c])]
    values = df.astype({c: "float64" for c in numeric})
    return hashlib.sha256(values.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def write_month(call, month, df, fetched_at):
    """Write one month atomically and return its manifest row. fetched_at goes only in the manifest."""
    path = month_path(call, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return {"call": call, "month": str(month), "fetched_at": fetched_at, "rows": len(df),
            "expected_rows": expected_rows(month), "sha256": data_sha256(df)}


def save_month(call, month, df, fetched_at):
    """Like write_month, but keep the existing file (and return None) if `df` has fewer rows."""
    if len(df) < existing_rows(call, month):
        return None
    return write_month(call, month, df, fetched_at)


def read_manifest():
    if not MANIFEST_PATH.exists():
        return pd.DataFrame(columns=MANIFEST_COLUMNS)
    return pd.read_csv(MANIFEST_PATH, dtype={"month": str})


def update_manifest(manifest, rows):
    """Replace or add manifest rows (keyed by call and month) and save the manifest sorted."""
    new = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    keep = ~manifest.set_index(["call", "month"]).index.isin(new.set_index(["call", "month"]).index)
    out = pd.concat([manifest[keep], new], ignore_index=True)
    out = out.sort_values(["call", "month"]).reset_index(drop=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    out.to_csv(tmp, index=False, lineterminator="\n")
    tmp.replace(MANIFEST_PATH)
    return out


def load_call(call, end):
    """Concatenate a call's monthly files up to and including `end`."""
    paths = sorted(p for p in (RAW_DIR / call).glob("*.parquet")
                   if pd.Period(p.stem, freq="M") <= end)
    assert paths, f"no monthly files for {call} in {RAW_DIR / call}"
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
