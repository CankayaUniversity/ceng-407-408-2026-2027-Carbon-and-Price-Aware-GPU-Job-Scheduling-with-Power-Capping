"""Monthly raw files (data/raw/<call>/YYYY-MM.parquet), the manifest, and month selection."""

import hashlib
from datetime import date

import pandas as pd

from config import START, CALL_START, CALLS, RAW_DIR, MANIFEST_PATH, REVISION_MONTHS

MANIFEST_COLUMNS = ["call", "month", "fetched_at", "rows", "expected_rows", "sha256"]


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
    assert not missing, f"no raw data for {sorted(missing)}"
    return pd.Period(newest[CALLS].min(), freq="M")


# --- files and manifest -----------------------------------------------------

def month_path(call, month):
    return RAW_DIR / call / f"{month}.parquet"


def existing_months(call):
    return {pd.Period(p.stem, freq="M") for p in (RAW_DIR / call).glob("*.parquet")}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_month(call, month, df, fetched_at):
    """Write one month atomically and return its manifest row."""
    path = month_path(call, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return {"call": call, "month": str(month), "fetched_at": fetched_at, "rows": len(df),
            "expected_rows": expected_rows(month), "sha256": sha256(path)}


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
    out.to_csv(MANIFEST_PATH, index=False, lineterminator="\n")
    return out


def load_call(call, end):
    """Concatenate a call's monthly files up to and including `end`."""
    paths = sorted(p for p in (RAW_DIR / call).glob("*.parquet")
                   if pd.Period(p.stem, freq="M") <= end)
    assert paths, f"no monthly files for {call} in {RAW_DIR / call}"
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
