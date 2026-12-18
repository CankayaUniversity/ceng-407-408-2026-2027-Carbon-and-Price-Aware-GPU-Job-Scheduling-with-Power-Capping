"""Monthly raw files (data/raw/<call>/YYYY-MM.parquet), the manifest, and which months to fetch."""

import hashlib
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from config import START, CALL_START, CALLS, COLUMNS, RAW_DIR, MANIFEST_PATH, REVISION_MONTHS

TZ = "Europe/Istanbul"
MANIFEST_COLUMNS = ["call", "month", "fetched_at", "rows", "expected_rows", "sha256"]
NO_RAW_DATA = ("There are no raw files in data/raw/. To use the data, read the committed "
               "data/processed/hourly.parquet. To rebuild it, run src/data_pipeline/update.py "
               "(needs EPİAŞ credentials in .env).")


def atomic_write(path, write):
    """Run write(tmp) on a temporary file next to `path`, then replace `path` with it.

    The replace is a single step, so a crash never leaves a half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


# --- which months to fetch --------------------------------------------------

def istanbul_today(now=None):
    """Today's date in Türkiye, whatever the computer's time zone."""
    return (now or pd.Timestamp.now(tz="UTC")).tz_convert(TZ).date()


def last_complete_month(today=None):
    """The month before the current one. The current month is never complete."""
    today = today or istanbul_today()
    return pd.Period(today, freq="M") - 1


def call_months(call, today=None):
    """All months a call should have, from its first month to the last complete month."""
    return list(pd.period_range(CALL_START.get(call, START), last_complete_month(today), freq="M"))


def expected_rows(month):
    """Hours in the month. Türkiye has had no daylight saving time since 2016."""
    return month.days_in_month * 24


def months_to_fetch(call, on_disk, today=None, full=False):
    """Months to download: missing or incomplete ones, plus the last REVISION_MONTHS.

    `on_disk` maps each month on disk to its number of rows. With full=True, every month.
    """
    wanted = call_months(call, today)
    if full:
        return wanted
    recent = set(wanted[-REVISION_MONTHS:])
    return [m for m in wanted if m in recent or on_disk.get(m, 0) < expected_rows(m)]


# --- monthly files ----------------------------------------------------------

def month_path(call, month):
    return RAW_DIR / call / f"{month}.parquet"


def disk_rows(call):
    """Number of rows of each month file on disk, by month."""
    return {pd.Period(p.stem, freq="M"): pq.ParquetFile(p).metadata.num_rows
            for p in (RAW_DIR / call).glob("*.parquet")}


def problem(call, month, df, old_rows):
    """Why `df` must not replace the month file on disk, or None if it is fine.

    `old_rows` is the number of rows of the file on disk (0 if there is none).
    """
    missing = [c for c in COLUMNS[call] if c not in df.columns]
    if missing:
        return f"missing columns {missing}"
    hours = pd.to_datetime(df["date"]).dt.tz_convert(TZ)
    if hours.duplicated().any():
        return "duplicate hours"
    if ((hours.dt.year != month.year) | (hours.dt.month != month.month)).any():
        return "hours outside the month"
    if len(df) < old_rows:
        return f"{len(df)} rows, fewer than the {old_rows} on disk"
    return None


def save_month(call, month, df, old_rows):
    """Save a downloaded month, unless it has a problem. Returns the problem, or None."""
    reason = problem(call, month, df, old_rows)
    if reason is None:
        atomic_write(month_path(call, month), lambda tmp: df.to_parquet(tmp, index=False))
    return reason


def load_call(call, end):
    """All month files of a call up to and including `end`, as one table."""
    paths = sorted(p for p in (RAW_DIR / call).glob("*.parquet")
                   if pd.Period(p.stem, freq="M") <= end)
    return pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)


# --- manifest ---------------------------------------------------------------

def data_sha256(df):
    """Hash of the values only, not of the file, so the same data keeps the same hash.

    Numbers are hashed as floats. The API returns a column as int64 when all its values in a
    month are whole numbers, and as float64 otherwise.
    """
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
               and not pd.api.types.is_bool_dtype(df[c])]
    values = df.astype({c: "float64" for c in numeric})
    return hashlib.sha256(values.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def scan_disk():
    """One manifest row per month file on disk. fetched_at is the time the file was written."""
    rows = []
    for call in CALLS:
        for path in (RAW_DIR / call).glob("*.parquet"):
            month = pd.Period(path.stem, freq="M")
            df = pd.read_parquet(path)
            written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            rows.append({"call": call, "month": month,
                         "fetched_at": written.isoformat(timespec="seconds"),
                         "rows": len(df), "expected_rows": expected_rows(month),
                         "sha256": data_sha256(df)})
    out = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    out["month"] = as_months(out["month"])
    return out.sort_values(["call", "month"]).reset_index(drop=True)


def as_months(values):
    """`values` as monthly Periods, the type every `month` column and key uses."""
    return pd.PeriodIndex(values, freq="M")


def read_manifest():
    if not MANIFEST_PATH.exists():
        manifest = pd.DataFrame(columns=MANIFEST_COLUMNS)
    else:
        manifest = pd.read_csv(MANIFEST_PATH, dtype={"month": str})
    manifest["month"] = as_months(manifest["month"])
    return manifest


def write_manifest():
    """Rebuild MANIFEST.csv from the files on disk.

    A month whose values did not change keeps its old fetched_at.
    """
    disk = scan_disk()
    key = ["call", "month", "sha256"]
    old = read_manifest()[key + ["fetched_at"]]
    out = disk.merge(old, on=key, how="left", suffixes=("", "_old"))
    out["fetched_at"] = out["fetched_at_old"].fillna(out["fetched_at"])
    out = out[MANIFEST_COLUMNS]
    atomic_write(MANIFEST_PATH, lambda tmp: out.to_csv(tmp, index=False, lineterminator="\n"))
    return out


# --- checks before the build ------------------------------------------------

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
