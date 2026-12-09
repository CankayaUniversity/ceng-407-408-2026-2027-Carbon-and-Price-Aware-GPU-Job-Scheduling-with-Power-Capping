"""One-off: split the old raw files (data/raw/<call>.parquet) into monthly files and write
MANIFEST.csv. Does not call the API. The old files are left in place; delete them after checking.

    python src/data_pipeline/migrate_raw.py
"""

import pandas as pd

import raw_store
from config import CALLS, CALL_START, START, RAW_DIR


def split_call(call):
    df = pd.read_parquet(RAW_DIR / f"{call}.parquet")
    local = pd.to_datetime(df["date"]).dt.tz_convert("Europe/Istanbul").dt.tz_localize(None)
    months = local.dt.to_period("M")
    first = pd.Period(CALL_START.get(call, START), freq="M")
    rows = []
    for month, part in df[months >= first].groupby(months[months >= first], sort=True):
        fetched_at = part["fetched_at"].iloc[0]
        rows.append(raw_store.write_month(call, month, part.reset_index(drop=True), fetched_at))
    dropped = (months < first).sum()
    print(f"{call}: {len(rows)} months ({rows[0]['month']} .. {rows[-1]['month']})"
          + (f", {dropped} rows before {first} dropped" if dropped else ""))
    return rows


def main():
    manifest = raw_store.read_manifest()
    for call in CALLS:
        manifest = raw_store.update_manifest(manifest, split_call(call))
    short = manifest[manifest["rows"] != manifest["expected_rows"]]
    if len(short):
        print("months with unexpected row counts:\n" + short.to_string(index=False))


if __name__ == "__main__":
    main()
