"""Fetch new and recently revised months from EPİAŞ, then rebuild hourly.parquet.

    python src/data_pipeline/update.py            # missing months + last REVISION_MONTHS
    python src/data_pipeline/update.py --full     # every month again
"""

import argparse
import re
import sys
import time
from datetime import datetime, timezone

import urllib3

import build_dataset
import raw_store
from config import CALLS, REQUEST_DELAY_S, RATE_LIMIT_WAIT_S, MAX_ATTEMPTS

TRANSIENT_ERRORS = (TimeoutError, ConnectionError, urllib3.exceptions.HTTPError)


def retry_wait(exc, attempt):
    """Seconds to wait before retrying, or None if the error is not transient."""
    status = re.search(r"status code: (\d{3})", str(exc))
    if status and status.group(1) == "429":
        return RATE_LIMIT_WAIT_S
    if (status and status.group(1).startswith("5")) or isinstance(exc, TRANSIENT_ERRORS):
        return 5 * 2 ** (attempt - 1)
    return None


def call_with_retry(eptr, call, start, end):
    """EPİAŞ limits requests per minute (HTTP 429) and sometimes fails with 5xx or timeouts."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            df = eptr.call(call, start_date=start, end_date=end)
            time.sleep(REQUEST_DELAY_S)
            return df
        except Exception as e:
            wait = retry_wait(e, attempt)
            if wait is None or attempt == MAX_ATTEMPTS:
                raise
            print(f"  {call} {start}: {type(e).__name__}, retry {attempt} in {wait} s ...")
            time.sleep(wait)


def fetch_month(eptr, call, month, kept):
    """Fetch one month and save it. Returns a manifest row, or None if nothing was saved."""
    df = call_with_retry(eptr, call, month.start_time.strftime("%Y-%m-%d"),
                         month.end_time.strftime("%Y-%m-%d"))
    expected = raw_store.expected_rows(month)
    if df is None or len(df) == 0:
        print(f"  WARNING {call} {month}: 0 rows, not saved (not published yet?)")
        return None
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    row = raw_store.save_month(call, month, df, fetched_at)
    if row is None:
        old = raw_store.existing_rows(call, month)
        print(f"  WARNING {call} {month}: {len(df)} rows, fewer than the {old} on disk; kept the old file")
        kept.append(f"{call} {month} ({len(df)} < {old} rows)")
        return None
    note = "" if len(df) == expected else f"  WARNING expected {expected}"
    print(f"  {call} {month}: {len(df)} rows{note}")
    return row


def update(eptr, full=False):
    """Fetch the selected months for every call. A failed month is reported and skipped.

    Returns the failed months and the months whose shorter download was not saved.
    """
    manifest = raw_store.read_manifest()
    failed, kept = [], []
    for call in CALLS:
        months = raw_store.months_to_fetch(call, raw_store.existing_months(call), full=full)
        print(f"{call}: {len(months)} months ({months[0]} .. {months[-1]})" if months
              else f"{call}: up to date")
        for month in months:
            try:
                row = fetch_month(eptr, call, month, kept)
            except Exception as e:
                print(f"  ERROR {call} {month}: {e}")
                failed.append(f"{call} {month}")
                continue
            if row:
                # saved per month, so the manifest always matches the files on disk
                manifest = raw_store.update_manifest(manifest, [row])
    return failed, kept


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="fetch every month again")
    parser.add_argument("--no-build", action="store_true", help="do not rebuild hourly.parquet")
    args = parser.parse_args()

    from eptr2 import EPTR2
    eptr = EPTR2(use_dotenv=True, recycle_tgt=True)

    failed, kept = update(eptr, full=args.full)
    if not args.no_build:
        print()
        build_dataset.main()
    if kept:
        print(f"\n{len(kept)} months came back shorter; old files kept: {', '.join(kept)}")
    if failed:
        print(f"\n{len(failed)} months failed (run update again): {', '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
