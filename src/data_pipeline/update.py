"""Download new and recent months from EPİAŞ, then rebuild hourly.parquet.

    python src/data_pipeline/update.py              # missing, incomplete and last 3 months
    python src/data_pipeline/update.py --full       # every month
    python src/data_pipeline/update.py --no-build   # download only
"""

import argparse
import re
import sys
import time

import urllib3

import build_dataset
import raw_store
from config import CALLS, REQUEST_DELAY_S, RATE_LIMIT_WAIT_S, MAX_ATTEMPTS

TRANSIENT_ERRORS = (TimeoutError, ConnectionError, urllib3.exceptions.HTTPError)


def retry_wait(exc, attempt):
    """Seconds to wait before trying again, or None if trying again will not help."""
    # eptr2 (1.4.0) raises a plain Exception with the HTTP status only in its message
    # ("Request failed with status code: 429\n..."). If eptr2 changes that text, no
    # status is found and only TRANSIENT_ERRORS are retried.
    status = re.search(r"status code: (\d{3})", str(exc))
    if status and status.group(1) == "429":   # too many requests
        return RATE_LIMIT_WAIT_S
    if (status and status.group(1).startswith("5")) or isinstance(exc, TRANSIENT_ERRORS):
        return 5 * 2 ** (attempt - 1)
    return None


def call_with_retry(eptr, call, start, end):
    """Call the API. Retry on rate limits, server errors and timeouts."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            df = eptr.call(call, start_date=start, end_date=end)
            time.sleep(REQUEST_DELAY_S)
            return df
        except Exception as e:
            wait = retry_wait(e, attempt)
            if wait is None or attempt == MAX_ATTEMPTS:
                raise
            print(f"  {call} {start}: {type(e).__name__}, retry {attempt} in {wait} s")
            time.sleep(wait)


def fetch_month(eptr, call, month, old_rows):
    """Download one month and save it. Returns why it was not saved, or None."""
    df = call_with_retry(eptr, call, month.start_time.strftime("%Y-%m-%d"),
                         month.end_time.strftime("%Y-%m-%d"))
    if df is None or len(df) == 0:
        return "0 rows (not published yet?)"
    reason = raw_store.save_month(call, month, df, old_rows)
    if reason is None:
        expected = raw_store.expected_rows(month)
        note = "" if len(df) == expected else f" of {expected} (incomplete)"
        print(f"  {call} {month}: {len(df)} rows{note}")
    return reason


def update(eptr, full=False, today=None):
    """Download the selected months of every call, then rebuild MANIFEST.csv from disk.

    Returns the months that failed and the months that were not saved.
    """
    failed, not_saved = [], []
    for call in CALLS:
        on_disk = raw_store.disk_rows(call)
        months = raw_store.months_to_fetch(call, on_disk, today, full)
        print(f"{call}: {len(months)} months" if months else f"{call}: up to date")
        for month in months:
            try:
                reason = fetch_month(eptr, call, month, on_disk.get(month, 0))
            except Exception as e:
                print(f"  ERROR {call} {month}: {e}")
                failed.append(f"{call} {month}")
                continue
            if reason:
                print(f"  NOT SAVED {call} {month}: {reason}")
                not_saved.append(f"{call} {month}: {reason}")
    raw_store.write_manifest()
    return failed, not_saved


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--full", action="store_true", help="download every month")
    parser.add_argument("--no-build", action="store_true", help="do not rebuild hourly.parquet")
    args = parser.parse_args()

    from eptr2 import EPTR2
    eptr = EPTR2(use_dotenv=True, recycle_tgt=True)

    failed, not_saved = update(eptr, full=args.full)
    if not_saved:
        print(f"\nNot saved ({len(not_saved)}). Files on disk are unchanged:\n  "
              + "\n  ".join(not_saved))
    if failed:
        print(f"\nFailed ({len(failed)}), run update.py again: {', '.join(failed)}")
    if not args.no_build:
        print()
        build_dataset.main()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
