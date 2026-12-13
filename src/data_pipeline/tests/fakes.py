"""Fake EPİAŞ responses for the tests."""

import pandas as pd

from config import COLUMNS
from raw_store import TZ, expected_rows


def month_frame(call, month, rows=None, value=1.0):
    """A download of `call` for `month` with the first `rows` hours (all hours by default)."""
    month = pd.Period(month, freq="M")
    hours = pd.date_range(str(month.start_time), periods=expected_rows(month) if rows is None else rows,
                          freq="h", tz=TZ)
    df = pd.DataFrame({"date": [h.isoformat() for h in hours]})
    for col in COLUMNS[call][1:]:
        df[col] = value
    return df


class FakeEptr:
    """Returns a full month, unless `responses[(call, month)]` gives a table or an error."""

    def __init__(self, responses=None):
        self.responses = responses or {}
        self.calls = []

    def call(self, call, start_date, end_date):
        month = str(pd.Period(start_date, freq="M"))
        self.calls.append((call, month))
        response = self.responses.get((call, month))
        if isinstance(response, Exception):
            raise response
        return month_frame(call, month) if response is None else response
