import numpy as np
import pandas as pd
import pytest

from src.lookup import nearest_row_at_or_before


def _synthetic_df(n=10, start="2024-01-01"):
    dates = pd.bdate_range(start, periods=n)
    return pd.DataFrame({"Close": np.arange(n, dtype=float)}, index=dates)


def test_exact_match_returns_that_row():
    df = _synthetic_df()
    target = df.index[3]
    row, out_of_range = nearest_row_at_or_before(df, target)
    assert not out_of_range
    assert row.index[0] == target
    assert row["Close"].iloc[0] == 3.0


def test_between_two_rows_returns_the_earlier_one():
    df = _synthetic_df()
    target = df.index[3] + pd.Timedelta(hours=1)  # just after row 3, before row 4
    row, out_of_range = nearest_row_at_or_before(df, target)
    assert not out_of_range
    assert row.index[0] == df.index[3]


def test_target_after_all_data_returns_last_row():
    df = _synthetic_df()
    target = df.index[-1] + pd.Timedelta(days=30)
    row, out_of_range = nearest_row_at_or_before(df, target)
    assert not out_of_range
    assert row.index[0] == df.index[-1]


def test_target_before_all_data_falls_back_to_earliest_not_latest():
    """This is the specific bug fix: a target date earlier than every row
    must fall back to the EARLIEST row, not the most recent one."""
    df = _synthetic_df()
    target = df.index[0] - pd.Timedelta(days=30)
    row, out_of_range = nearest_row_at_or_before(df, target)
    assert out_of_range is True
    assert row.index[0] == df.index[0]
    assert row["Close"].iloc[0] == 0.0  # the earliest value, not the latest


def test_normalized_index_used_when_provided():
    dates = pd.date_range("2024-01-01 09:30", periods=5, freq="h")
    df = pd.DataFrame({"Close": np.arange(5, dtype=float)}, index=dates)
    normalized = df.index.normalize()
    target = pd.Timestamp("2024-01-01")  # midnight, before any intraday bar that day
    row, out_of_range = nearest_row_at_or_before(df, target, normalized_index=normalized)
    # All bars normalize to 2024-01-01, so this should match against that
    # day, not treat every bar as "after" the plain date.
    assert not out_of_range
    assert row.index[0] == dates[-1]  # last bar of that (only) matching day
