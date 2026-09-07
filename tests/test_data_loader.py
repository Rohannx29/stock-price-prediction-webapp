import pandas as pd
import pytest
from unittest.mock import patch

from src.data_loader import (
    download_daily,
    download_intraday,
    normalize_timezone,
    standardize_columns,
)


# ---------------- standardize_columns ----------------

def test_standardize_columns_capitalizes_lowercase_names():
    df = pd.DataFrame({"open": [1], "high": [2], "low": [3], "close": [4], "volume": [5]})
    out = standardize_columns(df)
    assert list(out.columns) == ["Open", "High", "Low", "Close", "Volume"]


def test_standardize_columns_leaves_already_capitalized_names_unchanged():
    df = pd.DataFrame({"Open": [1], "Close": [4]})
    out = standardize_columns(df)
    assert list(out.columns) == ["Open", "Close"]


def test_standardize_columns_flattens_multiindex():
    # Simulates the yfinance MultiIndex format: (price_type, ticker)
    columns = pd.MultiIndex.from_tuples(
        [("Open", "AAPL"), ("Close", "AAPL"), ("Volume", "AAPL")]
    )
    df = pd.DataFrame([[1, 2, 3]], columns=columns)
    out = standardize_columns(df)
    assert not isinstance(out.columns, pd.MultiIndex)
    assert list(out.columns) == ["Open", "Close", "Volume"]


def test_standardize_columns_does_not_mutate_input():
    df = pd.DataFrame({"open": [1]})
    original_columns = list(df.columns)
    standardize_columns(df)
    assert list(df.columns) == original_columns  # input untouched


# ---------------- normalize_timezone ----------------

def test_normalize_timezone_strips_tz_aware_index():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="America/New_York")
    df = pd.DataFrame({"Close": [1, 2, 3]}, index=idx)
    out = normalize_timezone(df)
    assert out.index.tz is None


def test_normalize_timezone_noop_on_naive_index():
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    df = pd.DataFrame({"Close": [1, 2, 3]}, index=idx)
    out = normalize_timezone(df)
    assert out.index.tz is None
    pd.testing.assert_index_equal(out.index, idx)


def test_normalize_timezone_does_not_mutate_input():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    df = pd.DataFrame({"Close": [1, 2, 3]}, index=idx)
    normalize_timezone(df)
    assert df.index.tz is not None  # input untouched


# ---------------- download_intraday / download_daily (mocked) ----------------

def test_download_intraday_calls_yfinance_with_expected_arguments():
    fake_df = pd.DataFrame({"Close": [1, 2]})
    with patch("src.data_loader.yf.download", return_value=fake_df) as mock_download:
        result = download_intraday("AAPL", "5m", period="7d")
        mock_download.assert_called_once_with("AAPL", period="7d", interval="5m", progress=False)
        pd.testing.assert_frame_equal(result, fake_df)


def test_download_intraday_default_period_is_7d():
    fake_df = pd.DataFrame({"Close": [1]})
    with patch("src.data_loader.yf.download", return_value=fake_df) as mock_download:
        download_intraday("AAPL", "1m")
        _, kwargs = mock_download.call_args
        assert kwargs["period"] == "7d"


def test_download_daily_calls_yfinance_with_expected_arguments():
    fake_df = pd.DataFrame({"Close": [1, 2]})
    start, end = "2020-01-01", "2024-01-01"
    with patch("src.data_loader.yf.download", return_value=fake_df) as mock_download:
        result = download_daily("AAPL", start, end)
        # yfinance's own `end` is exclusive; download_daily adds one day so
        # the app's "End date" behaves inclusively, matching what a user
        # would expect from a plain date picker labeled "End date".
        mock_download.assert_called_once_with("AAPL", start=start, end=pd.Timestamp("2024-01-02"), progress=False)
        pd.testing.assert_frame_equal(result, fake_df)


def test_download_daily_end_date_is_inclusive_of_the_requested_day():
    """Direct regression test for the Phase-7 fix: yfinance's own end
    parameter is exclusive (confirmed via its source docstring), so a
    naive pass-through would silently drop the user's selected end date's
    data. download_daily must add one day before calling yfinance."""
    fake_df = pd.DataFrame({"Close": [1]})
    with patch("src.data_loader.yf.download", return_value=fake_df) as mock_download:
        download_daily("AAPL", "2020-01-01", "2020-06-15")
        _, kwargs = mock_download.call_args
        assert kwargs["end"] == pd.Timestamp("2020-06-16")  # one day later than requested


def test_download_intraday_propagates_exceptions():
    with patch("src.data_loader.yf.download", side_effect=RuntimeError("network error")):
        with pytest.raises(RuntimeError, match="network error"):
            download_intraday("AAPL", "5m")
