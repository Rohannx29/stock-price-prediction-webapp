"""
Data acquisition layer.

Handles fetching OHLCV data from Yahoo Finance (via yfinance) and normalizing
its output into a consistent, flat-column, timezone-naive DataFrame.

This module is intentionally UI-agnostic (no Streamlit calls) so it can be
unit-tested and reused independently of the app.
"""
from __future__ import annotations

import pandas as pd
import yfinance as yf


def download_intraday(ticker: str, interval: str, period: str = "7d") -> pd.DataFrame:
    """Download raw intraday OHLCV data for a ticker.

    Returns the raw yfinance DataFrame as-is (columns may still be a
    MultiIndex). Raises whatever exception yfinance raises on failure.
    """
    return yf.download(ticker, period=period, interval=interval, progress=False)


def download_daily(ticker: str, start, end) -> pd.DataFrame:
    """Download raw daily OHLCV data for a ticker, treating `end` as
    INCLUSIVE of that date.

    yfinance's own `end` parameter is exclusive (confirmed directly from
    its source docstring: "Download end date string ... exclusive") --
    but the app's "End date" widget is a plain date picker with no
    indication of that, and most users would reasonably expect it to
    include the selected date. Rather than surface that library-specific
    exclusive convention to the user (or silently return one fewer day
    than the UI implies), this adds one day before calling yfinance so
    the app's own `end` parameter means what it looks like it means.
    """
    end_inclusive = pd.Timestamp(end) + pd.Timedelta(days=1)
    return yf.download(ticker, start=start, end=end_inclusive, progress=False)


def standardize_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Flatten yfinance's MultiIndex columns (if present) and normalize casing.

    Newer yfinance versions may return a MultiIndex (price type, ticker) for
    a single-ticker download; this collapses that down to simple column
    names like 'Open', 'High', 'Low', 'Close', 'Volume'.
    """
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df.columns = [c.capitalize() for c in df.columns]
    return df


def normalize_timezone(df: pd.DataFrame) -> pd.DataFrame:
    """Strip timezone information from a tz-aware DatetimeIndex, if present."""
    df = df.copy()
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    return df
