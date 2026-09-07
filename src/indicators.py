"""
Technical indicators and feature engineering.

Pure functions operating on OHLCV DataFrames. No Streamlit or I/O
dependencies, so these are directly unit-testable.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Compute the Relative Strength Index (RSI) for a price series."""
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -1 * delta.clip(upper=0)
    roll_up = up.rolling(period).mean()
    roll_down = down.rolling(period).mean()
    rs = roll_up / roll_down
    rsi_val = 100 - (100 / (1 + rs.replace([np.inf, -np.inf], np.nan).fillna(0.0001)))
    return rsi_val


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """Compute MACD line and signal line (standard 12/26/9 periods).

    Uses exponential moving averages, so — unlike the rolling-window
    indicators below — this doesn't introduce a NaN prefix; the recursive
    EWM formula produces a value from the first row.
    """
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return macd_line, signal_line


def bollinger_bands(series: pd.Series, window: int = 20, num_std: float = 2.0):
    """Compute Bollinger Bands (middle, upper, lower) for a price series."""
    middle = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return middle, upper, lower


def make_features(df: pd.DataFrame, ma_windows: list) -> pd.DataFrame:
    """Compute Return, Moving Averages, RSI, MACD, and Bollinger Bands
    based on the 'Close' price.

    MACD and Bollinger Bands are always computed (like RSI), rather than
    being user-toggleable like the MA windows, to keep the sidebar simple.
    Bollinger's 20-period rolling window means at least 20 rows will be
    dropped as NaN downstream if the user's chosen MA windows are all
    shorter than that — the same kind of lookback constraint RSI(14)
    already imposes.
    """
    df = df.copy()
    df["Return"] = df["Close"].pct_change().fillna(0)
    for w in ma_windows:
        df[f"MA{w}"] = df["Close"].rolling(window=w).mean()
    df["RSI"] = rsi(df["Close"], 14)

    macd_line, signal_line = macd(df["Close"])
    df["MACD"] = macd_line
    df["MACD_Signal"] = signal_line
    df["MACD_Hist"] = macd_line - signal_line

    _, bb_upper, bb_lower = bollinger_bands(df["Close"])
    df["BB_Upper"] = bb_upper
    df["BB_Lower"] = bb_lower
    # %B: where Close sits within the bands (0 = at lower band, 1 = at
    # upper band). Normalizing this way gives the model a scale-independent
    # signal rather than raw price-level band values.
    band_width = (bb_upper - bb_lower).replace(0, np.nan)
    df["BB_PctB"] = ((df["Close"] - bb_lower) / band_width).fillna(0.5)

    return df


def choose_features(df: pd.DataFrame) -> list:
    """Select the feature columns to be used for model training.

    Uses an exact "MA<number>" pattern (e.g. MA5, MA20) to detect moving-
    average columns, NOT a loose startswith("MA") check — that loose check
    would also match "MACD", "MACD_Signal", and "MACD_Hist" once those
    columns exist, which is a real bug this fixes rather than a
    hypothetical one.
    """
    base = ["Open", "High", "Low", "Volume"]
    feats = [c for c in base if c in df.columns]

    ma_cols = [c for c in df.columns if re.fullmatch(r"MA\d+", c)]
    feats += sorted(ma_cols, key=lambda c: int(c[2:]))

    for extra in ["RSI", "Return", "MACD", "MACD_Signal", "MACD_Hist", "BB_Upper", "BB_Lower", "BB_PctB"]:
        if extra in df.columns and extra not in feats:
            feats.append(extra)

    if not feats:
        feats = ["Close"]
    return list(dict.fromkeys(feats))
