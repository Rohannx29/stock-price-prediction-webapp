"""
Feature ablation study.

The production feature set (src/indicators.py) grew incrementally over
several rounds of development — Moving Averages, then RSI, then MACD and
Bollinger Bands, then Return. Each addition was individually justified as
a reasonable, standard technical indicator, but "reasonable in principle"
isn't the same as "actually improves out-of-sample performance for this
model on this data," and the two were never directly tested against each
other. This module does that: it evaluates cumulative feature groups on
the SAME train/test split and model selection, so any RMSE difference
between groups is attributable to the added features, not to a different
split or a different model type.

Groups are cumulative (each includes everything before it) because that's
the practically relevant question for this app: "given what's already
included, does adding this next group help further?" — not "how does this
group perform in total isolation," which isn't how the app would ever
actually use it.

This also tests a small set of CANDIDATE features not currently part of
the production pipeline (lagged returns, high-low range, open-close
return, volume z-score) — commonly-cited, cheap-to-compute signals — to
see whether they'd be worth adding. Finding that they don't help is a
valid, useful result on its own; this module doesn't assume the answer
before running it.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .evaluation import regression_metrics
from .models import ensemble_predict_reg, train_regressors

CANDIDATE_FEATURE_COLUMNS = ["Lag1_Return", "Lag2_Return", "Lag3_Return", "HL_Range", "OC_Return", "Volume_Zscore"]


def compute_candidate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute a handful of candidate features not currently part of the
    production pipeline, for ablation testing only:

    - Lag1/2/3_Return: Return lagged by 1/2/3 periods (short-term momentum
      beyond the single most-recent return already in the production set)
    - HL_Range: (High - Low) / Close, a simple scale-independent volatility proxy
    - OC_Return: (Close - Open) / Open, the intraday move
    - Volume_Zscore: how unusual today's volume is relative to its own
      recent (20-period) history
    """
    df = df.copy()
    if "Return" not in df.columns:
        df["Return"] = df["Close"].pct_change().fillna(0)
    df["Lag1_Return"] = df["Return"].shift(1).fillna(0)
    df["Lag2_Return"] = df["Return"].shift(2).fillna(0)
    df["Lag3_Return"] = df["Return"].shift(3).fillna(0)
    df["HL_Range"] = (df["High"] - df["Low"]) / df["Close"]
    df["OC_Return"] = (df["Close"] - df["Open"]) / df["Open"]
    vol_mean = df["Volume"].rolling(20).mean()
    vol_std = df["Volume"].rolling(20).std()
    df["Volume_Zscore"] = ((df["Volume"] - vol_mean) / vol_std.replace(0, np.nan)).fillna(0)
    return df


def build_cumulative_groups(df: pd.DataFrame) -> list:
    """Build the list of (group_name, feature_columns) pairs, cumulative,
    in the order features were historically added to the app. Groups whose
    columns aren't present in `df` are skipped (e.g. if RSI/MACD/Bollinger
    were ever made optional in the future) rather than raising.
    """
    ma_cols = sorted([c for c in df.columns if re.fullmatch(r"MA\d+", c)], key=lambda c: int(c[2:]))

    groups = []
    cumulative = [c for c in ["Open", "High", "Low", "Volume"] if c in df.columns]
    groups.append(("OHLCV only", list(cumulative)))

    if ma_cols:
        cumulative = cumulative + ma_cols
        groups.append(("+ Moving Averages", list(cumulative)))

    if "RSI" in df.columns:
        cumulative = cumulative + ["RSI"]
        groups.append(("+ RSI", list(cumulative)))

    macd_cols = [c for c in ["MACD", "MACD_Signal", "MACD_Hist"] if c in df.columns]
    if macd_cols:
        cumulative = cumulative + macd_cols
        groups.append(("+ MACD", list(cumulative)))

    bb_cols = [c for c in ["BB_Upper", "BB_Lower", "BB_PctB"] if c in df.columns]
    if bb_cols:
        cumulative = cumulative + bb_cols
        groups.append(("+ Bollinger Bands", list(cumulative)))

    if "Return" in df.columns:
        cumulative = cumulative + ["Return"]
        groups.append(("+ Return", list(cumulative)))

    cumulative = cumulative + CANDIDATE_FEATURE_COLUMNS
    groups.append(("+ Candidate lag/volatility features (not in production)", list(cumulative)))

    return groups


def run_ablation_study(
    df: pd.DataFrame,
    X_train_index: pd.Index,
    X_test_index: pd.Index,
    y_price_train: pd.Series,
    y_price_test: pd.Series,
    regressor_selection: str,
) -> list:
    """Evaluate cumulative feature groups on the SAME train/test split
    (given as index objects, so this reuses exactly the split the rest of
    the app already computed — no new leakage-relevant decision is made
    here), training a fresh regressor for each group.

    Returns a list of {"group", "n_features", "rmse", "mape"} dicts, one
    per cumulative group, in the order features were added.
    """
    df_ext = compute_candidate_features(df)
    groups = build_cumulative_groups(df)

    results = []
    for name, feature_cols in groups:
        X_train_g = df_ext.loc[X_train_index, feature_cols]
        X_test_g = df_ext.loc[X_test_index, feature_cols]
        models = train_regressors(X_train_g, y_price_train, regressor_selection)
        preds = ensemble_predict_reg(models, X_test_g)
        metrics = regression_metrics(y_price_test, preds)
        results.append({"group": name, "n_features": len(feature_cols), "rmse": metrics["rmse"], "mape": metrics["mape"]})

    return results
