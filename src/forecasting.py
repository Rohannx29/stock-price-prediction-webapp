"""
Recursive multi-day forecasting for Swing/Positional trading.

This module is UI-agnostic: it returns a structured result (including any
warning message) rather than calling st.warning() directly, so it can be
tested and reused independently of Streamlit. The caller (app.py) is
responsible for deciding how to surface that warning to the user.

Date advancement uses the next NYSE *trading* day (see
src/calendar_utils.py) rather than a raw calendar day, so multi-day
forecasts no longer include synthetic weekend or market-holiday "bars" in
the recursive indicator recalculation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .calendar_utils import next_trading_day
from .indicators import make_features
from .models import ensemble_predict_clf, ensemble_predict_reg


def iterative_forecast_daily(
    df_full: pd.DataFrame,
    ma_windows: list,
    days_ahead: int,
    reg_models: list,
    clf_models: list,
    scaler,
    features: list,
):
    """Recursively forecast `days_ahead` future daily bars.

    Each step predicts the next Close, synthesizes a full OHLCV row from it,
    appends it to the working DataFrame, and recomputes technical indicators
    on the extended series before the next step.

    Returns (preds, df, warning_message):
    - preds: list of (date, predicted_close, predicted_trend) tuples
    - df: the extended DataFrame including synthesized future rows
    - warning_message: a string to display via st.warning() if the forecast
      stopped early due to insufficient clean data, else None
    """
    df = df_full.copy()
    preds = []
    warning_message = None

    for _ in range(days_ahead):
        # 1. Re-calculate features on the extended dataframe
        last_features_df = make_features(df, ma_windows)

        # 2. Extract and check the feature row (must be clean)
        last_features_row = last_features_df[features].iloc[-1:]

        # Check if any new feature calculation failed (due to insufficient window size)
        if last_features_row.isnull().any().any():
            warning_message = (
                "Cannot forecast further: insufficient clean data for "
                "technical indicators. Stopping forecast."
            )
            break

        last_features = last_features_row.values
        last_features_scaled = scaler.transform(last_features)

        # 3. Predict next Close and Trend
        price_pred = ensemble_predict_reg(reg_models, last_features)[0]
        # Guard against an empty clf_models list (a legitimate case: e.g.
        # can_train_clf is False when the training window only contains one
        # trend class). The main app.py prediction path already guards this
        # way; this function previously did not, which meant an empty
        # clf_models list here silently produced a meaningless int64-min
        # "trend" value (np.mean of an empty array cast to int) rather than
        # a clear default. Confirmed via testing before this fix.
        trend_pred = (
            int(ensemble_predict_clf(clf_models, X_raw=last_features, X_scaled=last_features_scaled)[0])
            if clf_models
            else 0
        )

        # 4. Append a new row with predicted Close to feed back into the loop
        next_date = next_trading_day(df.index[-1])
        new_row = {
            "Open": df["Close"].iloc[-1],  # Use last close as proxy for open
            "High": max(df["Close"].iloc[-1], price_pred),
            "Low": min(df["Close"].iloc[-1], price_pred),
            "Close": price_pred,
            "Volume": df["Volume"].iloc[-1] if "Volume" in df.columns else np.nan,
        }
        # Use concat for modern pandas compatibility
        df = pd.concat([df, pd.DataFrame(new_row, index=[next_date])])
        preds.append((next_date, price_pred, int(trend_pred)))

    return preds, df, warning_message
