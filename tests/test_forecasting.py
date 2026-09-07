import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from unittest.mock import patch

from src.forecasting import iterative_forecast_daily
from src.indicators import choose_features, make_features
from src.models import train_regressors


def _synthetic_daily_df(end_date, n=200, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end_date, periods=n)
    close = 150 + np.cumsum(rng.normal(0, 1.0, size=n))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=dates,
    )


def _prepare(df, ma_windows=(5, 20)):
    df_feat = make_features(df, list(ma_windows))
    features = choose_features(df_feat)
    df_feat["Tomorrow_Close"] = df_feat["Close"].shift(-1)
    df_feat = df_feat.dropna(subset=features + ["Tomorrow_Close"])
    X = df_feat[features]
    y = df_feat["Tomorrow_Close"]
    scaler = StandardScaler()
    scaler.fit(X)
    reg_models = train_regressors(X, y, "LinearRegression")
    base_df = df_feat[["Open", "High", "Low", "Close", "Volume"]]
    return base_df, features, scaler, reg_models


def test_forecast_with_no_classifier_models_does_not_crash_or_produce_garbage():
    """Regression test for a real bug found during development: an empty
    clf_models list (a legitimate case when can_train_clf is False)
    previously reached ensemble_predict_clf unconditionally, which computed
    np.mean of an empty array and cast NaN to int -- silently producing
    -9223372036854775808 as the 'predicted trend' instead of a sane
    default. This must now return exactly 0 (Down) for every step."""
    df = _synthetic_daily_df(end_date="2024-01-05", n=200)
    base_df, features, scaler, reg_models = _prepare(df)

    preds, df_extended, warning_message = iterative_forecast_daily(
        base_df, [5, 20], days_ahead=5, reg_models=reg_models, clf_models=[], scaler=scaler, features=features
    )

    assert warning_message is None
    assert len(preds) == 5
    for _, price, trend in preds:
        assert trend == 0
        assert np.isfinite(price)


def test_forecast_skips_thanksgiving():
    """The forecast horizon must never synthesize a bar on a market
    holiday, not just weekends."""
    df = _synthetic_daily_df(end_date="2024-11-25", n=200)  # Monday of Thanksgiving week
    base_df, features, scaler, reg_models = _prepare(df)

    preds, df_extended, warning_message = iterative_forecast_daily(
        base_df, [5, 20], days_ahead=5, reg_models=reg_models, clf_models=[], scaler=scaler, features=features
    )

    forecasted_dates = [d.date() for d, _, _ in preds]
    assert pd.Timestamp("2024-11-28").date() not in forecasted_dates  # Thanksgiving
    assert pd.Timestamp("2024-11-29").date() in forecasted_dates  # day after, still open
    # Also no weekend dates should appear
    for d in forecasted_dates:
        assert pd.Timestamp(d).weekday() < 5


def test_forecast_returns_extended_dataframe_with_correct_length():
    df = _synthetic_daily_df(end_date="2024-01-05", n=200)
    base_df, features, scaler, reg_models = _prepare(df)

    preds, df_extended, warning_message = iterative_forecast_daily(
        base_df, [5, 20], days_ahead=3, reg_models=reg_models, clf_models=[], scaler=scaler, features=features
    )
    assert len(df_extended) == len(base_df) + 3


def test_forecast_returns_warning_message_when_stopped_early():
    """When the recursive forecast can't compute clean indicators (e.g. the
    MA window exceeds available history), it should stop and report why via
    a returned string -- not by calling a UI function directly. This is the
    structured-result contract the caller (app.py) depends on to display
    the warning itself."""
    df = _synthetic_daily_df(end_date="2024-01-05", n=200)
    # An MA window far larger than the data will eventually produce NaN
    # features as the forecast recomputes indicators on a growing series
    # that still lacks enough real history for that window.
    base_df, features, scaler, reg_models = _prepare(df, ma_windows=(5, 20, 150))

    preds, df_extended, warning_message = iterative_forecast_daily(
        base_df, [5, 20, 150], days_ahead=100, reg_models=reg_models, clf_models=[], scaler=scaler, features=features
    )

    # With only 200 rows of history and a 150-day MA, this should be
    # comfortably forecastable for a while but not indefinitely -- the
    # important thing is that IF it stops early, it reports why via the
    # return value rather than crashing or emitting UI output directly.
    if len(preds) < 100:
        assert warning_message is not None
        assert "insufficient clean data" in warning_message
    else:
        assert warning_message is None


def test_forecasting_module_has_no_streamlit_dependency():
    """src/forecasting.py should be usable without a Streamlit runtime --
    confirms the UI/core separation fix actually removed the import,
    rather than just routing around calling st.warning() in this one spot."""
    import src.forecasting as forecasting_module
    import inspect

    source = inspect.getsource(forecasting_module)
    assert "import streamlit" not in source
