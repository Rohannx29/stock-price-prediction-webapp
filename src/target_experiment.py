"""
Target formulation experiment: absolute price vs. return-based target.

The app's regression target has always been `Tomorrow_Close = Close.shift(-1)`
(an absolute price). A common alternative in financial time series is a
return-based target (here, log return: `log(Close[t+1] / Close[t])`), on
the theory that price levels are non-stationary (their mean/variance drift
over time — a random walk) while returns tend to be much closer to
stationary, which is generally an easier, more stable regression target.

This module does not assume that theory settles the question for THIS
app — it runs both approaches on the same train/test split and the same
model selection, reconstructs the return-based predictions back to price
scale so the two are directly comparable (same units, same metric), and
reports which one actually performed better on the data at hand, alongside
a real Augmented Dickey-Fuller stationarity test rather than an assumed
one. Results are expected to vary by ticker and date range — this is a
per-run diagnostic, not a one-time verdict for the whole app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller

from .evaluation import regression_metrics
from .models import ensemble_predict_reg, train_regressors


def log_return(current_price: np.ndarray, next_price: np.ndarray) -> np.ndarray:
    """log(next_price / current_price), elementwise."""
    return np.log(np.asarray(next_price) / np.asarray(current_price))


def stationarity_test(series, significance: float = 0.05) -> dict:
    """Augmented Dickey-Fuller test for stationarity.

    Null hypothesis: the series has a unit root (is non-stationary). A low
    p-value means we reject that null — i.e. the series looks stationary.
    Returns {"adf_statistic", "p_value", "is_stationary"}.
    """
    clean = pd.Series(series).dropna()
    adf_stat, p_value, used_lag, n_obs, critical_values, icbest = adfuller(clean, result_object=False)
    return {
        "adf_statistic": float(adf_stat),
        "p_value": float(p_value),
        "is_stationary": bool(p_value < significance),
    }


def run_target_experiment(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    current_price_train: pd.Series,
    current_price_test: pd.Series,
    y_price_train: pd.Series,
    y_price_test: pd.Series,
    regressor_selection: str,
) -> dict:
    """Train and compare an absolute-price target against a return-based
    target, using the same train/test split and model selection for both.

    `current_price_*` is each row's *current* Close (the price the return
    target is computed relative to); `y_price_*` is the existing
    Tomorrow_Close-style absolute-price target already used elsewhere.

    Returns a dict with "price_target" and "return_target" keys, each
    containing "metrics" (RMSE/MAPE, both on price scale — the return
    target's predictions are reconstructed to price scale before scoring,
    so the two are directly comparable) and "stationarity" (an ADF test on
    the TRAINING portion of that target, since a data-diagnostic like this
    should follow the same "never look at the test set" discipline as
    everything else in the app).
    """
    # Approach A: absolute price (the app's existing target formulation)
    price_models = train_regressors(X_train, y_price_train, regressor_selection)
    price_preds = ensemble_predict_reg(price_models, X_test)
    price_metrics = regression_metrics(y_price_test, price_preds)
    price_stationarity = stationarity_test(current_price_train)

    # Approach B: return-based target, reconstructed to price scale for a
    # fair comparison against Approach A's metrics. (Only the training
    # portion's return series is needed here -- evaluation happens on the
    # reconstructed PRICE scale against y_price_test, for a fair
    # apples-to-apples comparison with Approach A.)
    y_return_train = pd.Series(
        log_return(current_price_train.values, y_price_train.values), index=y_price_train.index
    )

    return_models = train_regressors(X_train, y_return_train, regressor_selection)
    return_preds_log = ensemble_predict_reg(return_models, X_test)
    reconstructed_price_preds = current_price_test.values * np.exp(return_preds_log)
    return_metrics = regression_metrics(y_price_test, reconstructed_price_preds)
    return_stationarity = stationarity_test(y_return_train)

    return {
        "price_target": {"metrics": price_metrics, "stationarity": price_stationarity},
        "return_target": {"metrics": return_metrics, "stationarity": return_stationarity},
    }
