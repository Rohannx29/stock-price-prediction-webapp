"""
Walk-forward time-series cross-validation for the regression (price) model.

The app's main prediction flow still uses a single chronological
train/test split — that's what actually trains the model used for the
displayed prediction, and changing that would change the app's core
behavior. This module adds a *supplementary, opt-in* robustness check:
it re-trains the same regressor selection across several expanding-window
folds (via sklearn's TimeSeriesSplit) and reports mean +/- std RMSE/MAPE,
so a single lucky (or unlucky) split isn't mistaken for a stable
performance number.

This is deliberately kept separate from the main flow rather than run
automatically on every click, since it means retraining the model several
times over — meaningfully slower, so the app surfaces it as an explicit,
user-triggered check rather than paying that cost unconditionally.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from .evaluation import regression_metrics
from .models import ensemble_predict_reg, train_regressors


def time_series_cv_regression(
    X: pd.DataFrame,
    y: pd.Series,
    selection: str,
    n_splits: int = 5,
    min_train_size: int = 30,
    min_test_size: int = 5,
) -> list:
    """Run walk-forward time-series CV for the regression ensemble.

    Returns a list of per-fold dicts: {"rmse": ..., "mape": ..., "n_test": ...}.
    Folds with too little train or test data are skipped (rather than
    producing an unreliable metric from a handful of rows). Returns an
    empty list if there isn't enough data for even 2 usable folds.
    """
    usable_splits = min(n_splits, max(0, len(X) // (min_train_size + min_test_size)))
    if usable_splits < 2:
        return []

    tscv = TimeSeriesSplit(n_splits=usable_splits)
    fold_results = []

    for train_idx, test_idx in tscv.split(X):
        if len(train_idx) < min_train_size or len(test_idx) < min_test_size:
            continue
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        models = train_regressors(X_train, y_train, selection)
        preds = ensemble_predict_reg(models, X_test)
        metrics = regression_metrics(y_test, preds)
        metrics["n_test"] = int(len(test_idx))
        fold_results.append(metrics)

    return fold_results


def summarize_cv_results(fold_results: list) -> dict:
    """Aggregate per-fold CV metrics into mean/std summary stats.

    Returns {} if fold_results is empty.
    """
    if not fold_results:
        return {}
    rmses = np.array([f["rmse"] for f in fold_results])
    mapes = np.array([f["mape"] for f in fold_results])
    return {
        "n_folds": len(fold_results),
        "rmse_mean": float(rmses.mean()),
        "rmse_std": float(rmses.std(ddof=0)),
        "mape_mean": float(mapes.mean()),
        "mape_std": float(mapes.std(ddof=0)),
    }
