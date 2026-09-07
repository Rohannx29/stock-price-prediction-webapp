import numpy as np
import pandas as pd
import pytest

from src.cross_validation import summarize_cv_results, time_series_cv_regression


def _synthetic_regression_data(n: int = 200, seed: int = 0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "Open": rng.normal(100, 5, n),
            "High": rng.normal(102, 5, n),
            "Low": rng.normal(98, 5, n),
            "Volume": rng.integers(1000, 5000, n),
        }
    )
    y = X["Open"] * 1.0 + rng.normal(0, 0.1, n)
    return X, y


def test_time_series_cv_returns_folds_for_sufficient_data():
    X, y = _synthetic_regression_data(n=200)
    fold_results = time_series_cv_regression(X, y, "LinearRegression", n_splits=5)
    assert len(fold_results) >= 2
    for fold in fold_results:
        assert "rmse" in fold and "mape" in fold and "n_test" in fold
        assert fold["rmse"] >= 0
        assert fold["mape"] >= 0


def test_time_series_cv_returns_empty_for_too_little_data():
    X, y = _synthetic_regression_data(n=10)
    fold_results = time_series_cv_regression(X, y, "LinearRegression", n_splits=5)
    assert fold_results == []


def test_time_series_cv_low_error_on_learnable_linear_relationship():
    X, y = _synthetic_regression_data(n=300, seed=1)
    fold_results = time_series_cv_regression(X, y, "LinearRegression", n_splits=5)
    assert len(fold_results) >= 2
    # Relationship is nearly deterministic (y = Open + small noise), so a
    # linear model should achieve a low MAPE across folds.
    assert all(f["mape"] < 5.0 for f in fold_results)


def test_summarize_cv_results_empty_input():
    assert summarize_cv_results([]) == {}


def test_summarize_cv_results_aggregates_correctly():
    fold_results = [
        {"rmse": 1.0, "mape": 2.0, "n_test": 10},
        {"rmse": 3.0, "mape": 4.0, "n_test": 10},
    ]
    summary = summarize_cv_results(fold_results)
    assert summary["n_folds"] == 2
    assert summary["rmse_mean"] == pytest.approx(2.0)
    assert summary["mape_mean"] == pytest.approx(3.0)
    assert summary["rmse_std"] == pytest.approx(1.0)
    assert summary["mape_std"] == pytest.approx(1.0)
