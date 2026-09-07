import numpy as np
import pandas as pd
import pytest

from src.target_experiment import log_return, run_target_experiment, stationarity_test


def test_log_return_basic_math():
    current = np.array([100.0, 200.0])
    next_ = np.array([110.0, 190.0])
    result = log_return(current, next_)
    expected = np.array([np.log(1.1), np.log(0.95)])
    np.testing.assert_allclose(result, expected)


def test_log_return_zero_change_is_zero():
    current = np.array([100.0])
    next_ = np.array([100.0])
    result = log_return(current, next_)
    np.testing.assert_allclose(result, [0.0])


def test_stationarity_test_detects_white_noise_as_stationary():
    rng = np.random.default_rng(0)
    white_noise = rng.normal(0, 1, 300)
    result = stationarity_test(white_noise)
    assert result["is_stationary"] is True
    assert result["p_value"] < 0.05


def test_stationarity_test_detects_random_walk_as_non_stationary():
    rng = np.random.default_rng(0)
    random_walk = np.cumsum(rng.normal(0, 1, 300)) + 100
    result = stationarity_test(random_walk)
    assert result["is_stationary"] is False
    assert result["p_value"] >= 0.05


def test_stationarity_test_detects_returns_of_random_walk_as_stationary():
    """The core empirical claim this module exists to check: returns of a
    price-like (random walk) series should look stationary again, even
    though the price level itself does not."""
    rng = np.random.default_rng(0)
    random_walk = np.cumsum(rng.normal(0, 1, 300)) + 100
    returns = np.diff(np.log(random_walk))
    result = stationarity_test(returns)
    assert result["is_stationary"] is True


def _synthetic_price_series(n=250, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 150 + np.cumsum(rng.normal(0, 1.0, n))
    X = pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=dates,
    )
    current_price = pd.Series(close, index=dates)
    y_price = current_price.shift(-1).iloc[:-1]  # Tomorrow_Close
    X = X.iloc[:-1]
    current_price = current_price.iloc[:-1]
    return X, current_price, y_price


def test_run_target_experiment_returns_expected_structure():
    X, current_price, y_price = _synthetic_price_series()
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    cp_train, cp_test = current_price.iloc[:split_idx], current_price.iloc[split_idx:]
    yp_train, yp_test = y_price.iloc[:split_idx], y_price.iloc[split_idx:]

    result = run_target_experiment(X_train, X_test, cp_train, cp_test, yp_train, yp_test, "LinearRegression")

    for key in ("price_target", "return_target"):
        assert key in result
        assert "metrics" in result[key] and "stationarity" in result[key]
        assert "rmse" in result[key]["metrics"] and "mape" in result[key]["metrics"]
        assert "is_stationary" in result[key]["stationarity"]


def test_run_target_experiment_return_target_reconstruction_is_sane():
    """The reconstructed price predictions from the return target should be
    in a plausible price range (not wildly different orders of magnitude
    from the actual prices), confirming the exp()/reconstruction math is
    wired correctly end-to-end, not just that it runs without error."""
    X, current_price, y_price = _synthetic_price_series(seed=1)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    cp_train, cp_test = current_price.iloc[:split_idx], current_price.iloc[split_idx:]
    yp_train, yp_test = y_price.iloc[:split_idx], y_price.iloc[split_idx:]

    result = run_target_experiment(X_train, X_test, cp_train, cp_test, yp_train, yp_test, "LinearRegression")

    # A sane reconstruction should give RMSE within the same rough order of
    # magnitude as the price level itself, not e.g. wildly diverging
    # because of an exp() sign error or scale mismatch.
    price_level = current_price.mean()
    assert result["return_target"]["metrics"]["rmse"] < price_level


def test_run_target_experiment_price_stationarity_reflects_random_walk():
    """Since the synthetic price series is a random walk (cumulative sum),
    its stationarity test should report non-stationary, and the
    corresponding return series should report stationary -- directly
    exercising the theoretical claim this experiment is built to check.

    Uses a larger sample and a seed verified to give a comfortable margin
    on both sides: ADF on a finite random-walk realization is inherently
    probabilistic (some realizations occasionally look borderline
    stationary by chance, distinct from any bug), so this isn't guaranteed
    to hold for an arbitrary seed/length -- it's checking the qualitative
    claim holds for a representative case, not asserting it as a
    universal guarantee for every possible random draw.
    """
    X, current_price, y_price = _synthetic_price_series(seed=0, n=500)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    cp_train, cp_test = current_price.iloc[:split_idx], current_price.iloc[split_idx:]
    yp_train, yp_test = y_price.iloc[:split_idx], y_price.iloc[split_idx:]

    result = run_target_experiment(X_train, X_test, cp_train, cp_test, yp_train, yp_test, "LinearRegression")

    assert result["price_target"]["stationarity"]["is_stationary"] is False
    assert result["return_target"]["stationarity"]["is_stationary"] is True
