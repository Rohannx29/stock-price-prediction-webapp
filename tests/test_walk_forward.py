import numpy as np
import pandas as pd
import pytest

from src.walk_forward import MIN_ASOF_TRAIN_SIZE, train_asof_models


def _synthetic_data(n=200, seed=0):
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
    y_price = pd.Series(close + rng.normal(0, 0.1, n) + 1.0, index=dates)  # "tomorrow's close"-like target
    y_trend = pd.Series((rng.random(n) > 0.5).astype(int), index=dates)
    return X, y_price, y_trend


def test_returns_none_below_minimum_train_size():
    X, y_price, y_trend = _synthetic_data(n=200)
    result = train_asof_models(X, y_price, y_trend, position=MIN_ASOF_TRAIN_SIZE - 1, regressor_selection="LinearRegression", classifier_selection="RandomForest")
    assert result is None


def test_trains_successfully_at_minimum_train_size():
    X, y_price, y_trend = _synthetic_data(n=200)
    result = train_asof_models(X, y_price, y_trend, position=MIN_ASOF_TRAIN_SIZE, regressor_selection="LinearRegression", classifier_selection="RandomForest")
    assert result is not None
    assert result["n_train_rows"] == MIN_ASOF_TRAIN_SIZE
    assert len(result["reg_models"]) == 1


def test_reports_correct_number_of_training_rows():
    X, y_price, y_trend = _synthetic_data(n=200)
    result = train_asof_models(X, y_price, y_trend, position=100, regressor_selection="LinearRegression", classifier_selection="RandomForest")
    assert result["n_train_rows"] == 100


def test_temporal_invariant_no_row_at_or_after_position_influences_the_model():
    """The core correctness property this module exists for: a model
    trained 'as of' position P must produce IDENTICAL results regardless
    of what data exists at or after P. This directly tests that future
    information cannot leak into an as-of prediction -- corrupting rows at
    and after the cutoff must have zero effect on the trained model."""
    X, y_price, y_trend = _synthetic_data(n=200, seed=1)
    position = 100

    result_clean = train_asof_models(X, y_price, y_trend, position, "LinearRegression", "RandomForest")

    # Corrupt every row from `position` onward with extreme, obviously
    # influential values -- if these leaked into training, the model's
    # coefficients (and therefore its predictions) would change.
    X_corrupted = X.copy()
    X_corrupted.iloc[position:] = 1e9
    y_price_corrupted = y_price.copy()
    y_price_corrupted.iloc[position:] = 1e9
    y_trend_corrupted = y_trend.copy()
    y_trend_corrupted.iloc[position:] = 1 - y_trend_corrupted.iloc[position:]  # flip every future label

    result_corrupted = train_asof_models(X_corrupted, y_price_corrupted, y_trend_corrupted, position, "LinearRegression", "RandomForest")

    # Same probe input, evaluated by both models -- must match exactly if
    # no future-relative-to-`position` information reached training.
    probe_row = X.iloc[[50]].values  # a row safely within the training window for both
    from src.models import ensemble_predict_reg

    pred_clean = ensemble_predict_reg(result_clean["reg_models"], probe_row)
    pred_corrupted = ensemble_predict_reg(result_corrupted["reg_models"], probe_row)
    np.testing.assert_allclose(pred_clean, pred_corrupted)


def test_can_train_clf_false_when_training_window_has_one_class():
    X, y_price, _ = _synthetic_data(n=200, seed=2)
    # All-zero trend for the entire training window
    y_trend_homogeneous = pd.Series(np.zeros(200, dtype=int), index=X.index)
    result = train_asof_models(X, y_price, y_trend_homogeneous, position=100, regressor_selection="LinearRegression", classifier_selection="RandomForest")
    assert result["can_train_clf"] is False
    assert result["clf_models"] == []


def test_ensemble_selection_produces_multiple_weighted_models():
    X, y_price, y_trend = _synthetic_data(n=200, seed=3)
    result = train_asof_models(X, y_price, y_trend, position=150, regressor_selection="Ensemble (All Models)", classifier_selection="Ensemble (All Models)")
    assert len(result["reg_models"]) >= 2
    weights = [w for _, w in result["reg_models"]]
    assert sum(weights) == pytest.approx(1.0)
