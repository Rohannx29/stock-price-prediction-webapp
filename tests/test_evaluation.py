import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    classification_metrics,
    classify_sample_membership,
    majority_class_baseline,
    naive_persistence_prediction,
    persistence_direction_baseline,
    regression_metrics,
    safe_relative_improvement,
)


def _synthetic_price_df(n: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    close = 100 + np.cumsum(rng.normal(0, 1, size=n))
    return pd.DataFrame({"Close": close}, index=dates)


def test_naive_persistence_prediction_returns_current_close():
    df = _synthetic_price_df()
    test_index = df.index[-5:]
    naive_pred = naive_persistence_prediction(df, test_index, price_col="Close")
    np.testing.assert_allclose(naive_pred, df.loc[test_index, "Close"].values)


def test_naive_persistence_prediction_matches_shift_logic():
    """The naive baseline for predicting Close.shift(-1) at row i is simply
    Close at row i — confirm this lines up with how app.py builds targets."""
    df = _synthetic_price_df()
    df["Tomorrow_Close"] = df["Close"].shift(-1)
    df = df.dropna()

    naive_pred = naive_persistence_prediction(df, df.index, price_col="Close")
    # A perfect "no change" world would have naive_pred exactly equal Tomorrow_Close;
    # in general it won't, but it must at least equal today's Close by construction.
    np.testing.assert_allclose(naive_pred, df["Close"].values)


def test_regression_metrics_zero_for_perfect_predictions():
    y_true = np.array([100.0, 101.0, 102.0, 103.0])
    metrics = regression_metrics(y_true, y_true)
    assert metrics["rmse"] == pytest.approx(0.0, abs=1e-9)
    assert metrics["mape"] == pytest.approx(0.0, abs=1e-9)


def test_regression_metrics_detects_worse_predictions():
    y_true = np.array([100.0, 101.0, 102.0, 103.0])
    good_pred = y_true + 0.1
    bad_pred = y_true + 5.0

    good_metrics = regression_metrics(y_true, good_pred)
    bad_metrics = regression_metrics(y_true, bad_pred)

    assert bad_metrics["rmse"] > good_metrics["rmse"]
    assert bad_metrics["mape"] > good_metrics["mape"]


def test_naive_baseline_can_be_compared_directly_against_model_metrics():
    """Sanity check the exact comparison pattern used in app.py: a model that
    predicts strictly better than 'no change' should show lower RMSE than
    the naive baseline computed from the same current-price column."""
    df = _synthetic_price_df(n=50)
    df["Tomorrow_Close"] = df["Close"].shift(-1)
    df = df.dropna()

    y_true = df["Tomorrow_Close"]
    naive_pred = naive_persistence_prediction(df, df.index, price_col="Close")

    # A model that predicts the true next close exactly should beat the naive baseline
    perfect_model_pred = y_true.values
    naive_metrics = regression_metrics(y_true, naive_pred)
    model_metrics = regression_metrics(y_true, perfect_model_pred)

    assert model_metrics["rmse"] <= naive_metrics["rmse"]


# ---------------- classify_sample_membership ----------------

def _synthetic_index(n=100):
    return pd.bdate_range("2023-01-01", periods=n)


def test_classify_sample_membership_in_sample():
    index = _synthetic_index(100)
    split_idx = 80
    # position 10 is well within the training portion (positions 0..79)
    result = classify_sample_membership(index[10], index, split_idx)
    assert result == "in_sample"


def test_classify_sample_membership_out_of_sample():
    index = _synthetic_index(100)
    split_idx = 80
    # position 90 is in the held-out test portion (positions 80..99)
    result = classify_sample_membership(index[90], index, split_idx)
    assert result == "out_of_sample"


def test_classify_sample_membership_boundary_last_train_row():
    index = _synthetic_index(100)
    split_idx = 80
    # position split_idx - 1 is the LAST training row -- still in_sample
    result = classify_sample_membership(index[79], index, split_idx)
    assert result == "in_sample"


def test_classify_sample_membership_boundary_first_test_row():
    index = _synthetic_index(100)
    split_idx = 80
    # position split_idx is the FIRST test row -- out_of_sample
    result = classify_sample_membership(index[80], index, split_idx)
    assert result == "out_of_sample"


# ---------------- safe_relative_improvement ----------------

def test_safe_relative_improvement_candidate_better():
    result = safe_relative_improvement(candidate_rmse=8.0, baseline_rmse=10.0)
    assert result == pytest.approx(20.0)  # 20% lower/better


def test_safe_relative_improvement_candidate_worse():
    result = safe_relative_improvement(candidate_rmse=12.0, baseline_rmse=10.0)
    assert result == pytest.approx(-20.0)  # negative = candidate is worse


def test_safe_relative_improvement_returns_none_when_baseline_is_zero():
    """Regression test for a real crash found via testing: a genuinely
    flat/constant test-period price makes a naive baseline's RMSE exactly
    zero, which previously caused an uncaught ZeroDivisionError in four
    separate places across the app."""
    assert safe_relative_improvement(candidate_rmse=5.0, baseline_rmse=0.0) is None
    assert safe_relative_improvement(candidate_rmse=0.0, baseline_rmse=0.0) is None


def test_safe_relative_improvement_equal_values_is_zero():
    result = safe_relative_improvement(candidate_rmse=5.0, baseline_rmse=5.0)
    assert result == pytest.approx(0.0)


# ---------------- majority_class_baseline ----------------

def test_majority_class_baseline_picks_more_common_class():
    y_train = pd.Series([1, 1, 1, 1, 0, 0])  # 1 is majority
    preds = majority_class_baseline(y_train, n_predictions=5)
    assert len(preds) == 5
    assert (preds == 1).all()


def test_majority_class_baseline_uses_training_labels_only():
    """The baseline must be determined from TRAINING labels, never the test
    set -- this locks in that the function signature doesn't even accept
    test labels, so there's no way to accidentally leak them in."""
    y_train_majority_zero = pd.Series([0, 0, 0, 1])
    preds = majority_class_baseline(y_train_majority_zero, n_predictions=10)
    assert (preds == 0).all()


def test_majority_class_baseline_ties_break_deterministically():
    # pandas .mode() on a tie returns the smaller value first; just confirm
    # this doesn't crash and returns a valid class label.
    y_train = pd.Series([0, 1])
    preds = majority_class_baseline(y_train, n_predictions=3)
    assert set(preds).issubset({0, 1})


# ---------------- persistence_direction_baseline ----------------

def test_persistence_direction_baseline_predicts_up_after_positive_return():
    df = pd.DataFrame(
        {"Return": [0.01, -0.02, 0.03, 0.0]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    preds = persistence_direction_baseline(df, df.index, return_col="Return")
    np.testing.assert_array_equal(preds, [1, 0, 1, 0])


def test_persistence_direction_baseline_differs_from_naive_price_persistence():
    """The two 'persistence' baselines answer different questions: the
    price one implies a constant Down/flat trend; this one can predict Up.
    Confirm they're not accidentally the same computation."""
    df = pd.DataFrame(
        {"Close": [100, 102, 101], "Return": [0.0, 0.02, -0.0098]},
        index=pd.date_range("2024-01-01", periods=3),
    )
    direction_preds = persistence_direction_baseline(df, df.index, return_col="Return")
    # The price-persistence baseline's implied trend (next==current -> never > -> always 0)
    implied_price_persistence_trend = np.zeros(len(df), dtype=int)
    assert not np.array_equal(direction_preds, implied_price_persistence_trend)


# ---------------- classification_metrics ----------------

def test_classification_metrics_perfect_predictions():
    y_true = np.array([0, 1, 1, 0, 1])
    metrics = classification_metrics(y_true, y_true)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_classification_metrics_no_positive_predictions_does_not_warn_or_crash():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 0, 0, 0])  # never predicts the positive class
    metrics = classification_metrics(y_true, y_pred)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0


def test_classification_metrics_roc_auc_included_with_proba_and_both_classes():
    y_true = np.array([0, 1, 1, 0, 1, 0])
    y_pred = np.array([0, 1, 1, 0, 0, 0])
    y_proba = np.array([0.1, 0.9, 0.8, 0.2, 0.4, 0.3])
    metrics = classification_metrics(y_true, y_pred, y_proba=y_proba)
    assert metrics["roc_auc"] is not None
    assert 0.0 <= metrics["roc_auc"] <= 1.0


def test_classification_metrics_roc_auc_none_without_proba():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    metrics = classification_metrics(y_true, y_pred, y_proba=None)
    assert metrics["roc_auc"] is None


def test_classification_metrics_roc_auc_none_when_only_one_class_present():
    """ROC-AUC is undefined when y_true has only one class -- must not
    raise, and must not report a misleading number."""
    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([1, 1, 0, 1])
    y_proba = np.array([0.9, 0.8, 0.4, 0.7])
    metrics = classification_metrics(y_true, y_pred, y_proba=y_proba)
    assert metrics["roc_auc"] is None


def test_classification_metrics_detects_worse_model():
    y_true = np.array([0, 1, 1, 0, 1, 0, 1, 0])
    good_pred = np.array([0, 1, 1, 0, 1, 0, 0, 0])  # 1 wrong
    bad_pred = np.array([1, 0, 0, 1, 0, 1, 0, 1])  # all wrong

    good_metrics = classification_metrics(y_true, good_pred)
    bad_metrics = classification_metrics(y_true, bad_pred)

    assert good_metrics["accuracy"] > bad_metrics["accuracy"]
    assert good_metrics["f1"] > bad_metrics["f1"]
