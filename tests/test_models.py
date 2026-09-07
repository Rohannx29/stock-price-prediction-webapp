import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

from src.models import (
    HAS_XGB,
    ensemble_predict_clf,
    ensemble_predict_proba,
    ensemble_predict_reg,
    train_classifiers,
    train_regressors,
)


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
    # y is a simple, learnable linear function of Open, plus small noise
    y = X["Open"] * 1.0 + rng.normal(0, 0.1, n)
    return X, y


def _synthetic_classification_data(n: int = 200, seed: int = 0):
    X, y_cont = _synthetic_regression_data(n, seed)
    y = (y_cont > y_cont.median()).astype(int)
    return X, y


def accuracy_of(preds, y_true):
    return float(np.mean(np.asarray(preds) == np.asarray(y_true)))


# ---------------- Regressors ----------------

@pytest.mark.parametrize("selection", ["LinearRegression", "RandomForest"])
def test_train_regressors_single_model_has_weight_one(selection):
    X, y = _synthetic_regression_data()
    models = train_regressors(X, y, selection)
    assert len(models) == 1
    model, weight = models[0]
    assert weight == 1.0
    preds = ensemble_predict_reg(models, X)
    # Should recover the strongly linear relationship reasonably well
    assert np.corrcoef(preds, y)[0, 1] > 0.9


def test_train_regressors_ensemble_returns_multiple_models():
    X, y = _synthetic_regression_data()
    models = train_regressors(X, y, "Ensemble (All Models)")
    expected_count = 3 if HAS_XGB else 2
    assert len(models) == expected_count


def test_train_regressors_ensemble_weights_sum_to_one_and_are_positive():
    X, y = _synthetic_regression_data()
    models = train_regressors(X, y, "Ensemble (All Models)")
    weights = [w for _, w in models]
    assert all(w > 0 for w in weights)
    assert sum(weights) == pytest.approx(1.0)


def test_train_regressors_falls_back_to_equal_weights_with_too_little_data():
    """With too few rows for a meaningful inner validation split, weighting
    should degrade gracefully to equal weights rather than probing on a
    handful of rows."""
    X, y = _synthetic_regression_data(n=15)
    models = train_regressors(X, y, "Ensemble (All Models)")
    weights = [w for _, w in models]
    assert len(set(round(w, 6) for w in weights)) == 1


def test_ensemble_predict_reg_matches_manual_weighted_average():
    """Directly verifies ensemble_predict_reg performs an actual WEIGHTED
    average using each model's own reported weight, not a flat mean."""
    X, y = _synthetic_regression_data()
    models = train_regressors(X, y, "Ensemble (All Models)")
    preds = ensemble_predict_reg(models, X)

    weights = np.array([w for _, w in models])
    weights = weights / weights.sum()
    manual = np.average(np.array([m.predict(X) for m, _ in models]), axis=0, weights=weights)
    np.testing.assert_allclose(preds, manual)


def test_ensemble_predict_reg_raises_on_empty_models():
    with pytest.raises(ValueError, match="No regression models"):
        ensemble_predict_reg([], pd.DataFrame({"a": [1, 2]}))


# ---------------- Classifiers ----------------

@pytest.mark.parametrize("selection", ["LogisticRegression", "RandomForest"])
def test_train_classifiers_single_model_has_weight_one(selection):
    X, y = _synthetic_classification_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, selection)
    assert len(models) == 1
    tag, model, weight = models[0]
    assert weight == 1.0
    preds = ensemble_predict_clf(models, X_raw=X.values, X_scaled=X_scaled)
    assert accuracy_of(preds, y) > 0.7


def test_train_classifiers_ensemble_returns_multiple_models():
    X, y = _synthetic_classification_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, "Ensemble (All Models)")
    expected_count = 3 if HAS_XGB else 2
    assert len(models) == expected_count


def test_train_classifiers_ensemble_weights_sum_to_one_and_are_positive():
    X, y = _synthetic_classification_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, "Ensemble (All Models)")
    weights = [w for _, _, w in models]
    assert all(w > 0 for w in weights)
    assert sum(weights) == pytest.approx(1.0)


def test_train_classifiers_falls_back_to_equal_weights_with_too_little_data():
    X, y = _synthetic_classification_data(n=15)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, "Ensemble (All Models)")
    weights = [w for _, _, w in models]
    assert len(set(round(w, 6) for w in weights)) == 1


def test_ensemble_predict_clf_excludes_a_failing_model_and_warns():
    """A failing individual model should be excluded from the ensemble vote
    (with a warning), not silently substituted with an all-zero prediction
    that would bias the result. See src/models.py docstring for the bug
    this replaced."""

    class BrokenModel:
        def predict(self, X):
            raise RuntimeError("simulated failure")

    X, y = _synthetic_classification_data(n=20)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    working_models = train_classifiers(X, y, X_scaled, "RandomForest")
    mixed_models = working_models + [("broken", BrokenModel(), 1.0)]

    with pytest.warns(RuntimeWarning, match="excluded from this ensemble vote"):
        preds = ensemble_predict_clf(mixed_models, X_raw=X.values, X_scaled=X_scaled)

    # Result should match what the working model alone would have predicted
    # (the broken model contributed nothing to the average), not be biased
    # toward 0 by a fabricated all-Down vote.
    expected = working_models[0][1].predict(X.values)
    np.testing.assert_array_equal(preds, expected)


def test_ensemble_predict_clf_raises_when_every_model_fails():
    class BrokenModel:
        def predict(self, X):
            raise RuntimeError("simulated failure")

    X, _ = _synthetic_classification_data(n=10)
    all_broken = [("broken1", BrokenModel(), 1.0), ("broken2", BrokenModel(), 1.0)]

    with pytest.raises(RuntimeError, match="All classifiers in the ensemble failed"):
        ensemble_predict_clf(all_broken, X_raw=X.values, X_scaled=X.values)


# ---------------- ensemble_predict_proba ----------------

def test_ensemble_predict_proba_returns_values_in_unit_interval():
    X, y = _synthetic_classification_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, "Ensemble (All Models)")
    probas = ensemble_predict_proba(models, X_raw=X.values, X_scaled=X_scaled)
    assert len(probas) == len(X)
    assert (probas >= 0).all() and (probas <= 1).all()


def test_ensemble_predict_proba_correlates_with_actual_labels():
    """A reasonably-fit ensemble's average probability of 'Up' should be
    higher for rows actually labeled Up than for rows labeled Down."""
    X, y = _synthetic_classification_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, "Ensemble (All Models)")
    probas = ensemble_predict_proba(models, X_raw=X.values, X_scaled=X_scaled)

    mean_proba_when_up = probas[y == 1].mean()
    mean_proba_when_down = probas[y == 0].mean()
    assert mean_proba_when_up > mean_proba_when_down


def test_ensemble_predict_proba_single_model_matches_its_own_predict_proba():
    X, y = _synthetic_classification_data()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    models = train_classifiers(X, y, X_scaled, "RandomForest")
    probas = ensemble_predict_proba(models, X_raw=X.values, X_scaled=X_scaled)

    tag, model, weight = models[0]
    expected = model.predict_proba(X.values)[:, 1]
    np.testing.assert_allclose(probas, expected)


def test_ensemble_predict_proba_excludes_a_failing_model_and_warns():
    class BrokenModel:
        def predict_proba(self, X):
            raise RuntimeError("simulated failure")

    X, y = _synthetic_classification_data(n=20)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    working_models = train_classifiers(X, y, X_scaled, "RandomForest")
    mixed_models = working_models + [("broken", BrokenModel(), 1.0)]

    with pytest.warns(RuntimeWarning, match="excluded from this ensemble"):
        probas = ensemble_predict_proba(mixed_models, X_raw=X.values, X_scaled=X_scaled)

    tag, model, weight = working_models[0]
    expected = model.predict_proba(X.values)[:, 1]
    np.testing.assert_allclose(probas, expected)


def test_ensemble_predict_proba_raises_when_every_model_fails():
    class BrokenModel:
        def predict_proba(self, X):
            raise RuntimeError("simulated failure")

    X, _ = _synthetic_classification_data(n=10)
    all_broken = [("broken1", BrokenModel(), 1.0), ("broken2", BrokenModel(), 1.0)]

    with pytest.raises(RuntimeError, match="All classifiers in the ensemble failed"):
        ensemble_predict_proba(all_broken, X_raw=X.values, X_scaled=X.values)
