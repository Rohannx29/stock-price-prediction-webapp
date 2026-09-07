"""
Model training and ensemble prediction.

Wraps scikit-learn (and optionally XGBoost) regressors/classifiers used for
price prediction and trend classification, plus validation-informed
ensemble weighting.

Ensemble weighting: previously, "Ensemble (All Models)" averaged every
candidate model's prediction equally, regardless of how well each one
actually fit this particular ticker/date-range — a weak model got the
same vote as a strong one. Both train_regressors() and train_classifiers()
now carve out a small chronological validation slice from the training
data, probe-fit each candidate on the remainder, score it on that slice,
and use those scores to weight the final ensemble average. That
validation slice never touches the true held-out test set used for the
app's reported metrics — it's entirely within the training portion. Final
models are then re-fit on the FULL training data (not just the inner
slice), so no training data is wasted for the deployed models; only the
*weights* come from the validation probe.

For a single (non-ensemble) model selection, weighting is a no-op
(weight = 1.0) since there's nothing to weight against.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:  # pragma: no cover - environment-dependent
    HAS_XGB = False


_VAL_FRACTION = 0.15
_MIN_INNER_TRAIN = 20
_MIN_INNER_VAL = 5


def _fit_regressor(name: str, X, y):
    if name == "LinearRegression":
        m = LinearRegression()
    elif name == "RandomForest":
        m = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
    elif name == "XGBoost" and HAS_XGB:
        m = XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
    else:
        return None
    m.fit(X, y)
    return m


def train_regressors(X_train, y_train, selection: str) -> list:
    """Train one or more regression models for price prediction.

    selection: "Ensemble (All Models)", "LinearRegression", "RandomForest",
    or "XGBoost".

    Returns a list of (model, weight) pairs. For a single selection,
    weight is always 1.0. For "Ensemble (All Models)", weights are derived
    from each candidate's RMSE on a held-out chronological validation
    slice carved from X_train (see module docstring), normalized to sum
    to 1. Falls back to equal weights if there isn't enough data for a
    meaningful inner split.
    """
    models_to_train = (
        [selection]
        if selection != "Ensemble (All Models)"
        else ["LinearRegression", "RandomForest"] + (["XGBoost"] if HAS_XGB else [])
    )

    if len(models_to_train) == 1:
        model = _fit_regressor(models_to_train[0], X_train, y_train)
        return [(model, 1.0)]

    val_size = max(_MIN_INNER_VAL, int(len(X_train) * _VAL_FRACTION))
    inner_train_size = len(X_train) - val_size

    if inner_train_size < _MIN_INNER_TRAIN:
        weights = {name: 1.0 for name in models_to_train}
    else:
        inner_X_train = X_train.iloc[:inner_train_size]
        inner_X_val = X_train.iloc[inner_train_size:]
        inner_y_train = y_train.iloc[:inner_train_size]
        inner_y_val = y_train.iloc[inner_train_size:]

        weights = {}
        for name in models_to_train:
            probe = _fit_regressor(name, inner_X_train, inner_y_train)
            probe_preds = probe.predict(inner_X_val)
            rmse = float(np.sqrt(mean_squared_error(inner_y_val, probe_preds)))
            weights[name] = 1.0 / (rmse + 1e-9)

    total = sum(weights.values())
    weights = {name: w / total for name, w in weights.items()}

    result = []
    for name in models_to_train:
        model = _fit_regressor(name, X_train, y_train)
        result.append((model, weights[name]))
    return result


def _fit_classifier(name: str, X, X_scaled, y):
    """Returns (tag, fitted_model), where tag ("logistic"/"rf"/"xgb")
    tells ensemble_predict_clf which feature matrix (raw vs scaled) to
    predict with for that model."""
    if name == "LogisticRegression":
        m = LogisticRegression(max_iter=2000)
        m.fit(X_scaled, y)
        return "logistic", m
    elif name == "RandomForest":
        m = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
        m.fit(X, y)
        return "rf", m
    elif name == "XGBoost" and HAS_XGB:
        m = XGBClassifier(n_estimators=200, random_state=42, verbosity=0)
        m.fit(X, y)
        return "xgb", m
    return None, None


def train_classifiers(X_train, y_train, X_train_scaled, selection: str) -> list:
    """Train one or more classification models for trend (Up/Down) prediction.

    Returns a list of (tag, model, weight) tuples. LogisticRegression is
    trained on scaled features; tree-based models are trained on raw
    features. For "Ensemble (All Models)", weights are derived from each
    candidate's accuracy on a held-out chronological validation slice
    (same approach as train_regressors — see module docstring).
    """
    if selection == "Ensemble (All Models)":
        candidate_names = ["LogisticRegression", "RandomForest"] + (["XGBoost"] if HAS_XGB else [])
    else:
        candidate_names = [selection]

    if len(candidate_names) == 1:
        tag, model = _fit_classifier(candidate_names[0], X_train, X_train_scaled, y_train)
        return [(tag, model, 1.0)]

    val_size = max(_MIN_INNER_VAL, int(len(X_train) * _VAL_FRACTION))
    inner_train_size = len(X_train) - val_size
    inner_train_y = y_train.iloc[:inner_train_size] if inner_train_size >= _MIN_INNER_TRAIN else y_train

    can_probe = inner_train_size >= _MIN_INNER_TRAIN and len(np.unique(inner_train_y)) >= 2

    if not can_probe:
        weights = {name: 1.0 for name in candidate_names}
    else:
        inner_X_train = X_train.iloc[:inner_train_size]
        inner_X_train_scaled = X_train_scaled[:inner_train_size]
        inner_X_val = X_train.iloc[inner_train_size:]
        inner_X_val_scaled = X_train_scaled[inner_train_size:]
        inner_y_val = y_train.iloc[inner_train_size:]

        weights = {}
        for name in candidate_names:
            tag, probe = _fit_classifier(name, inner_X_train, inner_X_train_scaled, inner_train_y)
            X_eval = inner_X_val_scaled if tag == "logistic" else inner_X_val.values
            probe_preds = probe.predict(X_eval)
            weights[name] = float(accuracy_score(inner_y_val, probe_preds))

    total = sum(weights.values())
    if total <= 0:
        # Every candidate scored zero accuracy on the probe slice --
        # weighting by (zero) accuracy would be meaningless, so fall back
        # to equal weights rather than dividing by zero.
        weights = {name: 1.0 for name in candidate_names}
        total = sum(weights.values())
    weights = {name: w / total for name, w in weights.items()}

    result = []
    for name in candidate_names:
        tag, model = _fit_classifier(name, X_train, X_train_scaled, y_train)
        result.append((tag, model, weights[name]))
    return result


def ensemble_predict_reg(models: list, X) -> np.ndarray:
    """Weighted average of predictions across an ensemble of regression models.

    `models` is a list of (model, weight) pairs, as returned by
    train_regressors(). Weights don't need to already sum to 1 — they're
    normalized here.
    """
    if not models:
        raise ValueError("No regression models provided.")
    weights = np.array([w for _, w in models], dtype=float)
    weights = weights / weights.sum()
    preds = np.array([m.predict(X) for m, _ in models])
    return np.average(preds, axis=0, weights=weights)


def ensemble_predict_clf(models: list, X_raw=None, X_scaled=None) -> np.ndarray:
    """Weighted average (then rounded) of predictions across an ensemble
    of classifiers.

    `models` is a list of (tag, model, weight) tuples, as returned by
    train_classifiers(). If an individual model's .predict() raises, that
    model is excluded from the vote for this call (with a warning) rather
    than being silently counted as an all-"Down" vote — the previous
    behavior fabricated a plausible-looking prediction from a real failure
    instead of surfacing it. If every model in the ensemble fails, raises
    RuntimeError rather than returning a meaningless result.
    """
    preds = []
    used_weights = []
    for tag, m, weight in models:
        try:
            if tag == "logistic":
                pred = m.predict(X_scaled)
            else:
                pred = m.predict(X_raw)
        except Exception as exc:
            warnings.warn(
                f"Classifier '{tag}' failed to predict and was excluded from "
                f"this ensemble vote: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        preds.append(pred)
        used_weights.append(weight)

    if not preds:
        raise RuntimeError("All classifiers in the ensemble failed to predict; no vote available.")

    used_weights = np.array(used_weights, dtype=float)
    used_weights = used_weights / used_weights.sum()
    weighted_avg = np.average(np.array(preds), axis=0, weights=used_weights)
    return np.round(weighted_avg).astype(int)


def ensemble_predict_proba(models: list, X_raw=None, X_scaled=None) -> np.ndarray:
    """Weighted average predicted probability of the positive ("Up",
    class 1) label across an ensemble of classifiers, using the same
    per-model weights as ensemble_predict_clf().

    This is separate from ensemble_predict_clf() and does not change its
    behavior or the app's actual displayed hard-label prediction — it
    exists specifically to support probability-based diagnostics (ROC-AUC)
    that a rounded 0/1 vote can't provide. Same failure handling as
    ensemble_predict_clf: a model whose .predict_proba() raises is excluded
    (with a warning) rather than corrupting the average; raises if every
    model fails.
    """
    probas = []
    used_weights = []
    for tag, m, weight in models:
        try:
            X_eval = X_scaled if tag == "logistic" else X_raw
            # classes_ is sorted for binary 0/1 labels, so column 1 is P(y=1)
            proba = m.predict_proba(X_eval)[:, 1]
        except Exception as exc:
            warnings.warn(
                f"Classifier '{tag}' failed to produce probabilities and was "
                f"excluded from this ensemble: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        probas.append(proba)
        used_weights.append(weight)

    if not probas:
        raise RuntimeError("All classifiers in the ensemble failed to produce probabilities.")

    used_weights = np.array(used_weights, dtype=float)
    used_weights = used_weights / used_weights.sum()
    return np.average(np.array(probas), axis=0, weights=used_weights)
