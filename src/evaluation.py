"""
Evaluation utilities: regression/classification metrics and baselines.

Reporting model metrics in isolation doesn't say much on its own — for
regression, a trivial "predict no change" baseline is often already hard
to beat because day-to-day price changes are small relative to price
level; for classification, raw accuracy alone doesn't reveal whether a
model is doing anything a much simpler rule couldn't already do. These
helpers let the app report the model's metrics alongside baselines and a
fuller metric set, so the comparison is explicit rather than assumed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)


def naive_persistence_prediction(df: pd.DataFrame, index, price_col: str = "Close") -> np.ndarray:
    """Naive "no change" baseline: predict the next period's price as the
    current period's price.

    `df` is the full feature DataFrame (indexed by date/time, with
    `price_col` holding each row's *current* price). `index` is typically
    a test-set index (e.g. `y_test_price.index`). Returns, for each row in
    `index`, that row's current price — i.e. the prediction a "nothing
    changes" forecaster would make for the next period.
    """
    return df.loc[index, price_col].values


def regression_metrics(y_true, y_pred) -> dict:
    """RMSE and MAPE (as a percentage) for a set of price predictions."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(mean_absolute_percentage_error(y_true, y_pred) * 100)
    return {"rmse": rmse, "mape": mape}


def safe_relative_improvement(candidate_rmse: float, baseline_rmse: float):
    """Percentage improvement of `candidate_rmse` over `baseline_rmse`
    (positive = candidate is better/lower; negative = candidate is worse),
    or None if `baseline_rmse` is exactly zero.

    A baseline RMSE of exactly zero is a real, if rare, edge case: a
    genuinely flat/constant price series over the test period makes a
    naive "predict no change" baseline perfect. Found via testing (not
    hypothetically) as an uncaught ZeroDivisionError that crashed the app
    across four separate comparisons (the naive baseline check, and the
    target formulation, feature ablation, and horizon study experiments),
    since they all compute this same kind of ratio. Centralizing the
    guard here means any future comparison of this shape gets it for free
    instead of needing its own copy of the same fix.
    """
    if baseline_rmse == 0:
        return None
    return (1 - candidate_rmse / baseline_rmse) * 100


def classify_sample_membership(matched_timestamp, index: pd.Index, split_idx: int) -> str:
    """Classify whether a timestamp's row was part of the training split
    ("in_sample") or the held-out test split ("out_of_sample"), given the
    same chronological split_idx used elsewhere in the pipeline.

    This matters specifically for "historical" (as-of) predictions: a
    prediction for a date whose row was part of the training data reflects
    the model's fit to that exact data — it is NOT a genuine held-out
    historical assessment, even though it's tempting to describe it as
    "what the model would have predicted at that time." Only a date whose
    row fell in the test split supports that framing honestly, since the
    model never saw that row during training.

    Note this is a labeling/honesty fix, not a true walk-forward backtest:
    a fully rigorous as-of prediction would retrain a model using only
    data strictly before the queried date. This function instead classifies
    results from the single train/test split already used elsewhere in the
    app, so the UI can at least state accurately which category a given
    result falls into rather than overstating validity for the in-sample
    case.
    """
    position = index.get_loc(matched_timestamp)
    return "in_sample" if position < split_idx else "out_of_sample"


def majority_class_baseline(y_train, n_predictions: int) -> np.ndarray:
    """Baseline that always predicts the majority class observed in
    y_train, repeated n_predictions times.

    Uses TRAINING labels only (never the test set) to determine which
    class is "majority," consistent with every other baseline in this
    module never peeking at held-out data. Answers: "does the model beat
    just always guessing the more common outcome?"
    """
    majority_class = int(pd.Series(y_train).mode().iloc[0])
    return np.full(n_predictions, majority_class)


def persistence_direction_baseline(df: pd.DataFrame, index, return_col: str = "Return") -> np.ndarray:
    """Baseline that predicts tomorrow's direction continues today's most
    recently OBSERVED direction (momentum persistence): Up (1) if the most
    recent period-over-period return was positive, Down (0) otherwise.

    This is the classification analog of naive_persistence_prediction()
    above, but not the same computation: the regression baseline ("predict
    tomorrow's price = today's price") implies a constant "Down/flat"
    trend if converted to a direction naively, which isn't a genuinely
    informative directional baseline. This one instead asks whether simply
    extrapolating the last REALIZED move forward beats the model — a more
    meaningful bar for a directional classifier, since it can actually
    predict "Up" sometimes.
    """
    returns = df.loc[index, return_col]
    return (returns > 0).astype(int).values


def classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Accuracy, balanced accuracy, precision, recall, and F1 for a set of
    trend predictions. ROC-AUC is included only if y_proba (the predicted
    probability of the positive/"Up" class) is provided AND both classes
    are present in y_true — it isn't a meaningful number otherwise, and
    sklearn would raise rather than silently return something misleading.

    zero_division=0 for precision/recall/F1: if a prediction set never
    predicts the positive class (a real possibility for a baseline), the
    metric would otherwise be undefined; 0 is the conventional, explicit
    choice for "no positive predictions to score" rather than letting
    sklearn warn and guess.
    """
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = None
    return metrics
