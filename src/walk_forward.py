"""
Walk-forward ("as-of") model training for historical predictions.

A single fixed train/test split (used for the Accuracy tab's honest
evaluation, and for genuine future forecasts via the production model)
answers "how well does this approach perform in general" and "what does
the model predict going forward." Neither directly answers a third
question: "what would a model, trained using only the information
available up to some specific historical date, have predicted for the
very next day?" That's a genuine backtest for a single point in time, and
answering it correctly requires retraining specifically up to that date —
reusing the fixed evaluation split isn't equivalent, since that split uses
one cutoff for every possible query, not the query's own date.

This module does exactly that: given a target row's position in the full
feature matrix, train a model using ONLY rows strictly before that
position (an expanding window from the start of the data). That model can
then be used to predict for the target row itself. The target row's own
FEATURES are legitimately usable as input — they reflect information
already available "as of" that day; what must never enter training is
anything from that row or later, since that's the information a genuine
as-of prediction wouldn't have had yet.
"""
from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from .models import train_classifiers, train_regressors

# Below this many prior rows, an expanding-window fit is unlikely to be
# meaningfully better than noise -- callers should fall back to the fixed
# evaluation split's model instead (clearly labeled as such) rather than
# presenting a walk-forward result trained on too little history.
MIN_ASOF_TRAIN_SIZE = 30


def train_asof_models(X, y_price, y_trend, position: int, regressor_selection: str, classifier_selection: str):
    """Train regression and classification models using only rows strictly
    before `position` (an expanding window from the start of the data).

    Returns a dict with keys `reg_models`, `clf_models`, `scaler`,
    `can_train_clf`, `n_train_rows` — or None if `position` is too small
    for a meaningful walk-forward fit (see MIN_ASOF_TRAIN_SIZE), in which
    case the caller should fall back to another model (e.g. the fixed
    evaluation split's model).
    """
    if position < MIN_ASOF_TRAIN_SIZE:
        return None

    X_asof = X.iloc[:position]
    y_price_asof = y_price.iloc[:position]
    y_trend_asof = y_trend.iloc[:position]

    scaler = StandardScaler()
    X_asof_scaled = scaler.fit_transform(X_asof)

    reg_models = train_regressors(X_asof, y_price_asof, regressor_selection)

    can_train_clf = len(np.unique(y_trend_asof)) >= 2
    clf_models = (
        train_classifiers(X_asof, y_trend_asof, X_asof_scaled, classifier_selection)
        if can_train_clf
        else []
    )

    return {
        "reg_models": reg_models,
        "clf_models": clf_models,
        "scaler": scaler,
        "can_train_clf": can_train_clf,
        "n_train_rows": position,
    }
