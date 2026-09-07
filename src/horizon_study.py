"""
Forecasting methodology comparison: recursive vs. direct multi-step.

The app's multi-day forecast (src/forecasting.py) uses a recursive
strategy: predict one step ahead, synthesize a full OHLCV row from that
prediction, recompute indicators on the extended series, and repeat. This
compounds model error at each step and feeds the model synthetic inputs it
never saw during training. An alternative is direct multi-step
forecasting: train a separate model per horizon (e.g. one model that
predicts "Close 5 trading days from now" directly from TODAY's real,
observed features — no synthesized intermediate days at all).

This module doesn't assume one approach is better — it runs both against
the same historical starting points and the same actual outcomes, and
reports RMSE/MAPE at each horizon for each strategy, which directly
answers "how does forecast quality degrade with horizon" instead of
assuming a shape for that curve.

Both strategies use models trained on the training split only (X_train),
matching how the rest of the app's honest evaluation works — this is a
methodology comparison, not a check of the production forecast itself
(which uses the production model trained on all data; see app.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import regression_metrics
from .forecasting import iterative_forecast_daily
from .models import ensemble_predict_reg, train_regressors

DEFAULT_HORIZONS = [1, 2, 3, 5, 10]
MAX_STARTING_POINTS = 15
MIN_STARTING_POINTS = 5


def run_horizon_degradation_study(
    df: pd.DataFrame,
    X: pd.DataFrame,
    split_idx: int,
    ma_windows: list,
    scaler,
    reg_models: list,
    regressor_selection: str,
    horizons: list = None,
):
    """Compare recursive vs. direct multi-step forecasting across several
    horizons.

    The recursive strategy reuses `reg_models` (the evaluation model,
    already fit on X_train) exactly as the app's own forecast does. The
    direct strategy trains one fresh model per horizon, also on X_train
    only, so both strategies see the same training data — any difference
    in results is attributable to the strategy, not to different data.

    Returns a dict {"horizons", "recursive", "direct", "n_starting_points"}
    where "recursive"/"direct" each map horizon -> {"rmse", "mape"} (or
    None for a horizon with no valid evaluation points), or None if there
    isn't enough test data for a meaningful study.
    """
    horizons = sorted(horizons or DEFAULT_HORIZONS)
    max_horizon = max(horizons)
    features = list(X.columns)

    # Valid starting points: within the test split, with enough real
    # future data available afterward to check the actual outcome at
    # position + max_horizon.
    test_positions = list(range(split_idx, len(X)))
    valid_positions = [p for p in test_positions if p + max_horizon < len(df)]

    if len(valid_positions) < MIN_STARTING_POINTS:
        return None

    if len(valid_positions) > MAX_STARTING_POINTS:
        sample_idx = np.linspace(0, len(valid_positions) - 1, MAX_STARTING_POINTS).astype(int)
        valid_positions = [valid_positions[i] for i in sorted(set(sample_idx))]

    # --- Direct multi-step: one model per horizon, trained on X_train only ---
    #
    # P0 fix: a training row at position p may only be used for horizon h
    # if its target (at position p+h) ALSO belongs to the training period,
    # i.e. p+h < split_idx. The naive slice X.iloc[:split_idx] violates
    # this for every horizon h > 0: its last h rows have targets at
    # positions split_idx, split_idx+1, ..., split_idx+h-2 -- inside the
    # held-out test region. Confirmed by direct calculation before this
    # fix (see CHANGELOG for a worked example with split_idx=100, h=5).
    # The correct training cutoff is split_idx - h, not split_idx.
    direct_models = {}
    for h in horizons:
        train_cutoff = split_idx - h
        if train_cutoff < 1:
            continue  # not enough leakage-safe training rows survive for this horizon
        X_h_train = X.iloc[:train_cutoff]
        y_h_train = df["Close"].shift(-h).iloc[:train_cutoff]
        valid_mask = ~y_h_train.isna()
        direct_models[h] = train_regressors(X_h_train[valid_mask.values], y_h_train[valid_mask], regressor_selection)

    # --- Evaluate both strategies at each starting point ---
    recursive_pairs = {h: [] for h in horizons}
    direct_pairs = {h: [] for h in horizons}

    for pos in valid_positions:
        base_df = df.iloc[: pos + 1][["Open", "High", "Low", "Close", "Volume"]]
        actual_future = df["Close"].iloc[pos + 1: pos + max_horizon + 1].values

        # Recursive: a single forecast run covering max_horizon steps gives
        # every smaller horizon "for free" from its own preds list, rather
        # than re-running from scratch per horizon.
        preds_list, _, _ = iterative_forecast_daily(base_df, ma_windows, max_horizon, reg_models, [], scaler, features)
        for h in horizons:
            if h <= len(preds_list) and h <= len(actual_future):
                recursive_pairs[h].append((actual_future[h - 1], preds_list[h - 1][1]))

        # Direct: predict horizon h directly from this starting point's
        # own (real, observed) features -- no synthesized intermediate days.
        x_row = X.iloc[[pos]]
        for h in horizons:
            if h <= len(actual_future) and h in direct_models:
                pred = ensemble_predict_reg(direct_models[h], x_row)[0]
                direct_pairs[h].append((actual_future[h - 1], pred))

    def _summarize(pairs_by_horizon):
        summary = {}
        for h, pairs in pairs_by_horizon.items():
            if not pairs:
                summary[h] = None
                continue
            actuals, preds = zip(*pairs)
            summary[h] = regression_metrics(np.array(actuals), np.array(preds))
        return summary

    return {
        "horizons": horizons,
        "recursive": _summarize(recursive_pairs),
        "direct": _summarize(direct_pairs),
        "n_starting_points": len(valid_positions),
    }
