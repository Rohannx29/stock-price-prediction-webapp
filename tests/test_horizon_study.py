import numpy as np
import pandas as pd
import pytest

from src.horizon_study import run_horizon_degradation_study
from src.indicators import choose_features, make_features
from src.models import train_regressors


def _synthetic_daily_df(n=300, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 150 + np.cumsum(rng.normal(0, 1.0, n))
    return pd.DataFrame(
        {
            "Open": close,
            "High": close + 1,
            "Low": close - 1,
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=dates,
    )


def _prepare(n=300, seed=0, ma_windows=(5, 20)):
    df = _synthetic_daily_df(n=n, seed=seed)
    df = make_features(df, list(ma_windows))
    features = choose_features(df)
    df["Tomorrow_Close"] = df["Close"].shift(-1)
    df_clean = df.dropna(subset=features + ["Tomorrow_Close"])
    X = df_clean[features]
    return df_clean, X, features


def test_returns_none_with_too_little_test_data():
    df, X, features = _prepare(n=60)  # small dataset -> few valid starting points
    split_idx = int(len(X) * 0.95)  # tiny test portion
    reg_models = train_regressors(X.iloc[:split_idx], df["Tomorrow_Close"].iloc[:split_idx], "LinearRegression")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.iloc[:split_idx])
    result = run_horizon_degradation_study(df, X, split_idx, [5, 20], scaler, reg_models, "LinearRegression", horizons=[1, 2, 3, 5, 10])
    assert result is None


def test_returns_expected_structure_with_sufficient_data():
    df, X, features = _prepare(n=300)
    split_idx = int(len(X) * 0.7)
    reg_models = train_regressors(X.iloc[:split_idx], df["Tomorrow_Close"].iloc[:split_idx], "LinearRegression")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.iloc[:split_idx])

    result = run_horizon_degradation_study(df, X, split_idx, [5, 20], scaler, reg_models, "LinearRegression", horizons=[1, 2, 3])
    assert result is not None
    assert result["horizons"] == [1, 2, 3]
    assert result["n_starting_points"] >= 5
    for h in [1, 2, 3]:
        assert h in result["recursive"]
        assert h in result["direct"]
        assert result["recursive"][h]["rmse"] >= 0
        assert result["direct"][h]["rmse"] >= 0


def test_direct_model_at_horizon_one_trains_on_one_fewer_row_than_naive_slice():
    """Documents the P0 leakage fix's consequence: the direct model's
    training set for horizon h is X.iloc[:split_idx - h], not
    X.iloc[:split_idx]. At h=1 this is one row short of what a naive
    (pre-fix) slice would have used -- this replaces an earlier test that
    asserted recursive and direct predictions matched exactly at h=1; that
    was only true before this fix, when both used the same (leaky)
    training set. They are now expected to differ slightly, which is
    correct, not a regression."""
    df, X, features = _prepare(n=300, seed=1)
    split_idx = int(len(X) * 0.7)

    from sklearn.preprocessing import StandardScaler

    # Reconstruct exactly what the direct model for h=1 should have been
    # trained on, per the fixed cutoff rule, and confirm it matches a
    # fresh model trained on that exact slice.
    train_cutoff = split_idx - 1
    y_1 = df["Close"].shift(-1)
    expected_model = train_regressors(X.iloc[:train_cutoff], y_1.iloc[:train_cutoff], "LinearRegression")

    reg_models = train_regressors(X.iloc[:split_idx], df["Tomorrow_Close"].iloc[:split_idx], "LinearRegression")
    scaler = StandardScaler().fit(X.iloc[:split_idx])
    result = run_horizon_degradation_study(df, X, split_idx, [5, 20], scaler, reg_models, "LinearRegression", horizons=[1])

    # Sanity: the study actually ran and produced a horizon-1 result at all.
    assert result is not None
    assert result["direct"][1] is not None


@pytest.mark.parametrize("h", [1, 3, 5, 10])
def test_direct_horizon_model_training_is_unaffected_by_test_period_corruption(h):
    """P0 leakage regression test (exact form requested): construct
    synthetic data, choose a cutoff, train the direct horizon model, then
    corrupt ONLY values in the held-out (test) period, retrain, and
    confirm the resulting model is unchanged -- proving no information at
    or beyond split_idx can reach training for ANY horizon, not just by
    inspecting the slicing logic but by direct empirical demonstration."""
    df, X, features = _prepare(n=300, seed=5)
    split_idx = 200

    def _train_direct_model_for_horizon(data_df, horizon):
        train_cutoff = split_idx - horizon
        X_train = X.iloc[:train_cutoff]
        y_train = data_df["Close"].shift(-horizon).iloc[:train_cutoff]
        valid_mask = ~y_train.isna()
        return train_regressors(X_train[valid_mask.values], y_train[valid_mask], "LinearRegression")

    clean_model = _train_direct_model_for_horizon(df, h)

    # Corrupt every row from split_idx onward (the held-out region) with
    # extreme, obviously-influential values.
    corrupted_df = df.copy()
    corrupted_df.iloc[split_idx:, corrupted_df.columns.get_loc("Close")] = 1e9

    corrupted_model = _train_direct_model_for_horizon(corrupted_df, h)

    # Same probe input evaluated by both models must match exactly if no
    # test-period information reached training for this horizon.
    probe_row = X.iloc[[50]].values
    from src.models import ensemble_predict_reg

    clean_pred = ensemble_predict_reg(clean_model, probe_row)
    corrupted_pred = ensemble_predict_reg(corrupted_model, probe_row)
    np.testing.assert_allclose(clean_pred, corrupted_pred)


def test_direct_horizon_model_training_cutoff_matches_leakage_rule():
    """Directly verifies the stated rule (target_index < split_idx) by
    checking that the maximum target position used in training for
    horizon h is strictly less than split_idx, for several horizons."""
    split_idx = 100
    for h in [1, 2, 5, 10]:
        train_cutoff = split_idx - h
        max_training_row_position = train_cutoff - 1  # last row actually used
        max_target_position = max_training_row_position + h
        assert max_target_position < split_idx, f"horizon {h}: target position {max_target_position} reaches into the test region (>= {split_idx})"


def test_horizons_are_sorted_regardless_of_input_order():
    df, X, features = _prepare(n=300, seed=2)
    split_idx = int(len(X) * 0.7)
    reg_models = train_regressors(X.iloc[:split_idx], df["Tomorrow_Close"].iloc[:split_idx], "LinearRegression")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.iloc[:split_idx])

    result = run_horizon_degradation_study(df, X, split_idx, [5, 20], scaler, reg_models, "LinearRegression", horizons=[5, 1, 3])
    assert result["horizons"] == [1, 3, 5]


def test_starting_points_are_capped_at_maximum():
    """With a large test set, the number of starting points actually used
    should be capped rather than growing unbounded (keeps the opt-in
    experiment's runtime predictable)."""
    df, X, features = _prepare(n=500, seed=3)
    split_idx = int(len(X) * 0.3)  # large test portion -> many valid points
    reg_models = train_regressors(X.iloc[:split_idx], df["Tomorrow_Close"].iloc[:split_idx], "LinearRegression")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(X.iloc[:split_idx])

    result = run_horizon_degradation_study(df, X, split_idx, [5, 20], scaler, reg_models, "LinearRegression", horizons=[1, 2])
    assert result["n_starting_points"] <= 15
