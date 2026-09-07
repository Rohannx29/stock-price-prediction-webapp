import numpy as np
import pandas as pd
import pytest

from src.feature_ablation import (
    CANDIDATE_FEATURE_COLUMNS,
    build_cumulative_groups,
    compute_candidate_features,
    run_ablation_study,
)
from src.indicators import choose_features, make_features


def _synthetic_df(n=250, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 150 + np.cumsum(rng.normal(0, 1.0, n))
    df = pd.DataFrame(
        {
            "Open": close + rng.normal(0, 0.3, n),
            "High": close + np.abs(rng.normal(0, 0.8, n)),
            "Low": close - np.abs(rng.normal(0, 0.8, n)),
            "Close": close,
            "Volume": rng.integers(1_000_000, 5_000_000, n),
        },
        index=dates,
    )
    return df


# ---------------- compute_candidate_features ----------------

def test_hl_range_is_nonnegative():
    df = _synthetic_df()
    out = compute_candidate_features(df)
    assert (out["HL_Range"] >= 0).all()


def test_oc_return_matches_manual_calc():
    df = pd.DataFrame({"Open": [100.0], "High": [105.0], "Low": [95.0], "Close": [102.0], "Volume": [1000]})
    out = compute_candidate_features(df)
    expected = (102.0 - 100.0) / 100.0
    assert out["OC_Return"].iloc[0] == pytest.approx(expected)


def test_lag_returns_shift_correctly():
    df = pd.DataFrame(
        {
            "Open": [100, 101, 102, 103, 104],
            "High": [101, 102, 103, 104, 105],
            "Low": [99, 100, 101, 102, 103],
            "Close": [100.0, 110.0, 121.0, 133.1, 146.41],  # +10% each day
            "Volume": [1000] * 5,
        }
    )
    out = compute_candidate_features(df)
    # Return[i] = pct change at i; Lag1_Return[i] should equal Return[i-1]
    np.testing.assert_allclose(out["Lag1_Return"].iloc[2:].values, out["Return"].iloc[1:-1].values)


def test_volume_zscore_no_nan():
    df = _synthetic_df()
    out = compute_candidate_features(df)
    assert not out["Volume_Zscore"].isna().any()


def test_candidate_features_do_not_mutate_input():
    df = _synthetic_df()
    original_columns = list(df.columns)
    compute_candidate_features(df)
    assert list(df.columns) == original_columns


# ---------------- build_cumulative_groups ----------------

def test_cumulative_groups_have_nondecreasing_feature_counts():
    df = _synthetic_df()
    df = make_features(df, [5, 20])
    groups = build_cumulative_groups(df)
    counts = [len(cols) for _, cols in groups]
    assert counts == sorted(counts)  # non-decreasing


def test_cumulative_groups_start_with_ohlcv_only():
    df = _synthetic_df()
    df = make_features(df, [5, 20])
    groups = build_cumulative_groups(df)
    first_name, first_cols = groups[0]
    assert first_name == "OHLCV only"
    assert set(first_cols) == {"Open", "High", "Low", "Volume"}


def test_cumulative_groups_last_group_includes_all_candidates():
    df = _synthetic_df()
    df = make_features(df, [5, 20])
    groups = build_cumulative_groups(df)
    last_name, last_cols = groups[-1]
    for candidate in CANDIDATE_FEATURE_COLUMNS:
        assert candidate in last_cols


def test_cumulative_groups_each_later_group_is_a_superset():
    df = _synthetic_df()
    df = make_features(df, [5, 20])
    groups = build_cumulative_groups(df)
    for i in range(1, len(groups)):
        prev_cols = set(groups[i - 1][1])
        curr_cols = set(groups[i][1])
        assert prev_cols.issubset(curr_cols)


# ---------------- run_ablation_study ----------------

def test_run_ablation_study_returns_one_result_per_group():
    df = _synthetic_df(n=250)
    df = make_features(df, [5, 20])
    features = choose_features(df)
    df["Tomorrow_Close"] = df["Close"].shift(-1)
    df = df.dropna(subset=features + ["Tomorrow_Close"])

    split_idx = int(len(df) * 0.8)
    X_train_index = df.index[:split_idx]
    X_test_index = df.index[split_idx:]
    y_price_train = df["Tomorrow_Close"].iloc[:split_idx]
    y_price_test = df["Tomorrow_Close"].iloc[split_idx:]

    results = run_ablation_study(df, X_train_index, X_test_index, y_price_train, y_price_test, "LinearRegression")

    expected_groups = build_cumulative_groups(df)
    assert len(results) == len(expected_groups)
    for r in results:
        assert "rmse" in r and "mape" in r and "n_features" in r
        assert r["rmse"] >= 0
        assert r["mape"] >= 0


def test_run_ablation_study_n_features_matches_group_definition():
    df = _synthetic_df(n=250)
    df = make_features(df, [5, 20])
    features = choose_features(df)
    df["Tomorrow_Close"] = df["Close"].shift(-1)
    df = df.dropna(subset=features + ["Tomorrow_Close"])

    split_idx = int(len(df) * 0.8)
    X_train_index = df.index[:split_idx]
    X_test_index = df.index[split_idx:]
    y_price_train = df["Tomorrow_Close"].iloc[:split_idx]
    y_price_test = df["Tomorrow_Close"].iloc[split_idx:]

    results = run_ablation_study(df, X_train_index, X_test_index, y_price_train, y_price_test, "LinearRegression")
    expected_groups = build_cumulative_groups(df)

    for result, (name, cols) in zip(results, expected_groups):
        assert result["group"] == name
        assert result["n_features"] == len(cols)
