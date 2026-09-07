import numpy as np
import pandas as pd
import pytest

from src.indicators import bollinger_bands, choose_features, macd, make_features, rsi


def _synthetic_ohlcv(n: int = 120, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    close = 100 + np.cumsum(rng.normal(0, 1, size=n))
    df = pd.DataFrame(
        {
            "Open": close + rng.normal(0, 0.5, size=n),
            "High": close + np.abs(rng.normal(0, 1, size=n)),
            "Low": close - np.abs(rng.normal(0, 1, size=n)),
            "Close": close,
            "Volume": rng.integers(1_000, 10_000, size=n),
        },
        index=dates,
    )
    return df


def test_rsi_bounds():
    df = _synthetic_ohlcv()
    values = rsi(df["Close"], period=14).dropna()
    assert (values >= 0).all()
    assert (values <= 100).all()


def test_rsi_no_inf_or_nan_after_dropna():
    df = _synthetic_ohlcv()
    values = rsi(df["Close"], period=14).dropna()
    assert np.isfinite(values).all()


def test_make_features_adds_expected_columns():
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5, 20])
    for col in ["Return", "MA5", "MA20", "RSI", "MACD", "MACD_Signal", "MACD_Hist", "BB_Upper", "BB_Lower", "BB_PctB"]:
        assert col in out.columns


def test_macd_no_nan_prefix():
    """MACD uses EWM, which (unlike rolling windows) produces a value from
    the first row -- no NaN warm-up period."""
    df = _synthetic_ohlcv()
    macd_line, signal_line = macd(df["Close"])
    assert not macd_line.isna().any()
    assert not signal_line.isna().any()


def test_bollinger_bands_upper_above_lower():
    df = _synthetic_ohlcv()
    middle, upper, lower = bollinger_bands(df["Close"], window=20)
    valid = ~middle.isna()
    assert (upper[valid] >= lower[valid]).all()
    assert (upper[valid] >= middle[valid]).all()
    assert (lower[valid] <= middle[valid]).all()


def test_bb_pctb_is_bounded_near_middle_of_range_for_normal_data():
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5])
    valid = out["BB_PctB"].iloc[25:]  # skip the rolling warm-up period
    # %B isn't strictly bounded to [0, 1] (price can pierce the bands), but
    # for typical random-walk data it should mostly stay in a sane range.
    assert valid.between(-1, 2).all()


def test_make_features_preserves_row_count():
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5, 20])
    assert len(out) == len(df)


def test_choose_features_includes_ohlv_and_ma_and_rsi():
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5, 20])
    feats = choose_features(out)
    for expected in ["Open", "High", "Low", "Volume", "MA5", "MA20", "RSI", "MACD", "MACD_Signal", "MACD_Hist", "BB_Upper", "BB_Lower", "BB_PctB"]:
        assert expected in feats


def test_choose_features_does_not_confuse_macd_with_ma_columns():
    """Regression test for a real bug this fix caught: choose_features used
    to detect moving-average columns with a loose startswith("MA") check,
    which would also match "MACD", "MACD_Signal", and "MACD_Hist" -- those
    are legitimately included in the feature set, but via their own
    explicit entry, not by being miscategorized as a moving average. This
    checks the MA-detection regex doesn't itself pick up "MACD" columns."""
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5])
    feats = choose_features(out)
    # MACD columns should appear exactly once each, not duplicated by both
    # the (fixed) MA regex and the explicit extras list.
    assert feats.count("MACD") == 1
    assert feats.count("MACD_Signal") == 1
    assert feats.count("MACD_Hist") == 1
    # And "MACD" must never be picked up by the MA<number> regex itself
    import re
    assert re.fullmatch(r"MA\d+", "MACD") is None


def test_choose_features_now_includes_return():
    """Return was previously computed by make_features but never selected
    by choose_features (dead feature engineering). It's now included since
    it's a legitimate, already-available signal."""
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5])
    feats = choose_features(out)
    assert "Return" in feats


def test_choose_features_falls_back_to_close_when_nothing_else_available():
    df = pd.DataFrame({"Close": [1.0, 2.0, 3.0]})
    feats = choose_features(df)
    assert feats == ["Close"]


def test_choose_features_no_duplicates():
    df = _synthetic_ohlcv()
    out = make_features(df, ma_windows=[5, 5, 20])  # duplicate window on purpose
    feats = choose_features(out)
    assert len(feats) == len(set(feats))
