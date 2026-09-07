"""
Streamlit application integration tests (AppTest-based).

Unlike the other test files, these exercise the actual running app.py
script end-to-end (with yfinance mocked), catching bugs that only exist in
how the pieces are WIRED TOGETHER -- individual src/ functions can each be
correct in isolation while app.py still combines them incorrectly. This
file specifically exists because that's exactly how the P0 "latest
observation" bug happened: every function involved was individually
correct, but app.py's own dataframe overwrote a variable in a way that
silently discarded real data.
"""
import numpy as np
import pandas as pd
import pytest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


def _synthetic_daily_df(n=300, seed=0, latest_close=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-01", periods=n)
    close = 150 + np.cumsum(rng.normal(0, 1.0, n))
    if latest_close is not None:
        close[-1] = latest_close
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


# ---------------- P0: latest observation must not be lost ----------------

def test_swing_forecast_uses_true_latest_observation_not_penultimate():
    """P0 regression test: production forecasting must use the TRUE latest
    observed market row, not the second-to-last row that survives the
    target-based dropna(). Constructs data where the difference is
    impossible to miss (deep-blend price vs. an obvious 500) and checks
    the forecast's own synthesized starting point directly, rather than
    inferring correctness from downstream numbers alone."""
    fake_df = _synthetic_daily_df(latest_close=500.0)
    penultimate_close = fake_df["Close"].iloc[-2]
    latest_close = fake_df["Close"].iloc[-1]
    assert abs(latest_close - penultimate_close) > 300  # sanity: unmistakably different

    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKA").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=90)
        assert not at.exception

        results = at.session_state["results"]
        feature_df = results["feature_df"]
        df_extended = results["df_extended"]

        # feature_df must retain the true latest observation...
        assert feature_df["Close"].iloc[-1] == pytest.approx(latest_close)

        # ...and the forecast's first synthesized row must be seeded from
        # it, not from the penultimate (target-bearing) row.
        first_synthetic_row = df_extended.iloc[len(feature_df)]
        assert first_synthetic_row["Open"] == pytest.approx(latest_close)
        assert first_synthetic_row["Open"] != pytest.approx(penultimate_close)


def test_supervised_df_correctly_excludes_only_the_targetless_final_row():
    """The flip side of the same fix: the SUPERVISED dataframe (used for
    training/evaluation) should still legitimately exclude the final row
    (it has no target), while feature_df should have exactly one more row
    than it. Getting this balance wrong in either direction is a bug --
    either the latest row goes missing everywhere (the original bug) or it
    incorrectly gets a fabricated target and pollutes training."""
    fake_df = _synthetic_daily_df()
    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKB").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=90)
        assert not at.exception

        results = at.session_state["results"]
        feature_df = results["feature_df"]
        supervised_df = results["df"]

        assert len(feature_df) == len(supervised_df) + 1
        assert feature_df.index[-1] not in supervised_df.index
        # every row of supervised_df should also be in feature_df
        assert supervised_df.index.isin(feature_df.index).all()


def test_intraday_beyond_data_uses_true_latest_bar():
    """Same P0 fix, intraday path: a timestamp beyond the fetched data
    must use feature_df's true latest bar for the one-step-ahead
    prediction, not the supervised data's penultimate bar. Verifies this
    via the actual timestamp cited in the prediction note, rather than the
    model's output value -- an intentionally extreme synthetic input can
    legitimately produce a wild (even nonsensical) linear extrapolation,
    which would be a fact about model behavior, not about whether the
    correct INPUT row was used."""
    rng = np.random.default_rng(1)
    n = 400
    dates = pd.date_range("2024-06-01 09:30", periods=n, freq="5min")
    close = 100 + np.cumsum(rng.normal(0, 0.3, n))
    close[-1] = 999.0  # unmistakable latest bar
    fake_df = pd.DataFrame(
        {"Open": close, "High": close + 0.5, "Low": close - 0.5, "Close": close, "Volume": rng.integers(10000, 50000, n)},
        index=dates,
    )

    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKC").run(timeout=60)
        at.button[0].click().run(timeout=90)  # default intraday date/time is "now", far beyond this fake data
        assert not at.exception

        results = at.session_state["results"]
        true_latest_ts = results["feature_df"].index[-1]
        assert results["feature_df"]["Close"].iloc[-1] == pytest.approx(999.0)
        # The prediction note must cite the TRUE latest bar's timestamp as
        # the one used, confirming the correct row was fed to the model
        # (regardless of what the model then does with that input).
        assert str(true_latest_ts) in results["prediction_note"]
        assert "beyond the most recently fetched bar" in results["prediction_note"]


# ---------------- Main prediction flow ----------------

def test_main_prediction_flow_swing_produces_output():
    fake_df = _synthetic_daily_df()
    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKD").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=90)
        assert not at.exception
        assert len(at.header) == 6  # Prediction/Accuracy/Charts/Data/Download tab headers rendered
        assert "results" in at.session_state


def test_main_prediction_flow_intraday_produces_output():
    fake_df = _synthetic_daily_df()
    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKE").run(timeout=60)
        at.button[0].click().run(timeout=90)
        assert not at.exception
        assert "results" in at.session_state


# ---------------- Experiment persistence ----------------

def test_all_four_experiments_persist_across_each_other_and_download():
    fake_df = _synthetic_daily_df()
    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKF").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=90)

        for label in [
            "Run cross-validation check",
            "Run target formulation experiment",
            "Run feature ablation study",
            "Run forecasting methodology comparison",
        ]:
            btn = [b for b in at.button if b.label == label][0]
            btn.click().run(timeout=120)
            assert not at.exception, f"exception after clicking {label}"

        dl_btn = [b for b in at.download_button if "processed" in b.label][0]
        dl_btn.click().run(timeout=60)
        assert not at.exception

        markdown_text = " | ".join(str(m.value) for m in at.markdown)
        assert "fold" in markdown_text.lower()
        assert "Stationarity" in markdown_text
        has_ablation = any("OHLCV" in str(s.value) for s in at.success) or any("OHLCV" in str(w.value) for w in at.warning)
        assert has_ablation
        has_horizon = any("horizon" in str(s.value).lower() for s in at.success) or any("horizon" in str(i.value).lower() for i in at.info)
        assert has_horizon


# ---------------- State reset ----------------

def test_fresh_run_prediction_clears_stale_experiment_results():
    fake_df = _synthetic_daily_df()
    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKG").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=90)

        cv_btn = [b for b in at.button if b.label == "Run cross-validation check"][0]
        cv_btn.click().run(timeout=90)
        assert "cv_results" in at.session_state and at.session_state["cv_results"] is not None

        run_btn = [b for b in at.button if b.label == "Run Prediction"][0]
        run_btn.click().run(timeout=90)
        assert at.session_state["cv_results"] is None


# ---------------- Error paths ----------------

def test_empty_data_shows_error_not_crash():
    empty_df = pd.DataFrame()
    with patch("src.data_loader.yf.download", return_value=empty_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKH").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=60)
        assert not at.exception
        assert any("No daily data found" in str(e.value) for e in at.error)


def test_insufficient_rows_shows_error_not_crash():
    tiny_df = _synthetic_daily_df(n=5)
    with patch("src.data_loader.yf.download", return_value=tiny_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKI").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=60)
        assert not at.exception
        assert len(at.error) > 0


def test_missing_close_column_shows_error_not_crash():
    bad_df = pd.DataFrame({"Open": [1, 2, 3]}, index=pd.bdate_range("2024-01-01", periods=3))
    with patch("src.data_loader.yf.download", return_value=bad_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKJ").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        at.button[0].click().run(timeout=60)
        assert not at.exception
        assert any("does not contain a 'Close' column" in str(e.value) for e in at.error)


def test_no_ma_selection_shows_error_not_crash():
    fake_df = _synthetic_daily_df()
    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKK").run(timeout=60)
        ma_widget = at.multiselect[0]
        ma_widget.set_value([]).run(timeout=60)
        at.button[0].click().run(timeout=60)
        assert not at.exception
        assert any("at least one Moving Average" in str(e.value) for e in at.error)


# ---------------- Weekend/holiday future-date semantics ----------------

def test_weekend_default_forecast_moves_forward_not_backward():
    """Phase-5 regression: a future-looking predict_date landing on a
    non-trading day must resolve FORWARD to the next session, never
    backward into the past (which would silently turn a forecast into a
    historical query). Uses data ending on a Friday and requests the
    following Saturday explicitly."""
    dates = pd.bdate_range(end="2024-01-05", periods=250)  # ends on a Friday
    rng = np.random.default_rng(2)
    close = 150 + np.cumsum(rng.normal(0, 1.0, len(dates)))
    fake_df = pd.DataFrame(
        {"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": rng.integers(1_000_000, 5_000_000, len(dates))},
        index=dates,
    )

    with patch("src.data_loader.yf.download", return_value=fake_df):
        at = AppTest.from_file(str(Path(__file__).parent.parent / "app.py"))
        at.run(timeout=60)
        at.text_input[0].set_value("TICKL").run(timeout=60)
        at.radio[0].set_value("Swing / Positional Trading").run(timeout=60)
        predict_widget = [d for d in at.date_input if d.label == "Predict for date"][0]
        predict_widget.set_value(pd.Timestamp("2024-01-06").date())  # the Saturday right after
        at.button[0].click().run(timeout=90)
        assert not at.exception

        info_msgs = [i.value for i in at.info]
        assert any("next trading session" in m for m in info_msgs)
        assert not any("preceding trading day" in m for m in info_msgs)

        results = at.session_state["results"]
        assert "Forecast" in results["prediction_note"]  # must be a forecast, not a historical estimate
