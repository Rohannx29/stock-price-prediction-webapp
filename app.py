# app.py
"""
Streamlit entry point for the Stock Price & Trend Prediction dashboard.

This file is intentionally limited to UI wiring and orchestration. Data
acquisition, feature engineering, model training, and forecasting logic
live in the src/ package so they can be tested and reused independently
of Streamlit.

Architecture note: clicking "Run Prediction" computes results and stores
them in st.session_state["results"]; the tabs below are then rendered from
that persisted state, rather than from local variables inside the
"if run_button:" block. This matters because *any* Streamlit button click
(including the Download buttons and the cross-validation check button
inside the tabs) triggers a full script rerun in which "Run Prediction"
itself was NOT clicked — with results held only in local variables, that
rerun would render nothing at all, silently blanking the whole results
section. Persisting to session_state is what lets those in-tab buttons
work without discarding the current results.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from datetime import timedelta
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

from src.calendar_utils import (
    is_trading_day,
    next_or_same_trading_day,
    now_in_market_tz,
    previous_trading_day,
    trading_days_between,
)
from src.data_loader import (
    download_daily,
    download_intraday,
    normalize_timezone,
    standardize_columns,
)
from src.cross_validation import summarize_cv_results, time_series_cv_regression
from src.evaluation import (
    classification_metrics,
    classify_sample_membership,
    majority_class_baseline,
    naive_persistence_prediction,
    persistence_direction_baseline,
    regression_metrics,
    safe_relative_improvement,
)
from src.feature_ablation import run_ablation_study
from src.forecasting import iterative_forecast_daily
from src.horizon_study import run_horizon_degradation_study
from src.indicators import choose_features, make_features
from src.lookup import nearest_row_at_or_before
from src.walk_forward import train_asof_models
from src.models import (
    HAS_XGB,
    ensemble_predict_clf,
    ensemble_predict_proba,
    ensemble_predict_reg,
    train_classifiers,
    train_regressors,
)
from src.target_experiment import run_target_experiment

# ---------------- Page config ----------------
st.set_page_config(page_title="Stock Prediction Dashboard", layout="wide")
st.title("📈 Stock Price & Trend Prediction")

# ---------------- Sidebar (Beginner UX) -------------
st.sidebar.header("Inputs")

# Widget defaults use the market's own timezone (America/New_York), not the
# server's local time -- see src/calendar_utils.py::now_in_market_tz for why
# this matters (a UTC-hosted server's naive "now" can be off by several
# hours, which would show a default "Intraday time" implying the market
# had already closed when it was, in reality, still open).
_market_now = now_in_market_tz()

ticker = st.sidebar.text_input("Ticker (e.g. AAPL, INFY)", value="AAPL", key="ticker_in")
start_date = st.sidebar.date_input("Start date", pd.to_datetime("2020-01-01"), key="start_in")
end_date = st.sidebar.date_input("End date", _market_now.date(), key="end_in")

ma_choices = st.sidebar.multiselect("Moving averages (periods)", [5, 10, 20, 50, 100], default=[5, 20, 50], key="ma")

trade_type = st.sidebar.radio("Trading style", ["Scalping / Intraday Trading", "Swing / Positional Trading"], index=0)

# Trade Type Specific Inputs
if trade_type == "Scalping / Intraday Trading":
    intraday_date = st.sidebar.date_input("Intraday date", _market_now.date(), key="intraday_date")
    intraday_time = st.sidebar.time_input("Intraday time (HH:MM, market/US-Eastern time)", _market_now.time(), key="intraday_time")
    intraday_interval = st.sidebar.selectbox("Intraday interval", ["1m", "2m", "5m", "15m", "30m", "60m"], index=2)
else:
    default_predict_date = _market_now.date() + timedelta(days=1)
    predict_date = st.sidebar.date_input("Predict for date", default_predict_date, key="predict_date")
    max_days = 30


# ---------------- Sidebar (Advanced UX) -------------
with st.sidebar.expander("⚙️ Advanced Options"):
    st.markdown("##### Model Selection & Split")

    regressor_options = ["Ensemble (All Models)"] + ["LinearRegression", "RandomForest"]
    if HAS_XGB:
        regressor_options.append("XGBoost")
    regressor_choice = st.selectbox("Price Prediction Model", regressor_options, index=0, key="adv_regressor")

    classifier_options = ["Ensemble (All Models)"] + ["LogisticRegression", "RandomForest"]
    if HAS_XGB:
        classifier_options.append("XGBoost")
    classifier_choice = st.selectbox("Trend Prediction Model", classifier_options, index=0, key="adv_classifier")

    split_ratio = st.slider("Train set proportion", 0.6, 0.95, 0.8, 0.05, key="adv_split_ratio")

# Global variables for model logic
REGRESSOR_SELECTION = regressor_choice
CLASSIFIER_SELECTION = classifier_choice
SPLIT_RATIO = split_ratio

run_button = st.sidebar.button("Run Prediction")


# ---------------- Cached data access ----------------
# Wrapping the (Streamlit-agnostic) src.data_loader functions here, rather
# than inside src/, keeps that module free of Streamlit dependencies while
# still avoiding a fresh network round-trip to Yahoo Finance on every click.
# TTLs are short intentionally: intraday data can update within minutes,
# and this is meant to smooth out repeated clicks during a session, not to
# serve long-stale data.
@st.cache_data(ttl=60, show_spinner=False)
def cached_download_intraday(ticker: str, interval: str, period: str = "7d"):
    return download_intraday(ticker, interval, period)


@st.cache_data(ttl=900, show_spinner=False)
def cached_download_daily(ticker: str, start, end):
    return download_daily(ticker, start, end)


# ------------- Compute (runs only on "Run Prediction" click) -------------
if run_button:
    if not ma_choices:
        st.error("Please select at least one Moving Average period.")
        st.stop()

    with st.spinner("Fetching data and computing predictions..."):

        # --- Data Fetching and Preprocessing ---

        if trade_type == "Scalping / Intraday Trading":
            interval = intraday_interval
            target_dt = pd.Timestamp.combine(intraday_date, intraday_time)
            target_col = "Next_Close"

            try:
                raw = cached_download_intraday(ticker, interval)
            except Exception as e:
                st.error(f"Error downloading intraday data: {e}")
                st.stop()

            if raw.empty:
                st.error("No intraday data found for ticker/interval.")
                st.stop()

            raw = standardize_columns(raw)
            if 'Close' not in raw.columns:
                 st.error("Downloaded intraday data does not contain a 'Close' column after standardization. Aborting.")
                 st.stop()
            raw = normalize_timezone(raw)

            df = raw.copy()
            df = make_features(df, ma_choices)
            df[target_col] = df["Close"].shift(-1)

            features = choose_features(df)

            # feature_df: every row where features + Close are valid,
            # REGARDLESS of whether a supervised target exists. This is
            # what production inference ("the latest observed bar") must
            # reference. The true latest row's target is legitimately NaN
            # (there's no "next" bar yet) -- that must exclude it from
            # SUPERVISED training/evaluation, but must never cause it to
            # disappear from view entirely. Previously, `df` was
            # overwritten by the target-based dropna below, so anything
            # downstream that read "the latest observation" from `df` was
            # silently reading the SECOND-TO-LAST real bar instead of the
            # true latest one. See CHANGELOG for the fix and its tests.
            feature_required_cols = features + ["Close"]
            feature_df = df.dropna(subset=feature_required_cols).copy()

            if len(feature_df) < 10:
                st.error("Not enough intraday rows after preprocessing and cleaning.")
                st.stop()

            # Supervised data: rows where the target ALSO exists -- used
            # for training, evaluation, walk-forward, and every experiment
            # that needs a genuine (X, y) pair. The most recent row is
            # correctly excluded here; that's expected, not a bug.
            required_cols = features + [target_col, "Close"]
            df = feature_df.dropna(subset=[target_col]).copy()

            if len(df) < 10:
                st.error("Not enough intraday rows with a valid target after preprocessing.")
                st.stop()

            X = df[features]
            y_price = df[target_col]
            y_trend = (df[target_col].values > df["Close"].values).astype(int)

            # Determine feature row for the immediate prediction target.
            # Two different searches serve two different purposes:
            # - Whether this is a genuine forecast (beyond the TRUE latest
            #   observed bar) must reference feature_df, which includes
            #   that bar even though it has no supervised target yet.
            # - A historical (in-range) query needs a row from the
            #   SUPERVISED data (X), since walk-forward retraining needs a
            #   valid target-bearing training set aligned to that row.
            #
            # Note construction is deferred to the "Final Prediction
            # Calculation" section below, since it now depends on split_idx
            # (to classify in-sample vs out-of-sample) and on which model
            # set (evaluation vs production) actually produced the result —
            # neither of which exists yet at this point in the pipeline.
            intraday_beyond_data = target_dt > feature_df.index[-1]

            if intraday_beyond_data:
                last_feat_row = feature_df[features].iloc[[-1]]
                matched_ts = last_feat_row.index[-1]
                out_of_range_before_data = False
            else:
                last_feat_row, out_of_range_before_data = nearest_row_at_or_before(X, target_dt)
                matched_ts = last_feat_row.index[-1]

        else: # Swing / Positional Trading
            target_col = "Tomorrow_Close"

            try:
                raw = cached_download_daily(ticker, start_date, end_date)
            except Exception as e:
                st.error(f"Error downloading daily data: {e}")
                st.stop()

            if raw.empty:
                st.error("No daily data found.")
                st.stop()

            raw = standardize_columns(raw)
            if 'Close' not in raw.columns:
                 st.error("Downloaded daily data does not contain a 'Close' column after standardization. Aborting.")
                 st.stop()
            raw = normalize_timezone(raw)

            df = raw.copy()
            df = make_features(df, ma_choices)
            df[target_col] = df["Close"].shift(-1)

            features = choose_features(df)

            # feature_df / supervised split -- see the identical comment in
            # the intraday branch above for the rationale.
            feature_required_cols = features + ["Close"]
            feature_df = df.dropna(subset=feature_required_cols).copy()

            if len(feature_df) < 10:
                st.error("Not enough daily rows after preprocessing and cleaning.")
                st.stop()

            required_cols = features + [target_col]
            df = feature_df.dropna(subset=[target_col]).copy()

            if len(df) < 10:
                st.error("Not enough daily rows with a valid target after preprocessing.")
                st.stop()

            X = df[features]
            y_price = df[target_col]
            y_trend = (df[target_col] > df["Close"]).astype(int)

        # --- Model Training and Splitting ---

        split_idx = int(len(X) * SPLIT_RATIO)

        X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
        y_train_price, y_test_price = y_price.iloc[:split_idx], y_price.iloc[split_idx:]

        # Fit the scaler on the training split ONLY, then apply it to both
        # splits. Fitting on the full dataset (train+test) before splitting
        # would leak test-period statistics (mean/variance) into the scaled
        # training features used by Logistic Regression — this ordering
        # avoids that.
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # Align y_trend with the train/test split indices
        y_trend = pd.Series(y_trend, index=X.index)
        y_train_trend, y_test_trend = y_trend.iloc[:split_idx], y_trend.iloc[split_idx:]

        # Train models
        reg_models = train_regressors(X_train, y_train_price, REGRESSOR_SELECTION)

        can_train_clf = len(np.unique(y_train_trend)) >= 2
        clf_models = train_classifiers(X_train, y_train_trend, X_train_scaled, CLASSIFIER_SELECTION) if can_train_clf else []

        # Ensemble predictions on test set
        preds_price_test = ensemble_predict_reg(reg_models, X_test)
        preds_trend_test = ensemble_predict_clf(clf_models, X_raw=X_test.values, X_scaled=X_test_scaled) if clf_models and len(X_test) > 0 else np.array([])

        # Metrics
        if len(y_test_price) > 0:
            model_metrics = regression_metrics(y_test_price, preds_price_test)
            rmse_test, mape_test = model_metrics["rmse"], model_metrics["mape"]

            # Naive "no change" baseline (predict next Close = current Close),
            # reported alongside the model so its accuracy can be judged
            # against something other than itself. See README "Known
            # Limitations" — this was previously missing entirely.
            naive_pred_test = naive_persistence_prediction(df, y_test_price.index, price_col="Close")
            naive_metrics = regression_metrics(y_test_price, naive_pred_test)
            naive_rmse_test, naive_mape_test = naive_metrics["rmse"], naive_metrics["mape"]
        else:
            rmse_test, mape_test = np.nan, np.nan
            naive_pred_test = np.array([])
            naive_rmse_test, naive_mape_test = np.nan, np.nan

        # Classification metrics + baselines. Mirrors the regression
        # baseline treatment above: raw trend accuracy alone doesn't show
        # whether the model beats something extremely simple. Two
        # baselines are computed from TRAINING labels/data only (never the
        # test set): majority-class (always guess the more common trend)
        # and persistence-direction (predict tomorrow repeats the most
        # recently OBSERVED direction).
        if len(preds_trend_test) > 0:
            try:
                clf_proba_test = ensemble_predict_proba(clf_models, X_raw=X_test.values, X_scaled=X_test_scaled)
            except Exception:
                clf_proba_test = None  # ROC-AUC will simply be omitted below
            model_clf_metrics = classification_metrics(y_test_trend, preds_trend_test, y_proba=clf_proba_test)

            majority_baseline_preds = majority_class_baseline(y_train_trend, len(y_test_trend))
            majority_clf_metrics = classification_metrics(y_test_trend, majority_baseline_preds)

            persistence_baseline_preds = persistence_direction_baseline(df, y_test_trend.index, return_col="Return")
            persistence_clf_metrics = classification_metrics(y_test_trend, persistence_baseline_preds)
        else:
            model_clf_metrics = None
            majority_clf_metrics = None
            persistence_clf_metrics = None

        acc_test = model_clf_metrics["accuracy"] if model_clf_metrics else None

        # --- Production models: trained on ALL available historical data ---
        # The models above (reg_models/clf_models, fit on X_train only) exist
        # so rmse_test/mape_test/acc_test/the confusion matrix reflect a
        # genuine held-out evaluation -- they must never be retrained on
        # X_test, or the reported metrics would stop meaning anything.
        #
        # But those same eval-only models were previously ALSO used to
        # produce the actual displayed forecast for a genuine future date
        # (beyond all fetched data) -- silently discarding the most recent
        # ~(1-SPLIT_RATIO) of available history from the model that matters
        # most for a real forward-looking prediction. There's no leakage
        # concern in retraining on all of X for this purpose: every row in
        # X is already-observed historical data relative to "now" (today's
        # actual date), regardless of where the eval split happened to fall.
        #
        # So: a second model set is trained here on the full X/y_price/
        # y_trend, used ONLY for genuine future forecasts (never for the
        # Accuracy tab, never for historical/in-sample-vs-out-of-sample
        # results below, which intentionally keep using the eval-only
        # models so their accuracy stays comparable to what's reported).
        prod_scaler = StandardScaler()
        X_prod_scaled = prod_scaler.fit_transform(X)
        prod_reg_models = train_regressors(X, y_price, REGRESSOR_SELECTION)
        can_train_prod_clf = len(np.unique(y_trend)) >= 2
        prod_clf_models = train_classifiers(X, y_trend, X_prod_scaled, CLASSIFIER_SELECTION) if can_train_prod_clf else []

        # --- Final Prediction Calculation ---

        df_extended = None  # only set for a Swing future-date forecast

        if trade_type == "Scalping / Intraday Trading":
            last_feat = last_feat_row.values

            if intraday_beyond_data:
                # Genuine near-future prediction (beyond all fetched data):
                # use the production model (trained on all available
                # history), not the eval-only model.
                last_feat_scaled = prod_scaler.transform(last_feat)
                result_pred_price = float(ensemble_predict_reg(prod_reg_models, last_feat)[0])
                result_pred_trend = int(ensemble_predict_clf(prod_clf_models, X_raw=last_feat, X_scaled=last_feat_scaled)[0]) if prod_clf_models else 0

                prediction_note = (
                    f"Requested timestamp `{target_dt}` is beyond the most recently fetched bar "
                    f"(`{feature_df.index[-1]}`). Showing the one-step-ahead prediction from the most "
                    "recent available bar using a production model retrained on all available "
                    "history (not the evaluation model behind the Accuracy tab) — intraday mode "
                    "only ever predicts a single step ahead, so this is not a genuine forecast "
                    "out to your requested time."
                )
            else:
                # In-range historical lookup: attempt a genuine walk-forward
                # ("as-of") retrain using only data strictly before this
                # bar's position, so the result reflects what a model
                # trained up to that exact point in time would have said —
                # not a model that may have seen data through the fixed
                # evaluation split_idx regardless of whether that's before
                # or after the queried date. Falls back to the eval model
                # (with an in-sample/out-of-sample label) only when there's
                # too little prior history for a meaningful walk-forward fit.
                position = X.index.get_loc(matched_ts)
                asof = train_asof_models(X, y_price, y_trend, position, REGRESSOR_SELECTION, CLASSIFIER_SELECTION)

                if asof is not None:
                    last_feat_scaled = asof["scaler"].transform(last_feat)
                    result_pred_price = float(ensemble_predict_reg(asof["reg_models"], last_feat)[0])
                    result_pred_trend = int(ensemble_predict_clf(asof["clf_models"], X_raw=last_feat, X_scaled=last_feat_scaled)[0]) if asof["clf_models"] else 0
                    walk_forward_note = (
                        f"genuine walk-forward historical estimate: a model retrained using only "
                        f"the {asof['n_train_rows']} bars strictly before this one (never seeing "
                        f"this bar or any later data)."
                    )
                else:
                    last_feat_scaled = scaler.transform(last_feat)
                    result_pred_price = float(ensemble_predict_reg(reg_models, last_feat)[0])
                    result_pred_trend = int(ensemble_predict_clf(clf_models, X_raw=last_feat, X_scaled=last_feat_scaled)[0]) if clf_models else 0

                    membership = classify_sample_membership(matched_ts, X.index, split_idx)
                    walk_forward_note = (
                        "not enough prior history for a genuine walk-forward retrain, so this "
                        "uses the evaluation model instead, and " + (
                            "this bar's data was held out from that model's training (test "
                            "split), so it's still a genuine out-of-sample result."
                            if membership == "out_of_sample"
                            else
                            "this bar's data was part of that model's training set (in-sample) "
                            "rather than a genuine held-out result."
                        )
                    )

                if out_of_range_before_data:
                    prediction_note = (
                        f"Requested timestamp `{target_dt}` is earlier than the available data "
                        f"(data starts at `{X.index[0]}`). Showing the one-step-ahead estimate "
                        f"using the earliest available bar (`{matched_ts}`) instead — this is a "
                        f"{walk_forward_note}"
                    )
                elif matched_ts == target_dt:
                    prediction_note = (
                        f"Historical estimate as of `{matched_ts}`: this is a "
                        f"{walk_forward_note}"
                    )
                else:
                    prediction_note = (
                        f"No bar exists exactly at `{target_dt}`, so the closest prior bar "
                        f"(`{matched_ts}`) was used. This is a {walk_forward_note}"
                    )

            df_for_display = feature_df.copy()
            target_date_display = target_dt

        else: # Swing / Positional Trading
            target_date = pd.to_datetime(predict_date).normalize()
            last_index = feature_df.index[-1].normalize()

            if not is_trading_day(target_date):
                if target_date > last_index:
                    # Future-looking request landing on a non-trading day:
                    # move FORWARD to the next valid session. Adjusting
                    # backward here would silently convert an intended
                    # forecast into a historical query for a day that's
                    # already happened -- e.g. the default "tomorrow"
                    # landing on a Saturday must resolve to the following
                    # Monday, not snap back to Friday. See CHANGELOG.
                    adjusted_date = next_or_same_trading_day(target_date)
                    st.info(
                        f"`{target_date.date()}` is a weekend or a market holiday, not a trading day. "
                        f"Showing the forecast for the next trading session, `{adjusted_date.date()}`, instead."
                    )
                else:
                    # Historical (at-or-before) request: move BACKWARD to
                    # the last session that had actually happened by then.
                    adjusted_date = previous_trading_day(target_date)
                    st.info(
                        f"`{target_date.date()}` is a weekend or a market holiday, not a trading day. "
                        f"Showing the estimate for the preceding trading day, `{adjusted_date.date()}`, instead."
                    )
                target_date = adjusted_date

            target_date_display = target_date

            if target_date <= last_index:
                # Direct prediction on a past/current date (using last available features).
                # nearest_row_at_or_before() fixes the same out-of-range fallback bug
                # noted in the intraday branch above.
                normalized_idx = X.index.normalize()
                feat_row, out_of_range_before_data = nearest_row_at_or_before(
                    X, target_date, normalized_index=normalized_idx
                )
                matched_date = feat_row.index[-1].normalize()

                # Attempt a genuine walk-forward ("as-of") retrain using
                # only data strictly before this trading day's position, so
                # the result reflects what a model trained up to that exact
                # point in time would have said. Falls back to the eval
                # model (with an in-sample/out-of-sample label) only when
                # there's too little prior history for a meaningful
                # walk-forward fit.
                position = X.index.get_loc(feat_row.index[-1])
                asof = train_asof_models(X, y_price, y_trend, position, REGRESSOR_SELECTION, CLASSIFIER_SELECTION)

                last_feat = feat_row.values
                df_for_display = feature_df.copy()

                if asof is not None:
                    last_feat_scaled = asof["scaler"].transform(last_feat)
                    result_pred_price = float(ensemble_predict_reg(asof["reg_models"], last_feat)[0])
                    result_pred_trend = int(ensemble_predict_clf(asof["clf_models"], X_raw=last_feat, X_scaled=last_feat_scaled)[0]) if asof["clf_models"] else 0
                    walk_forward_note = (
                        f"genuine walk-forward historical estimate: a model retrained using "
                        f"only the {asof['n_train_rows']} trading days strictly before this one "
                        "(never seeing this day or any later data)."
                    )
                else:
                    last_feat_scaled = scaler.transform(last_feat)
                    result_pred_price = float(ensemble_predict_reg(reg_models, last_feat)[0])
                    result_pred_trend = int(ensemble_predict_clf(clf_models, X_raw=last_feat, X_scaled=last_feat_scaled)[0]) if clf_models else 0

                    membership = classify_sample_membership(feat_row.index[-1], X.index, split_idx)
                    walk_forward_note = (
                        "not enough prior history for a genuine walk-forward retrain, so this "
                        "uses the evaluation model instead, and " + (
                            "this trading day's data was held out from that model's training "
                            "(test split), so it's still a genuine out-of-sample result."
                            if membership == "out_of_sample"
                            else
                            "this trading day's data was part of that model's training set "
                            "(in-sample) rather than a genuine held-out result."
                        )
                    )

                if out_of_range_before_data:
                    prediction_note = (
                        f"Requested date `{target_date.date()}` is earlier than the available "
                        f"data (data starts at `{X.index[0].date()}`). Showing the estimate "
                        f"using the earliest available trading day (`{matched_date.date()}`) "
                        f"instead — this is a {walk_forward_note}"
                    )
                else:
                    prediction_note = (
                        f"Historical estimate as of `{matched_date.date()}` (the closest "
                        f"available trading day at or before your requested date): this is a "
                        f"{walk_forward_note}"
                    )

            else:
                # Iterative forecast (future date). Horizon is counted in
                # actual NYSE trading days (see src/calendar_utils.py) so it
                # lines up with how iterative_forecast_daily now advances one
                # trading day per step, skipping both weekends and market
                # holidays, rather than one raw calendar day.
                days_ahead = trading_days_between(last_index, target_date)
                if days_ahead > max_days:
                    st.warning(f"Forecast horizon limited to {max_days} trading days. Using {max_days} trading days ahead instead.")
                    days_ahead = max_days

                # Production models (trained on ALL available history,
                # including the eval split held back above) are used here,
                # not the eval-only models -- a genuine future forecast
                # should draw on every available data point, not withhold
                # the most recent portion the way the honest-evaluation
                # split intentionally does.
                #
                # Seeded from feature_df, NOT the supervised df/X: the
                # production model was trained on rows with a known target
                # (X, one row short of feature_df), but the forecast must
                # start from the TRUE latest observed bar -- which by
                # definition never has a known target yet. Applying a
                # trained model to a new, previously-unseen-as-input row is
                # exactly what inference means; this is not a mismatch.
                preds_list, df_extended, forecast_warning = iterative_forecast_daily(
                    feature_df, ma_choices, days_ahead, prod_reg_models, prod_clf_models, prod_scaler, features
                )
                if forecast_warning:
                    st.warning(forecast_warning)

                prediction_note = (
                    f"Forecast: recursively predicted {days_ahead} trading day(s) ahead from "
                    f"the last available close on `{last_index.date()}`, using a production "
                    "model retrained on all available history (not the evaluation model behind "
                    "the Accuracy tab). Multi-day forecasts compound their own predictions as "
                    "inputs to the next step, so reliability decreases the further out they go."
                )

                if preds_list:
                    target_pred = preds_list[-1]
                    result_pred_price = float(target_pred[1])
                    result_pred_trend = int(target_pred[2])
                else:
                    st.error("Forecasting failed due to data limitations.")
                    result_pred_price, result_pred_trend = np.nan, np.nan

                df_for_display = df_extended.copy()

        # --- Persist everything the tabs need into session_state ---
        # Snapshotting these (rather than re-reading sidebar widgets live at
        # render time) also keeps the displayed results consistent with the
        # exact inputs used to produce them, even if the user tweaks a
        # sidebar field afterward without clicking "Run Prediction" again.
        st.session_state["results"] = {
            "ticker": ticker,
            "trade_type": trade_type,
            "intraday_interval": intraday_interval if trade_type == "Scalping / Intraday Trading" else None,
            "target_date_display": target_date_display,
            "REGRESSOR_SELECTION": REGRESSOR_SELECTION,
            "CLASSIFIER_SELECTION": CLASSIFIER_SELECTION,
            "can_train_clf": can_train_clf,
            "result_pred_price": result_pred_price,
            "result_pred_trend": result_pred_trend,
            "prediction_note": prediction_note,
            "rmse_test": rmse_test,
            "mape_test": mape_test,
            "naive_rmse_test": naive_rmse_test,
            "naive_mape_test": naive_mape_test,
            "acc_test": acc_test,
            "model_clf_metrics": model_clf_metrics,
            "majority_clf_metrics": majority_clf_metrics,
            "persistence_clf_metrics": persistence_clf_metrics,
            "y_test_trend": y_test_trend,
            "preds_trend_test": preds_trend_test,
            "X": X,
            "y_price": y_price,
            "df": df,
            "feature_df": feature_df,
            "split_idx": split_idx,
            "reg_models": reg_models,
            "scaler": scaler,
            "df_extended": df_extended,
            "df_for_display": df_for_display,
            "ma_choices": ma_choices,
            "y_test_price": y_test_price,
            "preds_price_test": preds_price_test,
            "naive_pred_test": naive_pred_test,
        }
        # A fresh Run Prediction invalidates any opt-in diagnostic results
        # from a previous run (different ticker/date-range/split) -- clear
        # them so stale results can't linger alongside new main results.
        st.session_state["cv_results"] = None
        st.session_state["target_experiment_results"] = None
        st.session_state["target_experiment_ran"] = False
        st.session_state["ablation_results"] = None
        st.session_state["ablation_ran"] = False
        st.session_state["horizon_study_results"] = None
        st.session_state["horizon_study_ran"] = False


# ------------- Render (runs on every rerun, as long as a result exists) -------------
if "results" in st.session_state:
    r = st.session_state["results"]

    tab_pred, tab_acc, tab_charts, tab_data, tab_download = st.tabs(["Prediction", "Accuracy", "Charts", "Data", "Download"])

    with tab_pred:
        st.header("🔮 Prediction")
        st.write(f"**Ticker:** {r['ticker']}")
        if r["trade_type"] == "Scalping / Intraday Trading":
            st.write(f"**Requested timestamp:** `{r['target_date_display']}` (Interval: {r['intraday_interval']})")
        else:
            st.write(f"**Requested date:** `{r['target_date_display'].date()}`")
        st.write(f"**Price Model:** `{r['REGRESSOR_SELECTION']}`")
        st.write(f"**Trend Model:** `{r['CLASSIFIER_SELECTION'] if r['can_train_clf'] else 'N/A'}`")

        c1, c2 = st.columns(2)
        c1.metric("Predicted Close Price", f"{r['result_pred_price']:.2f}")
        c2.metric("Predicted Trend", "📈 Up (1)" if r["result_pred_trend"] == 1 else "📉 Down (0)")
        st.info(r["prediction_note"])
        st.caption("Note: 'Ensemble' results are a validation-weighted average/vote across all selected model types — each model's influence is scaled by its own held-out accuracy, not counted equally.")

    with tab_acc:
        st.header("📊 Accuracy & Test Metrics")
        st.markdown(f"#### Price Prediction ({r['REGRESSOR_SELECTION']}) on Test Set")
        if not np.isnan(r["rmse_test"]):
            col_model, col_baseline = st.columns(2)
            with col_model:
                st.markdown(f"**{r['REGRESSOR_SELECTION']}**")
                st.write(f"- RMSE: {r['rmse_test']:.4f}")
                st.write(f"- MAPE: {r['mape_test']:.2f}%")
            with col_baseline:
                st.markdown("**Naive baseline** (predict no change)")
                st.write(f"- RMSE: {r['naive_rmse_test']:.4f}")
                st.write(f"- MAPE: {r['naive_mape_test']:.2f}%")

            improvement = safe_relative_improvement(r["rmse_test"], r["naive_rmse_test"])
            if improvement is None:
                # A genuinely flat test-period price makes the naive
                # baseline's RMSE exactly zero -- found via testing, not
                # hypothetically (see src/evaluation.py docstring).
                if r["rmse_test"] == 0:
                    st.info("Both the model and the naive baseline achieved zero error on this test period (the price never changed) — there's no meaningful comparison to make here.")
                else:
                    st.warning(
                        "The naive baseline achieved zero error on this test period (the price "
                        "never changed), so any non-zero model error is worse by definition. "
                        "This is an unusual edge case, not a typical result."
                    )
            elif improvement > 0:
                st.success(f"Model RMSE is {improvement:.1f}% lower than the naive baseline.")
            else:
                st.warning(
                    f"Model RMSE is {abs(improvement):.1f}% higher than the naive 'no change' baseline — "
                    "on this ticker/date range, simply predicting no change would have scored "
                    "better. Treat the price prediction with appropriate skepticism."
                )
            st.caption(
                "Next-day stock prices are highly autocorrelated, so a naive 'no change' "
                "forecast is often a strong baseline. Beating it is the relevant bar — a low "
                "MAPE alone doesn't demonstrate predictive skill."
            )
        else:
            st.info("Not enough test data to compute regression metrics.")

        with st.expander("🔁 Robustness check: walk-forward cross-validation (optional)"):
            st.caption(
                "The metrics above come from a single train/test split, which is one "
                "point estimate with unknown variance. This re-trains the same "
                f"'{r['REGRESSOR_SELECTION']}' model across several expanding-window folds "
                "over the full history and reports the mean and spread of RMSE/MAPE. "
                "It retrains the model multiple times, so it's opt-in rather than automatic."
            )
            if st.button("Run cross-validation check", key="run_cv_button"):
                with st.spinner("Running walk-forward cross-validation..."):
                    st.session_state["cv_results"] = time_series_cv_regression(r["X"], r["y_price"], r["REGRESSOR_SELECTION"])

            if st.session_state.get("cv_results") is not None:
                fold_results = st.session_state["cv_results"]
                if not fold_results:
                    st.info("Not enough historical data for a meaningful cross-validation run (need multiple folds with enough rows in each).")
                else:
                    summary = summarize_cv_results(fold_results)
                    st.write(
                        f"**{summary['n_folds']} folds** — "
                        f"RMSE: {summary['rmse_mean']:.4f} ± {summary['rmse_std']:.4f}  |  "
                        f"MAPE: {summary['mape_mean']:.2f}% ± {summary['mape_std']:.2f}%"
                    )
                    cv_df = pd.DataFrame(fold_results)
                    cv_df.index = [f"Fold {i+1}" for i in range(len(cv_df))]
                    st.dataframe(cv_df)
                    st.caption(
                        "A wide spread across folds means the single-split metrics above "
                        "shouldn't be read as a stable characteristic of the model — "
                        "performance varies meaningfully by time period."
                    )

        with st.expander("🧪 Experiment: absolute price vs. return-based target (optional)"):
            st.caption(
                "The regression target above is the absolute next-day Close. A common "
                "alternative is a return-based target (log return), on the theory that price "
                "levels drift over time (non-stationary) while returns tend to be much closer "
                "to stationary — often an easier target to model. This trains a second model "
                "on the return target, reconstructs its predictions back to price scale for a "
                "fair comparison, and runs a real stationarity test rather than assuming the "
                "theory holds for this specific ticker/date range. It retrains a second model, "
                "so it's opt-in rather than automatic."
            )
            if st.button("Run target formulation experiment", key="run_target_experiment_button"):
                with st.spinner("Training on both target formulations..."):
                    X_all, y_price_all, df_all, split_idx = r["X"], r["y_price"], r["df"], r["split_idx"]
                    X_train_te, X_test_te = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
                    y_train_te, y_test_te = y_price_all.iloc[:split_idx], y_price_all.iloc[split_idx:]
                    cp_train = df_all.loc[X_train_te.index, "Close"]
                    cp_test = df_all.loc[X_test_te.index, "Close"]

                    if len(X_test_te) == 0:
                        st.session_state["target_experiment_results"] = None
                    else:
                        st.session_state["target_experiment_results"] = run_target_experiment(
                            X_train_te, X_test_te, cp_train, cp_test, y_train_te, y_test_te, r["REGRESSOR_SELECTION"]
                        )
                    st.session_state["target_experiment_ran"] = True

            if st.session_state.get("target_experiment_ran"):
                target_result = st.session_state.get("target_experiment_results")
                if target_result is None:
                    st.info("Not enough test data to run this experiment.")
                else:
                    price_r = target_result["price_target"]
                    return_r = target_result["return_target"]

                    compare_df = pd.DataFrame(
                        {
                            "Absolute Price Target": [price_r["metrics"]["rmse"], price_r["metrics"]["mape"], price_r["stationarity"]["p_value"]],
                            "Return-Based Target": [return_r["metrics"]["rmse"], return_r["metrics"]["mape"], return_r["stationarity"]["p_value"]],
                        },
                        index=["RMSE (price scale)", "MAPE (price scale) %", "ADF p-value (training data)"],
                    )
                    st.dataframe(compare_df.style.format("{:.4f}"))

                    price_verdict = "stationary" if price_r["stationarity"]["is_stationary"] else "non-stationary"
                    return_verdict = "stationary" if return_r["stationarity"]["is_stationary"] else "non-stationary"
                    st.write(
                        f"**Stationarity (ADF test, training data only):** the absolute price "
                        f"series looks **{price_verdict}**; the return series looks "
                        f"**{return_verdict}**."
                    )

                    improvement = safe_relative_improvement(return_r["metrics"]["rmse"], price_r["metrics"]["rmse"])
                    if improvement is None:
                        st.info("The absolute-price target achieved zero error on this test period — an unusual edge case that makes a relative comparison meaningless here.")
                    elif improvement > 0:
                        st.success(f"On this run, the return-based target achieved {improvement:.1f}% lower RMSE than the absolute-price target.")
                    else:
                        st.info(f"On this run, the absolute-price target (the app's current default) achieved {abs(improvement):.1f}% lower RMSE than the return-based target.")

                    st.caption(
                        "Both RMSE/MAPE figures are on the same price scale (the return "
                        "target's predictions were converted back via current_price × "
                        "exp(predicted_log_return)), so they're directly comparable. The ADF "
                        "test's null hypothesis is 'non-stationary' — a low p-value (< 0.05) "
                        "means the series looks stationary. This is a per-run result: it can "
                        "and likely will vary by ticker and date range, which is exactly why "
                        "this is a real experiment rather than a settled claim."
                    )

        with st.expander("🔬 Experiment: feature ablation study (optional)"):
            st.caption(
                "Each technical indicator in this app (Moving Averages, RSI, MACD, Bollinger "
                "Bands, Return) was added on the general principle that it's a standard, "
                "reasonable signal — but that's not the same as demonstrating it actually "
                "improves out-of-sample performance for this specific ticker/date range. This "
                "retrains the model with each feature group added cumulatively, plus a group "
                "of candidate features not currently in the app (lagged returns, high-low "
                "range, open-close return, volume z-score), so you can see exactly which "
                "additions help, which don't, and by how much. It retrains several times, so "
                "it's opt-in and may take a few seconds."
            )
            if st.button("Run feature ablation study", key="run_ablation_button"):
                with st.spinner("Training on each cumulative feature group..."):
                    X_all, y_price_all, df_all, split_idx = r["X"], r["y_price"], r["df"], r["split_idx"]
                    X_train_index = X_all.index[:split_idx]
                    X_test_index = X_all.index[split_idx:]
                    y_price_train = y_price_all.iloc[:split_idx]
                    y_price_test = y_price_all.iloc[split_idx:]

                    if len(X_test_index) == 0:
                        st.session_state["ablation_results"] = None
                    else:
                        st.session_state["ablation_results"] = run_ablation_study(
                            df_all, X_train_index, X_test_index, y_price_train, y_price_test, r["REGRESSOR_SELECTION"]
                        )
                    st.session_state["ablation_ran"] = True

            if st.session_state.get("ablation_ran"):
                ablation_results = st.session_state.get("ablation_results")
                if not ablation_results:
                    st.info("Not enough test data to run this experiment.")
                else:
                    ablation_df = pd.DataFrame(ablation_results).set_index("group")
                    ablation_df = ablation_df.rename(columns={"n_features": "# Features", "rmse": "RMSE", "mape": "MAPE %"})
                    st.dataframe(ablation_df.style.format({"RMSE": "{:.4f}", "MAPE %": "{:.2f}"}))

                    best_group = min(ablation_results, key=lambda g: g["rmse"])
                    baseline_rmse = ablation_results[0]["rmse"]  # OHLCV only
                    final_rmse = ablation_results[-1]["rmse"]  # everything including candidates

                    if best_group["group"] == ablation_results[0]["group"]:
                        st.warning("None of the added feature groups improved on OHLCV alone for this run — the extra indicators aren't earning their complexity here.")
                    else:
                        improvement = safe_relative_improvement(best_group["rmse"], baseline_rmse)
                        if improvement is not None:
                            st.success(f"Best result: **{best_group['group']}** ({improvement:.1f}% lower RMSE than OHLCV alone).")

                    if final_rmse < min(g["rmse"] for g in ablation_results[:-1]):
                        st.info("The candidate features (not currently in the app) further improved on the best existing group — worth considering for a future addition.")

                    st.caption(
                        "Groups are cumulative — each includes everything before it. A group "
                        "with a higher RMSE than the one before it means that addition made "
                        "predictions worse on this test set, not better; that's a real, useful "
                        "finding, not a failed experiment. Like the target experiment above, "
                        "this is a per-run result that can vary by ticker and date range."
                    )

        with st.expander("📉 Experiment: recursive vs. direct multi-step forecasting (optional)"):
            st.caption(
                "The app's multi-day forecast (Predict for date, in Swing mode) works "
                "recursively: predict one day ahead, synthesize a full price bar from that "
                "prediction, recompute indicators on the extended series, and repeat — which "
                "compounds error at each step and feeds the model synthetic inputs it never "
                "saw in training. This compares that strategy against a direct alternative: a "
                "separate model trained to predict each horizon straight from today's real, "
                "observed features, with no synthesized days in between. Both are evaluated "
                "against actual historical outcomes at several horizons, which directly shows "
                "how forecast quality degrades as the horizon grows — rather than assuming a "
                "shape for that curve. It retrains several models and reruns the recursive "
                "forecast from multiple historical starting points, so it's opt-in and may "
                "take a few seconds."
            )
            if st.button("Run forecasting methodology comparison", key="run_horizon_study_button"):
                with st.spinner("Comparing recursive vs. direct forecasting across horizons..."):
                    st.session_state["horizon_study_results"] = run_horizon_degradation_study(
                        r["df"], r["X"], r["split_idx"], r["ma_choices"], r["scaler"], r["reg_models"], r["REGRESSOR_SELECTION"]
                    )
                    st.session_state["horizon_study_ran"] = True

            if st.session_state.get("horizon_study_ran"):
                horizon_result = st.session_state.get("horizon_study_results")
                if horizon_result is None:
                    st.info("Not enough test data (with room for the longest horizon) to run this comparison.")
                else:
                    horizons = horizon_result["horizons"]
                    rows = {
                        "Recursive RMSE": [horizon_result["recursive"][h]["rmse"] if horizon_result["recursive"][h] else np.nan for h in horizons],
                        "Direct RMSE": [horizon_result["direct"][h]["rmse"] if horizon_result["direct"][h] else np.nan for h in horizons],
                        "Recursive MAPE %": [horizon_result["recursive"][h]["mape"] if horizon_result["recursive"][h] else np.nan for h in horizons],
                        "Direct MAPE %": [horizon_result["direct"][h]["mape"] if horizon_result["direct"][h] else np.nan for h in horizons],
                    }
                    horizon_df = pd.DataFrame(rows, index=[f"{h}-day" for h in horizons])
                    st.dataframe(horizon_df.style.format("{:.4f}"))

                    fig_h = go.Figure()
                    fig_h.add_trace(go.Scatter(x=horizons, y=rows["Recursive RMSE"], mode="lines+markers", name="Recursive"))
                    fig_h.add_trace(go.Scatter(x=horizons, y=rows["Direct RMSE"], mode="lines+markers", name="Direct multi-step"))
                    fig_h.update_layout(title="RMSE by forecast horizon", xaxis_title="Horizon (trading days)", yaxis_title="RMSE (price scale)", height=350)
                    st.plotly_chart(fig_h, width="stretch")

                    longest_h = horizons[-1]
                    rec_longest = horizon_result["recursive"][longest_h]
                    dir_longest = horizon_result["direct"][longest_h]
                    if rec_longest and dir_longest:
                        improvement = safe_relative_improvement(dir_longest["rmse"], rec_longest["rmse"])
                        if improvement is None:
                            st.info(f"The recursive strategy achieved zero error at the {longest_h}-day horizon on this test period — an unusual edge case that makes a relative comparison meaningless here.")
                        elif improvement > 0:
                            st.success(f"At the longest horizon tested ({longest_h} days), direct multi-step achieved {improvement:.1f}% lower RMSE than the app's current recursive strategy.")
                        else:
                            st.info(f"At the longest horizon tested ({longest_h} days), the app's current recursive strategy achieved {abs(improvement):.1f}% lower RMSE than direct multi-step.")

                    st.caption(
                        f"Based on {horizon_result['n_starting_points']} historical starting "
                        "points within the test period, each checked against the actual "
                        "realized price at every horizon. Both strategies use models trained "
                        "on the training split only, matching the rest of the Accuracy tab's "
                        "evaluation methodology — this is a methodology comparison, not a "
                        "check of the live production forecast. A rising RMSE line with "
                        "horizon is expected for both strategies; what matters is which rises "
                        "faster, and by how much. Per-run result: it can vary by ticker and "
                        "date range."
                    )

        st.markdown(f"#### Trend Prediction ({r['CLASSIFIER_SELECTION']}) on Test Set")
        if r["can_train_clf"] and r["model_clf_metrics"] is not None:
            model_m = r["model_clf_metrics"]
            majority_m = r["majority_clf_metrics"]
            persistence_m = r["persistence_clf_metrics"]

            comparison_df = pd.DataFrame(
                {
                    r["CLASSIFIER_SELECTION"]: [
                        model_m["accuracy"], model_m["balanced_accuracy"],
                        model_m["precision"], model_m["recall"], model_m["f1"],
                        model_m["roc_auc"] if model_m["roc_auc"] is not None else np.nan,
                    ],
                    "Majority-Class Baseline": [
                        majority_m["accuracy"], majority_m["balanced_accuracy"],
                        majority_m["precision"], majority_m["recall"], majority_m["f1"], np.nan,
                    ],
                    "Persistence-Direction Baseline": [
                        persistence_m["accuracy"], persistence_m["balanced_accuracy"],
                        persistence_m["precision"], persistence_m["recall"], persistence_m["f1"], np.nan,
                    ],
                },
                index=["Accuracy", "Balanced Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
            )
            st.dataframe(comparison_df.style.format("{:.3f}", na_rep="N/A"))

            beats_majority = model_m["accuracy"] > majority_m["accuracy"]
            beats_persistence = model_m["accuracy"] > persistence_m["accuracy"]
            if beats_majority and beats_persistence:
                st.success("Model accuracy beats both baselines.")
            elif beats_majority or beats_persistence:
                st.warning("Model accuracy beats one baseline but not the other — a mixed result, not a clear win.")
            else:
                st.warning("Model accuracy does not beat either baseline on this test period. Treat the trend prediction with appropriate skepticism.")

            with st.expander("What do these metrics mean?"):
                st.markdown(
                    "- **Accuracy**: fraction of days classified correctly. Misleading alone under class "
                    "imbalance (e.g. a market that trended up 70% of the test period).\n"
                    "- **Balanced Accuracy**: average of the recall for each class — doesn't reward always "
                    "guessing the majority class the way raw accuracy can.\n"
                    "- **Precision**: of the days predicted 'Up', what fraction actually were.\n"
                    "- **Recall**: of the days that actually were 'Up', what fraction were caught.\n"
                    "- **F1**: harmonic mean of precision and recall.\n"
                    "- **ROC-AUC**: how well the model's predicted probability of 'Up' ranks actual Up days "
                    "above actual Down days, across all thresholds — not shown for the baselines, since a "
                    "constant or rule-based baseline doesn't produce a meaningful probability score.\n\n"
                    "**Majority-Class Baseline** always predicts whichever trend (Up/Down) was more common in "
                    "the *training* data. **Persistence-Direction Baseline** predicts tomorrow repeats the most "
                    "recently *observed* direction (momentum continuation) — a different, more informative bar "
                    "than the naive price baseline above, which would imply always predicting 'Down'."
                )

            try:
                # labels=[0, 1] is required here, not optional: without it,
                # confusion_matrix() infers labels only from the values
                # actually present, so a test period where the model
                # predicts one trend class perfectly (a realistic, even
                # desirable outcome in a strongly trending window) returns
                # a 1x1 matrix instead of 2x2 -- which then crashed the
                # hardcoded 2x2 DataFrame below and was silently swallowed
                # into "calculation failed", hiding the one result a
                # perfect-trend-prediction case should actually show clearly.
                cm = confusion_matrix(r["y_test_trend"], r["preds_trend_test"], labels=[0, 1])
                cm_df = pd.DataFrame(cm, index=["Actual Down(0)","Actual Up(1)"], columns=["Pred Down(0)","Pred Up(1)"])
                st.write("Confusion matrix (test):")
                st.dataframe(cm_df)
            except Exception as e:
                st.info(f"Confusion matrix calculation failed: {e}")
        else:
            st.info("Trend classifier not trained or not enough test data.")

    with tab_charts:
        st.header("📈 Charts")
        st.subheader("Candlestick + Moving Averages")
        df_for_display = r["df_for_display"]
        fig = go.Figure(data=[go.Candlestick(x=df_for_display.index,
                                open=df_for_display['Open'],
                                high=df_for_display['High'],
                                low=df_for_display['Low'],
                                close=df_for_display['Close'],
                                name='Price')])
        for w in r["ma_choices"]:
            col = f"MA{w}"
            if col in df_for_display.columns:
                fig.add_trace(go.Scatter(x=df_for_display.index, y=df_for_display[col], mode='lines', name=col))

        # Highlight future predictions in the chart for Swing/Positional
        if r["trade_type"] != "Scalping / Intraday Trading" and r["df_extended"] is not None:
            df_extended = r["df_extended"]
            prediction_index = df_extended.index[len(r["feature_df"])-1:]
            fig.add_trace(go.Scatter(x=prediction_index,
                                    y=df_extended.loc[prediction_index, 'Close'],
                                    mode='markers+lines',
                                    name='Forecasted Price',
                                    line=dict(dash='dot', width=2),
                                    marker=dict(symbol='circle', size=5, color='orange')))

        fig.update_layout(xaxis_rangeslider_visible=True, height=650)
        plotly_config = {"displayModeBar": True, "scrollZoom": True}
        st.plotly_chart(fig, width='stretch', config=plotly_config)

        st.subheader("Predicted vs Actual (Test set)")
        if len(r["preds_price_test"]) > 0:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=r["y_test_price"].index, y=r["y_test_price"], mode='lines', name='Actual Price'))
            fig2.add_trace(go.Scatter(x=r["y_test_price"].index, y=r["preds_price_test"], mode='lines', name='Predicted Price'))
            fig2.add_trace(go.Scatter(x=r["y_test_price"].index, y=r["naive_pred_test"], mode='lines', name='Naive Baseline (no change)', line=dict(dash='dot')))
            fig2.update_layout(height=420)
            st.plotly_chart(fig2, width='stretch', config=plotly_config)
        else:
            st.info("No test predictions to plot (not enough data).")

    with tab_data:
        st.header("📄 Processed Data")
        st.dataframe(r["df_for_display"].tail(50))

    with tab_download:
        st.header("📥 Download")
        csv1 = r["df_for_display"].to_csv().encode("utf-8")
        st.download_button("Download processed data (CSV)", csv1, f"{r['ticker']}_processed.csv", "text/csv")

        try:
            preds_table = pd.DataFrame({
                "Date": r["y_test_price"].index,
                "Actual_Price": r["y_test_price"].values,
                "Predicted_Price": r["preds_price_test"],
                "Naive_Baseline_Price": r["naive_pred_test"]
            }).set_index("Date")
            csv2 = preds_table.to_csv().encode("utf-8")
            st.download_button("Download test predictions (CSV)", csv2, f"{r['ticker']}_predictions_test.csv", "text/csv")
        except Exception:
            st.info("No test predictions available for download.")
