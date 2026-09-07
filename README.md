# Stock Price Trend Prediction Web Application

A machine-learning-based stock price and trend prediction dashboard built with Python and Streamlit. It fetches live market data from Yahoo Finance, engineers technical indicators, trains an ensemble of regression and classification models, and produces both price and trend (Up/Down) predictions for Intraday/Scalping and Swing/Positional trading styles.

> **Disclaimer:** This is an educational/portfolio project, not financial advice. Predictions are model outputs based on historical technical indicators and should not be used to make real trading decisions.

## Features

- Intraday & Swing trading support
- Stock price prediction (regression)
- Trend prediction — Up/Down (classification)
- Interactive candlestick charts with moving averages (Plotly)
- Multiple model families with an ensemble mode
- Downloadable CSV results (processed data + test-set predictions)

## Technologies Used

- Python
- Streamlit
- scikit-learn
- XGBoost (optional — the app runs without it, with a reduced model set)
- Plotly
- yfinance
- pandas_market_calendars (NYSE trading-day/holiday calendar)
- statsmodels (stationarity testing for the target formulation experiment)

## Project Structure

```
stock-price-prediction-webapp/
├── app.py                   # Streamlit UI — orchestrates the modules below
├── src/
│   ├── data_loader.py        # Yahoo Finance data fetching + normalization
│   ├── indicators.py         # RSI, moving averages, feature selection
│   ├── models.py              # Model training and ensemble prediction
│   ├── forecasting.py         # Recursive multi-day forecasting
│   ├── calendar_utils.py      # Business-day helpers (weekend-aware forecasting)
│   ├── evaluation.py          # Regression/classification metrics + baselines
│   ├── cross_validation.py    # Walk-forward time-series CV (optional robustness check)
│   ├── walk_forward.py        # Genuine as-of retraining for historical predictions
│   ├── target_experiment.py   # Opt-in absolute-price vs. return-target comparison
│   ├── feature_ablation.py    # Opt-in cumulative feature-group ablation study
│   ├── horizon_study.py       # Opt-in recursive vs. direct multi-step forecast comparison
│   └── lookup.py               # Nearest-available-row lookup (with correct out-of-range fallback)
├── tests/
│   ├── test_indicators.py
│   ├── test_models.py
│   ├── test_evaluation.py
│   ├── test_calendar_utils.py
│   ├── test_cross_validation.py
│   ├── test_lookup.py
│   ├── test_forecasting.py
│   ├── test_data_loader.py
│   ├── test_walk_forward.py
│   ├── test_target_experiment.py
│   ├── test_feature_ablation.py
│   ├── test_horizon_study.py
│   └── test_app_integration.py
├── requirements.txt
├── README.md
└── CHANGELOG.md
```

`app.py` is intentionally thin: it wires up the sidebar, calls into `src/`, and renders results. All data/feature/model logic lives in `src/` so it can be tested independently of Streamlit — see `tests/`.

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/Rohannx29/stock-price-prediction-webapp.git
cd stock-price-prediction-webapp
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```

Streamlit will open the dashboard in your browser (default: `http://localhost:8501`).

## Running Tests

The pure logic in `src/` (indicators and models) has unit test coverage independent of Streamlit:

```bash
pytest
```

## How It Works

1. **Data**: `src/data_loader.py` pulls OHLCV data from Yahoo Finance via `yfinance`, for either an intraday interval (1m–60m) or a daily range. The "End date" field is inclusive of the selected day (yfinance's own `end` parameter is exclusive; the app adjusts internally so the UI means what it looks like it means). Downloads are cached (`st.cache_data`) to avoid redundant network calls on repeated runs. yfinance returns intraday timestamps already localized to the exchange's own timezone (confirmed via its source) — the app strips that timezone metadata but keeps the underlying wall-clock value, so a naive timestamp of "09:30" means 9:30 AM Eastern, matching market open.
2. **Features**: `src/indicators.py` computes moving averages (user-selected windows), 14-period RSI, MACD (12/26/9), Bollinger Bands (20-period, %B), and period-over-period return.
3. **Feature data vs. supervised data**: the app keeps two related dataframes distinct. `feature_df` contains every row with valid computed features, *including the most recent real market observation* — its target is legitimately unknown (there's no "tomorrow" yet), but the row itself must remain available. The supervised dataframe (features **and** a valid target) is a strict subset, always excluding that final row — used only for training, evaluation, and every experiment that needs a genuine (X, y) pair. Production inference (the latest observation, the forecast's starting point, the candlestick chart) always references `feature_df`, never the target-filtered version.
4. **Evaluation split**: data is split chronologically (never shuffled) into a training portion and a held-out test portion (`SPLIT_RATIO`, adjustable in Advanced Options). `StandardScaler` is fit on the training portion only.
5. **Models**: `src/models.py` trains Linear/Logistic Regression, Random Forest, and (optionally) XGBoost, either individually or as a validation-weighted ensemble — each candidate's ensemble weight comes from its own accuracy on a held-out slice carved from the training data (never the true test set), so a weaker model contributes less than a stronger one.
6. **Evaluation vs. production models**: the app trains **two** separate model sets per run:
   - an **evaluation model**, trained on the training split only, used exclusively for the Accuracy tab's reported metrics and for in-range historical estimates (so those stay honestly comparable to the reported metrics);
   - a **production model**, trained on all available historical data, used exclusively for genuine future forecasts (a swing-trading date beyond the fetched range, or an intraday timestamp beyond the most recent bar) — since there's no reason to withhold the most recent portion of history from the model that actually produces a forward-looking prediction.

   The Prediction tab always states which of these produced the displayed result.
7. **Historical predictions**: for a requested date within the available data, the app retrains a model using only data strictly *before* that date's row — a genuine walk-forward ("as-of") backtest, so the model could never have seen that day or anything later. This is only skipped (falling back to the evaluation model, with an explicit in-sample/out-of-sample label) when there's too little prior history for a meaningful retrain (see `src/walk_forward.py`, `MIN_ASOF_TRAIN_SIZE`).
8. **Forecasting**: for a future swing-trading date, `src/forecasting.py` recursively predicts one trading day at a time (skipping weekends and NYSE holidays via `src/calendar_utils.py`), feeding each prediction back in to recompute the next day's indicators, up to a 30-trading-day horizon. This compounds model error the further out it forecasts — treat longer horizons with more skepticism. A requested date that falls on a non-trading day is adjusted direction-aware: a future-looking request moves *forward* to the next valid session (never silently becoming a historical query for a day that's already happened); a historical request moves *backward* to the last session that had actually occurred.
9. **Baseline comparison**: every price prediction is reported alongside a naive "predict no change" baseline, and every trend prediction is reported alongside a majority-class baseline (always guess the more common trend from training data) and a persistence-direction baseline (predict tomorrow repeats the most recently observed direction) — since a low error or decent accuracy alone doesn't demonstrate predictive skill.
10. **Evaluation**: RMSE/MAPE for price (vs. the naive baseline), and accuracy/balanced accuracy/precision/recall/F1/ROC-AUC/confusion matrix for trend (vs. both classification baselines), computed on the chronologically held-out test split. An optional walk-forward cross-validation check (Accuracy tab) reports mean ± std across multiple folds instead of a single point estimate.
11. **Target formulation experiment (optional)**: the app's regression target is the absolute next-day Close. An opt-in experiment (Accuracy tab) trains a second model on a return-based target instead (log return), reconstructs its predictions back to price scale for a fair comparison, and runs a real Augmented Dickey-Fuller stationarity test on both — rather than assuming the textbook claim ("returns are more stationary than price levels, so they're an easier target") holds for this specific ticker/date range without checking.
12. **Feature ablation study (optional)**: another opt-in experiment (Accuracy tab) evaluates cumulative feature groups (OHLCV → +Moving Averages → +RSI → +MACD → +Bollinger Bands → +Return) plus a set of candidate features not currently in the production pipeline (lagged returns, high-low range, open-close return, volume z-score), so you can see exactly which past additions earned their complexity for a given ticker/date-range, and whether the candidates would be worth adding.
13. **Forecasting methodology comparison (optional)**: a fourth opt-in experiment (Accuracy tab) compares the app's recursive multi-day forecast against a direct multi-step alternative (a separate model per horizon, predicting straight from today's real features, with no synthesized intermediate days) across several horizons, using actual historical outcomes — quantifying how forecast quality degrades with horizon for both strategies rather than assuming a shape for that curve. Each horizon's direct model is trained only on rows whose target also falls within the training period, so no held-out data can influence any horizon's model.

## Known Limitations

- **NYSE calendar and timezone assumed for all tickers** — correct for US-listed equities and ADRs, wrong for a ticker that only trades on a foreign exchange with a different holiday schedule or timezone. Not auto-detected per ticker.
- **In-sample/out-of-sample labeling only when walk-forward isn't feasible** — historical predictions retrain a genuine as-of model when there's enough prior history (see "How It Works"); the in-sample/out-of-sample labeling from an earlier iteration remains only as the fallback for dates too early for a meaningful retrain.
- **Recursive multi-step forecasting remains the production default** — the opt-in forecasting methodology comparison (Accuracy tab) shows how it stacks up against a direct multi-step alternative for the current ticker/date-range, but the app's actual forecast still uses the recursive strategy; switching the default would be a separate decision informed by running that comparison across more tickers than any single session would cover.
- **Walk-forward cross-validation covers regression only** — the opt-in CV check (Accuracy tab) reports fold-by-fold RMSE/MAPE for the price model; there's no equivalent fold-by-fold classification check yet (the classification baseline comparison above uses the single train/test split, same as the rest of the Accuracy tab).
- **The target formulation, feature ablation, and forecasting methodology experiments each compare one run, not a systematic study** — all three opt-in experiments (Accuracy tab) show which approach won for the current ticker/date-range/split, but don't aggregate results across many tickers or repeated runs to establish a general answer.

See `CHANGELOG.md` for the full history of bugs found and fixed during development.

## Contributors

- Rohan Vinod Nimkar
- Kshitij Gajananrao Raghatate
