# Technical Documentation

## Entry point and dependencies

The current interactive application is `src/investment_app.py`. It imports:

- Streamlit for the web interface.
- NumPy and pandas for numerical and tabular operations.
- yfinance for historical ETF prices.
- scikit-learn `RandomForestRegressor` for return estimation.
- Matplotlib for charts.

Install the dependencies from the repository root:

```bash
pip install -r requirements.txt
```

Run:

```bash
streamlit run src/investment_app.py
```

## Inputs

| Input | Current interface range/options |
|---|---|
| Annual salary | $1,000–$1,000,000 |
| Salary percentage to invest | 1–80% |
| Investment horizon | 1–60 years |
| Risk tolerance | low, medium, high |
| Goal | retirement, education, housing, general |
| Target amount | $1,000–$10,000,000 |

Monthly contribution is calculated as annual salary multiplied by the selected investment percentage and divided by 12.

## ETF universe

| Ticker | Application label |
|---|---|
| VTI | US Total Stock Market |
| SCHD | US Dividend Equity |
| QQQ | Nasdaq 100 (Tech Growth) |
| ARKK | Disruptive Innovation ETF |
| VXUS | International Stocks |
| BND | US Aggregate Bonds |
| IEF | Intermediate Treasuries |
| SHY | Short-term Treasuries |
| VNQ | US Real Estate |

## Market data and historical statistics

The app downloads adjusted closing prices from 2012-01-01 with `yfinance`. It resamples prices to month-end using forward fill and computes monthly percentage returns.

For each ETF it calculates:

- Annualized return: monthly mean multiplied by 12.
- Annualized volatility: monthly standard deviation multiplied by the square root of 12.
- Maximum drawdown: minimum cumulative-return value divided by its running peak, minus one.
- Sharpe-style ratio: (annualized return minus 0.02) divided by annualized volatility.

The 2% reference rate is hard-coded.

## Random Forest model

For each ETF, the source builds rolling examples with:

- `Momentum12`: compounded return over the preceding 12 months.
- `Volatility12`: standard deviation over the preceding 12 months.
- `FwdReturn12`: compounded return over the following 12 months.

The model is `RandomForestRegressor(n_estimators=150, random_state=42)`. It is fit to the momentum and volatility features and used to estimate the forward return for each ETF based on its latest trailing 12-month values.

**Evaluation caveat:** the current app does not create a chronological holdout set or report out-of-sample metrics. Do not claim a validated predictive accuracy.

## Risk and goal allocation

The code defines base ETF weights for low, medium, and high risk, plus multiplier maps for retirement, education, housing, and general goals. It standardizes annualized return, predicted return, Sharpe-style ratio, and annualized volatility across the ETF universe. Risk-specific coefficients produce a metric score; a score adjustment is multiplied by the base weight and goal factor. The resulting nonnegative scores are normalized to sum to one.

## Monte Carlo simulation

The current implementation runs 2,000 paths using `numpy.random.default_rng(42)`. For each path it samples historical monthly-return rows with replacement for the selected number of months, computes the weighted portfolio return, and adds the monthly contribution. It reports the 10th, 50th, and 90th percentile ending values.

These percentiles summarize the simulation output; they are not guaranteed market probabilities.

## Streamlit views

- **Dashboard:** contribution, time horizon, total contributions, weighted annualized portfolio return, and an interpretation.
- **ETF Portfolio:** ranked ETF list, normalized weights, and a pie chart.
- **Growth Chart:** independent compounding illustration; changing its controls does not rerun the ML analysis.
- **Monte Carlo:** histogram and percentile outcomes.
- **Summary & Goal:** target comparison and illustrative contribution/time-horizon adjustments.
- **About:** project overview and educational-use note.

## Included files not currently consumed by the app

The original CSV/XLSX datasets (`data/income.csv`, `data/final_investment_data.xlsx`, and `data/investment_recommendations_10000 (1).csv`) and serialized encoder files (`src/label_encoders.pkl` and `src/target_encoder.pkl`) are retained locally for reference but are not required by the current Streamlit application. These files are excluded from Git tracking. The Jupyter notebook represents a separate analysis workflow and should not be assumed to match every behavior of the current application.

## Operational limitations

- Yahoo Finance downloads require internet connectivity.
- Dependencies are listed in `requirements.txt`. Package versions are not pinned, so this file is not a reproducible dependency lockfile.
- The current project does not include automated tests, persistent storage, brokerage integration, or trade execution.
- Fees, taxes, inflation, and other real-world investment constraints are not fully modeled.
