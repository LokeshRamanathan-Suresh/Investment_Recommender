# Investment Recommender

An interactive Streamlit application for exploring ETF portfolio allocations and long-term investment scenarios using contribution level, investment horizon, risk tolerance, and financial goal inputs.

Built with Python, Streamlit, pandas, NumPy, yfinance, scikit-learn, and Matplotlib.

> **Educational prototype only.** This project is not financial advice, a brokerage service, or a trading platform. Historical returns, model estimates, and simulated outcomes do not guarantee future performance.

**Project overview:** [View the project overview PDF](Investment_Recommender_Project_Overview.pdf).

## Application Preview

### Dashboard

![Investment Recommender dashboard](screenshots/01-dashboard-results.png)

### ETF Portfolio

![ETF portfolio allocation table](screenshots/02-etf-portfolio-table.png)

![ETF portfolio allocation chart](screenshots/03-etf-allocation.png)

### Growth Projection

![Growth projection](screenshots/04-growth-projection.png)

### Monte Carlo Simulation

![Monte Carlo simulation overview](screenshots/05-monte-carlo-overview.png)

![Monte Carlo outcome distribution](screenshots/06-monte-carlo-distribution.png)

## Features

- Investor inputs for annual salary, contribution percentage, investment horizon, risk tolerance, goal, and target amount.
- Nine-ETF universe: VTI, SCHD, QQQ, ARKK, VXUS, BND, IEF, SHY, and VNQ.
- Historical ETF statistics, including annualized return, volatility, maximum drawdown, and a Sharpe-style ratio.
- Random Forest regression using trailing momentum and volatility features to estimate forward 12-month returns.
- Risk- and goal-adjusted allocation weights.
- 2,000-path bootstrap Monte Carlo simulation with 10th, 50th, and 90th percentile outcomes.
- Streamlit views for dashboard metrics, ETF portfolio, growth illustration, simulation, and goal summary.

## Technology Stack

| Area | Technologies |
|---|---|
| Application | Python, Streamlit |
| Data processing | pandas, NumPy |
| Market data | yfinance (Yahoo Finance) |
| Machine learning | scikit-learn, RandomForestRegressor |
| Visualization | Matplotlib |

## Repository Structure

```text
Investment_Recommender/
|-- docs/
|   |-- ARCHITECTURE.md
|   |-- TECHNICAL_DOCUMENTATION.md
|   |-- USER_NEEDS.md
|   `-- USER_REQUIREMENTS.md
|-- screenshots/
|   |-- 01-dashboard-results.png
|   |-- 02-etf-portfolio-table.png
|   |-- 03-etf-allocation.png
|   |-- 04-growth-projection.png
|   |-- 05-monte-carlo-overview.png
|   `-- 06-monte-carlo-distribution.png
|-- src/
|   |-- investment_app.py
|   `-- investment_recommender.ipynb
|-- .gitignore
|-- README.md
|-- requirements.txt
`-- Investment_Recommender_Project_Overview.pdf
```

## Run Locally

### Prerequisites

- Python 3.10 or newer recommended.
- Internet access for Yahoo Finance data downloads.

### Setup

```bash
git clone https://github.com/LokeshRamanathan-Suresh/Investment_Recommender.git
cd Investment_Recommender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Launch

```bash
streamlit run src/investment_app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

If using an existing Conda environment instead of `.venv`, activate that environment before installing the requirements.

## How the Analysis Works

1. Downloads adjusted closing prices for the configured ETF tickers using yfinance.
2. Resamples prices to month-end and calculates monthly returns.
3. Calculates annualized return, annualized volatility, maximum drawdown, and a Sharpe-style ratio using a fixed 2% reference rate.
4. Builds rolling features from trailing 12-month compounded momentum and volatility, with the following 12-month compounded return as the prediction target.
5. Fits a `RandomForestRegressor` with 150 trees and `random_state=42`.
6. Combines standardized historical and model-derived metrics with risk-profile coefficients and goal multipliers to calculate normalized ETF weights.
7. Runs 2,000 bootstrap simulations by sampling historical monthly returns with replacement and adding monthly contributions.

## Included Data and Artifacts

The repository includes the original Jupyter notebook for reference and development documentation. The current Streamlit application does not require or load the original CSV/XLSX datasets or serialized encoder files. ETF market data is downloaded through yfinance when the application runs.

## Limitations

- The current app does not report a chronological holdout evaluation or out-of-sample model metrics.
- The Random Forest estimate is experimental and should not be treated as a reliable forecast.
- Monte Carlo results resample historical monthly returns and do not fully model changing market regimes, taxes, fees, inflation, or future correlations.
- The 10th, 50th, and 90th percentiles describe the simulated distribution, not guaranteed future probabilities.
- The Growth Chart is a separate compounding illustration and does not rerun the ML or Monte Carlo analysis.
- The app does not connect to brokerage accounts, execute trades, or persist portfolios in a database.
- The current UI does not collect age, although age appears in the original user-needs materials.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Technical Documentation](docs/TECHNICAL_DOCUMENTATION.md)
- [User Needs](docs/USER_NEEDS.md)
- [User Requirements](docs/USER_REQUIREMENTS.md)

## Responsible Use

Use this application for educational exploration only. Independently verify financial information and consult a qualified financial professional for personal investment decisions.
## Automated tests

The project includes a repeatable unit-test suite for the ETF analysis pipeline, Random Forest output shape, risk/goal allocation behavior, and bootstrap Monte Carlo calculations. The tests use deterministic synthetic price data and do not contact Yahoo Finance. See [TESTING.md](TESTING.md) for setup, commands, test scope, and limitations. Passing tests verify software behavior for the tested inputs; they do not establish future-return prediction accuracy or investment suitability.
