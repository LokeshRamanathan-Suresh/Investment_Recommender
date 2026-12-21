# Automated Testing Guide — Investment Recommender

## Purpose

This document explains how to run the automated tests for the Investment Recommender and what their results mean. The suite is designed to be repeatable and to run without downloading live market data.

## What the tests cover

The tests exercise the project's actual `run_full_analysis` function and configuration from `src/investment_app.py`:

- The configured nine-ETF universe, risk-profile base weights, and goal multipliers.
- The Yahoo Finance download call contract, using a local fake data provider.
- The analysis result structure and monthly-return/statistics pipeline.
- Random Forest prediction output for all configured ETFs, including finite predictions.
- Portfolio weights that are finite, nonnegative, and normalized to 100%.
- Risk-profile and financial-goal effects on portfolio allocations.
- The 2,000-path bootstrap Monte Carlo simulation, repeatability, and 10th/50th/90th percentile ordering.
- The reported simulation average and the effect of changing contribution inputs.

## Test data and network behavior

All tests generate deterministic synthetic adjusted-close prices locally. The test fixture replaces the `yfinance.download` call with a fake provider. Running this suite does not contact Yahoo Finance, require a brokerage account, submit trades, or need API credentials.

The Streamlit interface is not launched by these unit tests because the application performs UI setup at import time. Instead, the test fixture loads the actual ETF configuration and `run_full_analysis` function from the application source. It does not maintain a separate implementation of the analysis function.

## Run locally on macOS

Run the following commands from the repository root (the folder containing `README.md`):

```bash
conda create -n investment-recommender-tests python=3.11 -y
conda activate investment-recommender-tests
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m pytest -v
```

To run the Streamlit application itself, create or activate a separate application environment, install `requirements.txt`, and follow the launch instructions in `README.md`:

```bash
python -m pip install -r requirements.txt
streamlit run src/investment_app.py
```

The testing environment and application environment may be kept separate.

## Continuous integration

The included GitHub Actions workflow at `.github/workflows/tests.yml` is configured to run the test suite on pushes and pull requests. It uses synthetic price data and does not contact Yahoo Finance. The hosted result should be checked in the repository's Actions tab after the workflow file and tests are pushed.

## Known warning and implementation observation

The verified local run passed all 16 tests but emitted repeated instances of a non-fatal scikit-learn warning because the model is fitted with named DataFrame columns and then receives a plain list at prediction time. See `TEST_RESULTS.md` for the observed run details. The current medium-risk base allocation entries sum to 1.10 before the downstream scoring and normalization step; the final portfolio weights are normalized. Neither behavior was modified by this testing package.

## Interpretation and limitations

Passing these tests indicates that the tested code paths behave consistently for the specified synthetic inputs. It does **not** demonstrate that the Random Forest predicts future returns accurately, that a portfolio is suitable for an individual, or that simulated outcomes will occur.

The project README notes that the application does not report chronological holdout or out-of-sample predictive metrics. The Monte Carlo percentiles summarize simulations based on resampled historical monthly returns; they are not guaranteed probabilities or forecasts. These tests also do not cover live Yahoo Finance service behavior, real-market data quality, browser/Streamlit interactions, tax and fee effects, or real investment decisions.

This project is an educational software demonstration, not financial advice, a brokerage service, or a trading platform.
