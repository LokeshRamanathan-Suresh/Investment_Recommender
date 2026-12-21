# Test Run Record — Investment Recommender

## Verified run

- Source inspected: uploaded `Investment_Recommender-main(1).zip`.
- Test command: `python -m pytest -v`.
- Result: **16 passed**.
- Observed runtime: **20.27 seconds**.
- Environment used for this verification: Python 3.13.5, pytest 9.0.2, NumPy, pandas, and scikit-learn.
- Test market data: deterministic synthetic adjusted-close price series generated locally.
- Network behavior: the Yahoo Finance download call is replaced by a local fake data provider; no live Yahoo Finance request was made.

## Non-fatal warning

The run passed all 16 tests and reported 171 instances of the same scikit-learn `UserWarning`: the `RandomForestRegressor` is fitted using a pandas DataFrame with feature names, then the application calls `predict` with a plain list. This warning does not fail the tests, but the application could be improved by passing prediction data with the same feature names used during fitting.

## Configuration observation

The source `BASE_WEIGHTS` for the `medium` risk profile sum to **1.10** before downstream scoring and normalization. The final calculated portfolio is normalized to sum to **1.0**. This testing package records the existing behavior and does not change the allocation logic.

## What this run does not establish

These tests do not validate live Yahoo Finance availability or data quality, Streamlit UI interactions, future-return prediction accuracy, out-of-sample model performance, investment suitability, or future portfolio outcomes. GitHub Actions has not been verified by this local run; the hosted workflow must be checked after the files are committed and pushed.
