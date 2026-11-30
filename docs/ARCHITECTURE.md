# Architecture

## System overview

The current implementation is a single Streamlit application. The browser communicates with Streamlit, which runs the input, market-data, portfolio-scoring, model, and simulation logic in Python.

```mermaid
flowchart LR
    U[User / Browser] <--> UI[Streamlit interface]
    UI --> IN[Investor inputs and session state]
    IN --> CORE[Portfolio analysis function]
    CORE --> YF[yfinance / Yahoo Finance]
    YF --> RET[Monthly ETF returns]
    RET --> ST[Historical statistics]
    RET --> FE[Rolling feature generation]
    FE --> RF[Random Forest regressor]
    ST --> SCORE[Risk and goal scoring]
    RF --> SCORE
    SCORE --> ALLOC[Normalized ETF weights]
    ALLOC --> MC[Monte Carlo bootstrap]
    MC --> OUT[Metrics, tables, charts, goal summary]
    OUT --> UI
```

## Component responsibilities

| Component | Responsibility |
|---|---|
| Streamlit UI | Navigation, input widgets, session state, metrics, tables, and charts |
| Input callbacks | Synchronize salary, investment percentage, and horizon number inputs with sliders |
| Market-data layer | Retrieve adjusted closing prices for the configured ETF universe |
| Statistics | Calculate annualized return, annualized volatility, maximum drawdown, and Sharpe-style ratio |
| Feature builder | Build trailing 12-month momentum and volatility features with forward 12-month return labels |
| Random Forest | Fit a regression model and estimate forward returns for each ETF |
| Allocation engine | Combine standardized metrics with risk-specific base weights and goal multipliers |
| Monte Carlo engine | Bootstrap historical monthly-return rows and compound monthly contributions |
| Results views | Render the dashboard, portfolio, growth chart, simulation distribution, and goal summary |

## Runtime data flow

1. The user enters salary, investment percentage, years, risk tolerance, goal, and target amount.
2. The app calculates the monthly contribution.
3. The analysis function downloads adjusted ETF prices through `yfinance`.
4. The app derives month-end returns and historical statistics.
5. It generates rolling momentum/volatility features and fits the Random Forest.
6. Model estimates and historical statistics feed the risk/goal scoring rules.
7. Scores are adjusted and normalized into portfolio weights.
8. The Monte Carlo routine samples historical return rows with replacement and simulates ending values.
9. Streamlit renders the analysis in the selected view.

## External services and persistence

- **External data:** Yahoo Finance through `yfinance`; a working internet connection is required for analysis.
- **Application state:** The current results are held in Streamlit session state.
- **Persistence:** The supplied code does not implement a persistent user database or brokerage integration.
- **Local-only artifacts:** The original CSV/XLSX datasets and serialized encoder files are retained locally for reference but are not required by the current Streamlit application. These files are excluded from Git tracking. The Jupyter notebook is a separate analysis workflow and should not be assumed to match every behavior of the current app.

## Model boundary

The Random Forest is trained inside the analysis function using rolling historical examples from the downloaded ETF returns. The current implementation does not show a chronological holdout evaluation, a separately versioned model artifact, or a validation pipeline. Monte Carlo results are bootstrap scenarios based on historical return rows, not calibrated forecasts of future market outcomes.
