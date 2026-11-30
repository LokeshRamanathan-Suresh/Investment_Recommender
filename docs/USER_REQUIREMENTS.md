# User Requirements and Implementation Status

## Purpose

This document translates the original user needs into reviewable requirements and records how the current Streamlit application addresses each one. It distinguishes implemented functionality from partial implementation and outstanding gaps.

The original user needs are preserved separately in [`USER_NEEDS.md`](USER_NEEDS.md). This document describes the current application; it does not claim that every original need has been fully implemented.

## Requirements and acceptance criteria

### UR-01: Capture the investor profile

**Original need:** Allow users to provide personal and financial information, including age, income, and risk tolerance, to create an investment profile.

**Current implementation:** The interface collects annual salary, the percentage of salary to invest, investment horizon, risk tolerance, financial goal, and target amount. It does not collect the user's age.

**Acceptance criteria:**
- The user can enter an annual salary and investment percentage.
- The user can select an investment horizon and risk-tolerance level.
- The user can select a financial goal and enter a target amount.
- The application calculates the monthly contribution from salary and investment percentage.
- The interface does not represent age as a collected input unless that feature is implemented.

**Status:** Partially Implemented — age is not collected.

### UR-02: Provide personalized investment recommendations

**Original need:** Generate understandable allocation suggestions across stocks, bonds, and cash based on the user's profile and investment goals.

**Current implementation:** The application calculates normalized allocations across a nine-ETF universe using historical statistics, Random Forest return estimates, risk-profile coefficients, and goal multipliers. The ETF universe includes equity, bond, international equity, and real-estate funds. It does not implement a separate cash allocation bucket.

**Acceptance criteria:**
- The application displays recommended ETF weights for the selected risk profile and goal.
- The displayed ETF weights are nonnegative and normalized to sum to 100% (subject to display rounding).
- The ETF portfolio view identifies the funds and their allocation weights.
- The application clearly identifies that the allocation is an educational model output, not individualized financial advice.
- A separate cash allocation must not be claimed unless implemented.

**Status:** Partially Implemented — ETF allocations are provided, but there is no separate cash allocation.

### UR-03: Explain recommendations

**Original need:** Explain each recommended allocation, including its rationale and potential risks or benefits.

**Current implementation:** The application provides portfolio-level metrics and interpretation, along with ETF rankings, weights, and educational-use messaging. The available documentation does not establish that every ETF allocation receives an individual, detailed explanation of its rationale and risks.

**Acceptance criteria:**
- The application displays the portfolio metrics and interpretation available in the current interface.
- ETF names and allocation weights are visible in the portfolio view.
- Limitations and the educational nature of the results are disclosed.
- Per-ETF rationale and risk explanations should be treated as a remaining enhancement unless verified in the interface.

**Status:** Partially Implemented — portfolio-level interpretation is available; detailed explanations for every ETF are not established.

### UR-04: Allow scenario exploration

**Original need:** Let users change inputs such as risk level or investment amount to explore alternative strategies and outcomes.

**Current implementation:** Users can change salary, investment percentage, investment horizon, risk tolerance, goal, and target amount. The application includes a separate growth illustration and Monte Carlo simulation. The Growth Chart is an independent compounding illustration and does not rerun the machine-learning or Monte Carlo analysis.

**Acceptance criteria:**
- Users can change the supported investment inputs and view the resulting application outputs.
- Changes to supported analysis inputs update the associated analysis when the application reruns it.
- The Growth Chart is identified as a separate illustration and is not presented as a rerun of the machine-learning or Monte Carlo analysis.
- Monte Carlo outputs are described as simulations based on historical returns, not guaranteed outcomes.

**Status:** Implemented for the supported input controls and scenario views, subject to the stated separation between the Growth Chart and the main analysis.

### UR-05: Provide a user-friendly interface

**Original need:** Present recommendations in a simple, intuitive interface using charts or visual aids where appropriate.

**Current implementation:** The application is organized into Streamlit views for Dashboard, ETF Portfolio, Growth Chart, Monte Carlo, Summary & Goal, and About. It uses metrics, tables, charts, and percentile summaries.

**Acceptance criteria:**
- Users can navigate the available Streamlit views.
- Portfolio allocations and simulation outputs are presented through readable tables, metrics, or charts.
- The application provides an educational-use disclaimer and communicates important modeling limitations.

**Status:** Implemented, subject to continued usability testing.

## Known implementation limitations

- The interface does not collect age.
- There is no separate cash allocation bucket.
- Detailed rationale and risk/benefit explanations for every individual ETF allocation are not established by the current implementation documentation.
- The Random Forest workflow does not report a chronological holdout evaluation or out-of-sample model metrics.
- Monte Carlo outcomes are bootstrap simulations based on historical monthly returns; they are not guarantees or calibrated forecasts.
- The Growth Chart is a separate compounding illustration and does not rerun the machine-learning or Monte Carlo analysis.
- The application does not connect to brokerage accounts, execute trades, or persist portfolios in a database.

## Status definitions

- **Implemented:** The documented current application provides the requirement's core functionality.
- **Partially Implemented:** Some of the requirement is available, but one or more stated elements are missing or not established.
- **Not Implemented:** The current application does not provide the requirement.

## Maintenance note

Update this document when application behavior changes. Acceptance criteria should be verified against the running application before changing a requirement's status to Implemented.
