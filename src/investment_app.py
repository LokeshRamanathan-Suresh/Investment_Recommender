## Libraries
import streamlit as st

import yfinance as yf

import pandas as pd

import numpy as np

from sklearn.ensemble import RandomForestRegressor

import matplotlib.pyplot as plt
## Streamlit Page Setup

st.set_page_config(page_title="AI Investment Recommender", page_icon="💹", layout="centered")

st.title("AI + ML Investment Recommender System")

st.markdown("This app helps you plan your investments using AI predictions and live market data.")

## User Inputs

st.sidebar.header("User Inputs")

salary = st.sidebar.number_input("Enter your **annual salary (USD)**:", min_value=1000, step=500, value=60000)

investment_percentage = st.sidebar.slider("What % of your salary will you invest?", 1, 50, 15)

risk = st.sidebar.selectbox("Risk Tolerance:", ["low", "medium", "high"])

goal = st.sidebar.selectbox("Investment Goal:", ["housing", "education", "retirement", "general"])

years = st.sidebar.slider("Investment Duration (Years):", 1, 40, 10)

target = st.sidebar.number_input(f"Enter your Target Amount for {goal.title()} (USD):", min_value=1000, value=50000)

monthly_investment = ((investment_percentage / 100) * salary) / 12

st.write(f"You will invest **${monthly_investment:.2f} per month** for **{years} years.**")

## ETFs Setup

etfs = {
    "VTI": "US Total Stock Market",
    "QQQ": "Nasdaq 100 (Tech Growth)",
    "VXUS": "International Stocks",
    "BND": "US Bond Market",
    "VNQ": "Real Estate ETF",
}

## Run Analysis Button

if st.button("Run Investment Analysis"):

    ## Fetch Market Data

    st.info("📈 Fetching live market data...")

    data = yf.download(list(etfs.keys()), start="2015-01-01", auto_adjust=True, progress=False)["Close"]

    monthly_returns = data.resample("M").ffill().pct_change().dropna()

   ## Calculate Stateistics

    def max_drawdown(series):

        cumulative = (1 + series).cumprod()

        peak = cumulative.cummax()

        return (cumulative / peak - 1).min()

    stats = pd.DataFrame({

        "Annualized Return": monthly_returns.mean() * 12,

        "Annualized Volatility": monthly_returns.std() * np.sqrt(12),

        "Max Drawdown": monthly_returns.apply(max_drawdown)
    })

    stats["Sharpe Ratio"] = (stats["Annualized Return"] - 0.02) / stats["Annualized Volatility"]

    ## Machine Learning Predictions

    features = []

    for ticker in monthly_returns.columns:

        r = monthly_returns[ticker]

        for i in range(12, len(r) - 12):

            mom12 = (1 + r[i-12:i]).prod() - 1

            vol12 = r[i-12:i].std()

            fwd12 = (1 + r[i:i+12]).prod() - 1

            features.append([ticker, mom12, vol12, fwd12])

    df_feat = pd.DataFrame(features, columns=["Ticker", "Momentum12", "Volatility12", "FwdReturn12"])

    X = df_feat[["Momentum12", "Volatility12"]]

    y = df_feat["FwdReturn12"]

    model = RandomForestRegressor(n_estimators=100, random_state=42)

    model.fit(X, y)

    predictions = []

    for t in monthly_returns.columns:

        r = monthly_returns[t].dropna()

        mom12 = (1 + r.tail(12)).prod() - 1

        vol12 = r.tail(12).std()

        pred_return = model.predict([[mom12, vol12]])[0]

        predictions.append((t, pred_return))

    pred_df = pd.DataFrame(predictions, columns=["Ticker", "PredictedReturn"])

    final = stats.join(pred_df.set_index("Ticker"))

    st.subheader("🔮 AI Prediction Summary")

    for t, pred in zip(pred_df["Ticker"], pred_df["PredictedReturn"]):

        st.write(f"**{t}** → Predicted 1-year growth ≈ **{pred*100:.2f}%**")

    ## Apply Goal and Risk Preferences

    goal_weights = {
        "housing": {"VTI":0.25, "QQQ":0.10, "VXUS":0.10, "BND":0.40, "VNQ":0.15},
        "education": {"VTI":0.30, "QQQ":0.10, "VXUS":0.10, "BND":0.35, "VNQ":0.15},
        "retirement": {"VTI":0.40, "QQQ":0.20, "VXUS":0.20, "BND":0.10, "VNQ":0.10},
        "general": {"VTI":0.35, "QQQ":0.20, "VXUS":0.20, "BND":0.15, "VNQ":0.10},
    }

    risk_factors = {"low":0.6, "medium":0.8, "high":1.0}

    scored = final.copy()

    for t in etfs.keys():

        goal_weight = goal_weights.get(goal, goal_weights["general"]).get(t, 0.2)

        risk_mult = risk_factors.get(risk, 0.8)

        scored.loc[t, "Score"] = (

            0.5 * scored.loc[t, "Annualized Return"] +

            0.3 * scored.loc[t, "PredictedReturn"] +

            0.2 * scored.loc[t, "Sharpe Ratio"]

        ) * goal_weight * risk_mult

    recommendations = scored.sort_values(by="Score", ascending=False)

    portfolio = recommendations["Score"] / recommendations["Score"].sum()

    portfolio = portfolio.clip(lower=0)

    portfolio = portfolio / portfolio.sum()

    ## Portfolio Results

    st.subheader("Top Recommended ETFs")

    for t in recommendations.index:

        st.write(f"**{t}** - {etfs[t]}")

    st.write("### 💼 Portfolio Weights (%)")
    
    st.dataframe((portfolio * 100).round(2))

    # Pie Chart

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.pie(portfolio, labels=portfolio.index, autopct="%1.1f%%", startangle=90)

    ax.set_title("Recommended Portfolio Allocation")

    st.pyplot(fig)

    ## Monte Carlo Simulation

    rng = np.random.default_rng(42)

    sel = list(portfolio.index)

    weights = portfolio.values

    R = monthly_returns[sel].dropna()

    n_months = years * 12

    n_sims = 2000

    sim_results = []

    for _ in range(n_sims):

        idx = rng.choice(np.arange(len(R)), size=n_months, replace=True)

        sampled = R.iloc[idx]

        port_monthly = (sampled * weights).sum(axis=1)

        value = 0

        for r in port_monthly:

            value = value * (1 + r) + monthly_investment

        sim_results.append(value)

    sim_results = np.array(sim_results)

    p10, p50, p90 = np.percentile(sim_results, [10, 50, 90])

    st.subheader("🎲 Monte Carlo Results")

    st.write(f"**10% (Bad Market):** ${p10:,.0f}")

    st.write(f"**50% (Average):** ${p50:,.0f}")

    st.write(f"**90% (Great Market):** ${p90:,.0f}")

    fig2, ax2 = plt.subplots()

    ax2.hist(sim_results, bins=50, color="skyblue", edgecolor="black")

    ax2.set_title("Monte Carlo Simulation of Final Wealth")
    
    ax2.set_xlabel("Final Wealth ($)")

    ax2.set_ylabel("Frequency")

    st.pyplot(fig2)

    ## Goal Progress Tracker

    st.subheader("🎯 Goal Progress")

    st.write(f"Your Target for {goal.title()}: **${target:,.0f}**")

    if p50 >= target:

        st.success("You are on track to reach your goal!")

    else:

        shortfall = target - p50

        percent = (p50 / target) * 100

        st.warning(f"You may fall short by about ${shortfall:,.0f}. You’ve achieved {percent:.1f}% of your target so far.")

    ## Final Summary

    exp_return = (portfolio * stats["Annualized Return"]).sum()

    final_avg = np.mean(sim_results)

    st.header("📘 Final Investment Summary")

    st.write(f"**Goal:** {goal.title()}")

    st.write(f"**Risk:** {risk.title()}")

    st.write(f"**Expected Annual Return:** {exp_return*100:.2f}%")

    st.write(f"**Average Projected Wealth:** ${final_avg:,.0f}")
    
    st.write(f"**Range of Outcomes:** ${p10:,.0f} - ${p90:,.0f}")