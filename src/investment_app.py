import math
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import streamlit as st
import streamlit.components.v1 as components

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Investment Recommender",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# SESSION STATE
# =========================================================
if "results" not in st.session_state:
    st.session_state["results"] = None
if "show_welcome" not in st.session_state:
    st.session_state["show_welcome"] = True

# =========================================================
# CSS HELPERS
# =========================================================

def inject_dark_welcome_css():
    st.markdown(
        """
        <style>
            html, body, [data-testid="stAppViewContainer"] {
                background: radial-gradient(circle at top, #020617, #000000 55%, #020617 100%);
                color: #e5e7eb;
                font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }
            .block-container {
                padding-top: 4rem;
                padding-bottom: 2rem;
            }
            [data-testid="stSidebar"] {
                background: #020617;
            }
            [data-testid="stSidebar"] * {
                color: #e5e7eb !important;
            }

            .welcome-shell {
                max-width: 1100px;
                margin: 0 auto;
                text-align: center;
            }
            .welcome-title {
                font-size: 40px;
                font-weight: 900;
                margin-bottom: 8px;
            }
            .welcome-subtitle {
                font-size: 15px;
                color: #9ca3af;
                margin-bottom: 24px;
            }

            div.stButton > button {
                background: #f97316;
                color: #0b1120;
                font-weight: 700;
                border-radius: 999px;
                border: none;
                padding: 0.7rem 2.4rem;
                font-size: 15px;
            }
            div.stButton > button:hover {
                background: #fb923c;
                color: #020617;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_light_app_css():
    st.markdown(
        """
        <style>
            html, body, [data-testid="stAppViewContainer"] {
                color: #0f172a;
                background-color: #f3f4f6;
                font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            }
            .block-container {
                padding-top: 1rem;
                padding-bottom: 2rem;
            }

            [data-testid="stSidebar"] {
                background: #020617;
            }
            [data-testid="stSidebar"] * {
                color: #e5e7eb !important;
            }
            .sidebar-title {
                font-size: 20px;
                font-weight: 800;
                padding-bottom: 12px;
            }

            /* nicer side nav */
            [data-testid="stSidebar"] div[role="radiogroup"] > label {
                display: flex;
                align-items: center;
                padding: 6px 10px;
                border-radius: 8px;
                margin-bottom: 4px;
                border: 1px solid transparent;
                cursor: pointer;
                font-size: 13px;
            }
            [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
                background: #111827;
                border-color: #4b5563;
            }
            [data-testid="stSidebar"] div[role="radiogroup"] > label div[role="radio"][aria-checked="true"] {
                background: #f97316;
            }

            .main-card {
                background: #ffffff;
                border-radius: 18px;
                padding: 24px 26px;
                box-shadow: 0 24px 60px rgba(15,23,42,0.18);
                border: 1px solid rgba(148,163,184,0.45);
            }

            .hero {
                background-image:
                    linear-gradient(rgba(15,23,42,0.85), rgba(15,23,42,0.9)),
                    url("https://images.pexels.com/photos/2102416/pexels-photo-2102416.jpeg");
                background-size: cover;
                background-position: center;
                border-radius: 18px;
                padding: 26px 24px;
                color: #f9fafb;
                margin-bottom: 18px;
            }
            .hero-title {
                font-size: 32px;
                font-weight: 900;
                margin-bottom: 4px;
            }

            .section-title {
                font-size: 20px;
                font-weight: 800;
                margin-top: 14px;
                margin-bottom: 8px;
                color: #0f172a;
            }

            .help-text {
                font-size: 12px;
                color: #4b5563;
            }

            .metric-card {
                background-color: #ffffff;
                border-radius: 14px;
                padding: 14px;
                border: 1px solid #e5e7eb;
                box-shadow: 0 8px 20px rgba(15,23,42,0.08);
            }
            .metric-label {
                font-size: 11px;
                text-transform: uppercase;
                letter-spacing: 0.12em;
                color: #6b7280;
                margin-bottom: 4px;
            }
            .metric-value {
                font-size: 22px;
                font-weight: 800;
                color: #111827;
            }
            .metric-caption {
                font-size: 12px;
                color: #6b7280;
            }

            .summary-box {
                background-color: #ffffff;
                border-radius: 14px;
                border: 1px solid #e5e7eb;
                padding: 16px;
                font-size: 13px;
                color: #111827;
            }

            div[data-testid="stNumberInput"] label,
            div[data-testid="stSlider"] label,
            div[data-testid="stSelectbox"] label {
                color: #111827 !important;
                font-weight: 600;
            }

            div.stButton > button {
                background: #374151;
                color: #f9fafb;
                font-weight: 600;
                border-radius: 999px;
                border: none;
                padding: 0.5rem 1.6rem;
            }
            div.stButton > button:hover {
                background: #111827;
                color: #f9fafb;
            }

            .stTable table, .stDataFrame table, .stTable th, .stTable td,
            .stDataFrame th, .stDataFrame td {
                color: #0f172a !important;
                font-size: 13px;
            }

            .footer {
                font-size: 11px;
                color: #9ca3af;
                text-align: center;
                margin-top: 25px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

# =========================================================
# WELCOME PAGE (DARK + FULLSCREEN ANIMATED LINE CHART)
# =========================================================

if st.session_state["show_welcome"]:
    inject_dark_welcome_css()

    st.markdown("<div class='welcome-shell'>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="welcome-title">Investment Recommender</div>
        <div class="welcome-subtitle">
            A futuristic, interactive dashboard to explore how different saving choices might grow over time.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Full page animated line chart (slim lines, slim axes)
    components.html(
        """
        <div style="width:100%;height:75vh;display:flex;justify-content:center;align-items:center;margin-bottom:24px;">
            <svg viewBox="0 0 100 60" preserveAspectRatio="none" style="width:95%;height:100%;">
                <style>
                    .axis-line { stroke:#1f2937; stroke-width:0.4; }
                    .axis-label { fill:#6b7280; font-size:2.5px; }
                    .up {
                        stroke:#22c55e;
                        stroke-width:0.9;
                        fill:none;
                        stroke-linecap:round;
                        stroke-linejoin:round;
                        stroke-dasharray:160;
                        stroke-dashoffset:160;
                        animation:drawUp 3.2s ease-in-out infinite alternate;
                    }
                    .down {
                        stroke:#ef4444;
                        stroke-width:0.9;
                        fill:none;
                        stroke-linecap:round;
                        stroke-linejoin:round;
                        stroke-dasharray:160;
                        stroke-dashoffset:160;
                        animation:drawDown 3.2s ease-in-out infinite alternate;
                    }
                    @keyframes drawUp {
                        0% { stroke-dashoffset:160; opacity:0.35; }
                        100% { stroke-dashoffset:0; opacity:1; }
                    }
                    @keyframes drawDown {
                        0% { stroke-dashoffset:160; opacity:0.3; }
                        100% { stroke-dashoffset:0; opacity:0.9; }
                    }
                </style>

                <!-- axes -->
                <line x1="7" y1="6" x2="7" y2="55" class="axis-line" />
                <line x1="7" y1="55" x2="95" y2="55" class="axis-line" />

                <!-- line going up & down -->
                <polyline class="up" points="7,50 18,43 30,45 42,37 54,31" />
                <polyline class="down" points="54,31 66,38 78,33" />
                <polyline class="up" points="78,33 88,22 95,26" />

                <!-- axis labels -->
                <text x="53" y="59" class="axis-label">time</text>
                <text x="4" y="11" class="axis-label" transform="rotate(-90 4,11)">value</text>
            </svg>
        </div>
        """,
        height=480,
    )

    if st.button("Get Started"):
        st.session_state["show_welcome"] = False
        st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# =========================================================
# MAIN APP (LIGHT)
# =========================================================
inject_light_app_css()

# =========================================================
# SIDEBAR NAVIGATION
# =========================================================
with st.sidebar:
    st.markdown("<div class='sidebar-title'>Investment Recommender</div>", unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "💼 ETF Portfolio", "📈 Growth Chart", "🎲 Monte Carlo", "🎯 Summary & Goal", "ℹ️ About"],
    )

# =========================================================
# TWO-WAY SYNC CALLBACKS
# =========================================================
def sync_salary_from_number():
    st.session_state.salary_slider = st.session_state.salary_number

def sync_salary_from_slider():
    st.session_state.salary_number = st.session_state.salary_slider

def sync_pct_from_number():
    st.session_state.pct_slider = st.session_state.pct_number

def sync_pct_from_slider():
    st.session_state.pct_number = st.session_state.pct_slider

def sync_years_from_number():
    st.session_state.years_slider = st.session_state.years_number

def sync_years_from_slider():
    st.session_state.years_number = st.session_state.years_slider

# =========================================================
# MAIN CONTAINER START
# =========================================================
st.markdown("<div class='main-card'>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="hero">
        <div class="hero-title">Investment Recommender</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# INPUTS
# =========================================================
st.markdown("<div class='section-title'>Enter Your Investment Inputs</div>", unsafe_allow_html=True)

col_in1, col_in2 = st.columns(2)

# ========= SESSION DEFAULTS (only once) =========
if "salary_number" not in st.session_state:
    st.session_state.salary_number = 60000
if "salary_slider" not in st.session_state:
    st.session_state.salary_slider = 60000

if "pct_number" not in st.session_state:
    st.session_state.pct_number = 15
if "pct_slider" not in st.session_state:
    st.session_state.pct_slider = 15

if "years_number" not in st.session_state:
    st.session_state.years_number = 10
if "years_slider" not in st.session_state:
    st.session_state.years_slider = 10


# ========= SYNC FUNCTIONS =========
def sync_salary_number():
    st.session_state.salary_slider = st.session_state.salary_number

def sync_salary_slider():
    st.session_state.salary_number = st.session_state.salary_slider

def sync_pct_number():
    st.session_state.pct_slider = st.session_state.pct_number

def sync_pct_slider():
    st.session_state.pct_number = st.session_state.pct_slider

def sync_years_number():
    st.session_state.years_slider = st.session_state.years_number

def sync_years_slider():
    st.session_state.years_number = st.session_state.years_slider


with col_in1:
    # SALARY
    salary_number = st.number_input(
        "Type salary:",
        min_value=1000,
        max_value=1_000_000,
        step=1000,
        key="salary_number",
        on_change=sync_salary_number,
    )

    salary_slider = st.slider(
        "Or adjust salary with slider:",
        min_value=1000,
        max_value=1_000_000,
        step=5000,
        key="salary_slider",
        on_change=sync_salary_slider,
    )

    salary = st.session_state.salary_slider
    st.markdown(
        f"<span class='help-text'>Using <strong>${salary:,.0f}</strong> as your annual salary.</span>",
        unsafe_allow_html=True,
    )

    # PERCENTAGE
    pct_number = st.number_input(
        "Type % of salary to invest:",
        min_value=1,
        max_value=80,
        step=1,
        key="pct_number",
        on_change=sync_pct_number,
    )

    pct_slider = st.slider(
        "Or adjust % with slider:",
        min_value=1,
        max_value=80,
        step=1,
        key="pct_slider",
        on_change=sync_pct_slider,
    )

    investment_percentage = st.session_state.pct_slider
    st.markdown(
        f"<span class='help-text'>Using <strong>{investment_percentage}%</strong> of salary as your investment rate.</span>",
        unsafe_allow_html=True,
    )


with col_in2:
    # YEARS
    years_number = st.number_input(
        "Type years:",
        min_value=1,
        max_value=60,
        step=1,
        key="years_number",
        on_change=sync_years_number,
    )

    years_slider = st.slider(
        "Or adjust years with slider:",
        min_value=1,
        max_value=60,
        step=1,
        key="years_slider",
        on_change=sync_years_slider,
    )

    years = st.session_state.years_slider
    st.markdown(
        f"<span class='help-text'>Using a time horizon of <strong>{years} years</strong>.</span>",
        unsafe_allow_html=True,
    )

    risk = st.selectbox("Risk Tolerance", ["low", "medium", "high"], index=1)
    goal = st.selectbox("Investment Goal", ["retirement", "education", "housing", "general"], index=0)

st.write("**Target Amount for Your Goal**")
target = st.number_input(
    f"Target amount for {goal.title()} (USD):",
    min_value=1_000,
    max_value=10_000_000,
    value=50_000,
    step=1_000,
)
monthly_investment = ((investment_percentage / 100) * salary) / 12
st.markdown(
    f"<span class='help-text'>You will invest <strong>${monthly_investment:,.2f} per month</strong> "
    f"for <strong>{years} years</strong> toward <strong>{goal.title()}</strong>.</span>",
    unsafe_allow_html=True,
)

# =========================================================
# ETF UNIVERSE & RISK / GOAL MODELS
# =========================================================
ETFS = {
    "VTI": "US Total Stock Market",
    "SCHD": "US Dividend Equity",
    "QQQ": "Nasdaq 100 (Tech Growth)",
    "ARKK": "Disruptive Innovation ETF",
    "VXUS": "International Stocks",
    "BND": "US Aggregate Bonds",
    "IEF": "Intermediate Treasuries",
    "SHY": "Short-term Treasuries",
    "VNQ": "US Real Estate",
}

BASE_WEIGHTS = {
    "low": {
        "VTI": 0.15,
        "SCHD": 0.15,
        "QQQ": 0.00,
        "ARKK": 0.00,
        "VXUS": 0.10,
        "BND": 0.30,
        "IEF": 0.15,
        "SHY": 0.10,
        "VNQ": 0.05,
    },
    "medium": {
        "VTI": 0.30,
        "SCHD": 0.15,
        "QQQ": 0.10,
        "ARKK": 0.00,
        "VXUS": 0.20,
        "BND": 0.15,
        "IEF": 0.05,
        "SHY": 0.05,
        "VNQ": 0.10,
    },
    "high": {
        "VTI": 0.25,
        "SCHD": 0.05,
        "QQQ": 0.30,
        "ARKK": 0.15,
        "VXUS": 0.15,
        "BND": 0.05,
        "IEF": 0.00,
        "SHY": 0.00,
        "VNQ": 0.05,
    },
}

GOAL_FACTORS = {
    "retirement": {
        "VTI": 1.2,
        "SCHD": 1.1,
        "QQQ": 1.1,
        "ARKK": 1.0,
        "VXUS": 1.1,
        "BND": 0.9,
        "IEF": 1.0,
        "SHY": 1.0,
        "VNQ": 0.9,
    },
    "education": {
        "VTI": 1.0,
        "SCHD": 1.1,
        "QQQ": 0.9,
        "ARKK": 0.7,
        "VXUS": 1.0,
        "BND": 1.2,
        "IEF": 1.2,
        "SHY": 1.1,
        "VNQ": 0.9,
    },
    "housing": {
        "VTI": 0.9,
        "SCHD": 1.0,
        "QQQ": 0.7,
        "ARKK": 0.5,
        "VXUS": 0.9,
        "BND": 1.4,
        "IEF": 1.3,
        "SHY": 1.2,
        "VNQ": 1.2,
    },
    "general": {
        "VTI": 1.1,
        "SCHD": 1.1,
        "QQQ": 1.0,
        "ARKK": 0.9,
        "VXUS": 1.1,
        "BND": 1.0,
        "IEF": 1.0,
        "SHY": 1.0,
        "VNQ": 1.0,
    },
}

GOAL_TEXT = {
    "retirement": "Retirement uses diversified global equities with some bonds for stability, tilted to long-term growth.",
    "education": "Education is usually medium-term, so the mix balances growth with stronger bond and treasury exposure.",
    "housing": "Housing emphasizes capital preservation: higher bond and treasury allocation plus some real estate and equities.",
    "general": "General wealth building uses a diversified blend of equities, dividends, bonds, and some growth exposure.",
}

# =========================================================
# ANALYSIS ENGINE (DATA + ML + RISK MODEL)
# =========================================================
def run_full_analysis(
    salary: float,
    investment_percentage: float,
    years: int,
    risk: str,
    goal: str,
):
    tickers = list(ETFS.keys())
    data = yf.download(tickers, start="2012-01-01", auto_adjust=True, progress=False)["Close"]
    monthly_returns = data.resample("ME").ffill().pct_change().dropna()

    def max_drawdown(series):
        cumulative = (1 + series).cumprod()
        peak = cumulative.cummax()
        return (cumulative / peak - 1).min()

    stats = pd.DataFrame(
        {
            "Annualized Return": monthly_returns.mean() * 12,
            "Annualized Volatility": monthly_returns.std() * np.sqrt(12),
            "Max Drawdown": monthly_returns.apply(max_drawdown),
        }
    )
    stats["Sharpe Ratio"] = (stats["Annualized Return"] - 0.02) / stats["Annualized Volatility"]

    # ML: RandomForest forward 12m return
    features = []
    for ticker in monthly_returns.columns:
        r = monthly_returns[ticker]
        for i in range(12, len(r) - 12):
            mom12 = (1 + r[i - 12 : i]).prod() - 1
            vol12 = r[i - 12 : i].std()
            fwd12 = (1 + r[i : i + 12]).prod() - 1
            features.append([ticker, mom12, vol12, fwd12])

    df_feat = pd.DataFrame(features, columns=["Ticker", "Momentum12", "Volatility12", "FwdReturn12"])
    X = df_feat[["Momentum12", "Volatility12"]]
    y = df_feat["FwdReturn12"]

    model = RandomForestRegressor(n_estimators=150, random_state=42)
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

    # Risk-specific metric scores
    metrics = final[["Annualized Return", "PredictedReturn", "Sharpe Ratio", "Annualized Volatility"]].copy()
    z = (metrics - metrics.mean()) / metrics.std()

    metric_scores = {}
    for t in tickers:
        zr, zp, zs, zv = z.loc[t, ["Annualized Return", "PredictedReturn", "Sharpe Ratio", "Annualized Volatility"]]
        if risk == "low":
            score = 0.20 * zr + 0.20 * zp + 0.40 * zs - 0.40 * zv
        elif risk == "medium":
            score = 0.35 * zr + 0.35 * zp + 0.20 * zs - 0.10 * zv
        else:
            score = 0.45 * zr + 0.45 * zp + 0.05 * zs - 0.05 * zv
        metric_scores[t] = score

    base = BASE_WEIGHTS[risk]
    factors = GOAL_FACTORS.get(goal, GOAL_FACTORS["general"])
    scores = {}
    for t in tickers:
        base_weight = base.get(t, 0.0)
        factor = factors.get(t, 1.0)
        mscore = metric_scores[t]
        adj = max(0.6, 1.0 + 0.25 * mscore)
        scores[t] = base_weight * factor * adj

    scores_series = pd.Series(scores)
    scores_series = scores_series.clip(lower=0)
    if scores_series.sum() == 0:
        scores_series += 1.0
    portfolio = scores_series / scores_series.sum()

    recommendations = final.copy()
    recommendations["Score"] = scores_series
    recommendations = recommendations.sort_values("Score", ascending=False)

    # Monte Carlo
    rng = np.random.default_rng(42)
    sel = list(portfolio.index)
    weights = portfolio.values
    R = monthly_returns[sel].dropna()
    n_months = years * 12
    n_sims = 2000
    monthly_investment_local = ((investment_percentage / 100) * salary) / 12

    sim_results = []
    for _ in range(n_sims):
        idx = rng.choice(np.arange(len(R)), size=n_months, replace=True)
        sampled = R.iloc[idx]
        port_monthly = (sampled * weights).sum(axis=1)
        value = 0.0
        for rr in port_monthly:
            value = value * (1 + rr) + monthly_investment_local
        sim_results.append(value)

    sim_results = np.array(sim_results)
    p10, p50, p90 = np.percentile(sim_results, [10, 50, 90])
    exp_return = float((portfolio * stats["Annualized Return"]).sum())
    final_avg = float(sim_results.mean())

    return {
        "monthly_returns": monthly_returns,
        "stats": stats,
        "pred_df": pred_df,
        "final": final,
        "recommendations": recommendations,
        "portfolio": portfolio,
        "sim_results": sim_results,
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "exp_return": exp_return,
        "final_avg": final_avg,
    }

# =========================================================
# RUN ANALYSIS BUTTON
# =========================================================
if st.button("Analyze Portfolio"):
    with st.spinner("Running AI + ML analysis and Monte Carlo simulation..."):
        st.session_state["results"] = run_full_analysis(
            salary=salary,
            investment_percentage=investment_percentage,
            years=years,
            risk=risk,
            goal=goal,
        )
    st.success("Analysis complete. Use the menu on the left to explore each section.")

res = st.session_state["results"]

if res is None:
    st.info("Run **Analyze Portfolio** above to see the dashboard, charts, Monte Carlo, and ETF portfolio.")
else:
    portfolio = res["portfolio"]
    stats = res["stats"]
    recommendations = res["recommendations"]
    sim_results = res["sim_results"]
    p10, p50, p90 = res["p10"], res["p50"], res["p90"]
    exp_return, final_avg = res["exp_return"], res["final_avg"]
    total_contrib = monthly_investment * years * 12

    # ========================= DASHBOARD =========================
    if page == "🏠 Dashboard":
        st.markdown("<div class='section-title'>Dashboard Overview</div>", unsafe_allow_html=True)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Monthly Investment</div>
                    <div class="metric-value">${monthly_investment:,.2f}</div>
                    <div class="metric-caption">Based on {investment_percentage}% of salary</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Time Horizon</div>
                    <div class="metric-value">{years} yrs</div>
                    <div class="metric-caption">{years*12} months</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Total Contributions</div>
                    <div class="metric-value">${total_contrib:,.0f}</div>
                    <div class="metric-caption">If you stay consistent</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c4:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">Expected Annual Return</div>
                    <div class="metric-value">{exp_return*100:.2f}%</div>
                    <div class="metric-caption">Weighted by ETF mix</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.write("")
        st.markdown("<div class='section-title'>Quick Interpretation</div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            - The portfolio's expected annual return is about **{exp_return*100:.2f}%**.  
            - Across 2,000 simulations, the median final wealth was **${p50:,.0f}**.  
            - Over {years} years you contribute about **${total_contrib:,.0f}**; the rest of the projected value comes from potential market growth.
            """
        )
        st.markdown(
            """
            **How risk levels behave in this model:**

            - **Low risk:** heavier in BND, IEF, SHY (bonds & Treasuries), smaller allocation to QQQ/ARKK.  
            - **Medium risk:** balanced exposure to VTI, VXUS, SCHD, with moderate QQQ and bonds.  
            - **High risk:** aggressive tilt to QQQ and ARKK, with smaller bond allocation and more growth.
            """
        )

    # ======================== ETF PORTFOLIO =======================
    elif page == "💼 ETF Portfolio":
        st.markdown("<div class='section-title'>ETF Portfolio Breakdown</div>", unsafe_allow_html=True)

        st.write("**ETFs ranked for your goal and risk profile:**")
        for t in recommendations.sort_values("Score", ascending=False).index:
            st.write(f"- **{t}** – {ETFS[t]}")

        st.write("")
        st.write("### Portfolio Weights (%)")

        weights_df = pd.DataFrame(
            {
                "Ticker": portfolio.index,
                "Fund Name": [ETFS[t] for t in portfolio.index],
                "Percent Invested (%)": (portfolio.values * 100).round(2),
            }
        )
        weights_df.index = np.arange(1, len(weights_df) + 1)
        weights_df.index.name = "#"
        st.table(weights_df)

        fig, ax = plt.subplots(figsize=(5, 5))
        wedges, texts, autotexts = ax.pie(
            portfolio.values,
            autopct="%1.1f%%",
            startangle=90,
            textprops={"color": "white", "fontsize": 9},
        )
        ax.set_title("Recommended Portfolio Allocation")
        ax.legend(
            wedges,
            [f"{t} – {ETFS[t]}" for t in portfolio.index],
            title="ETFs",
            loc="center left",
            bbox_to_anchor=(1, 0.5),
        )
        st.pyplot(fig)

    # ======================== GROWTH CHART ========================
    elif page == "📈 Growth Chart":
        st.markdown("<div class='section-title'>Growth Projection (Simple Model)</div>", unsafe_allow_html=True)

        col_chart, col_ctrl = st.columns([2, 1])

        with col_ctrl:
            st.write("**Adjust this chart (quick demo – does not rerun ML):**")
            chart_monthly = st.number_input(
                "Monthly investment for chart ($):",
                min_value=100.0,
                max_value=200_000.0,
                value=float(monthly_investment),
                step=100.0,
                key="chart_monthly",
            )
            chart_years = st.slider(
                "Years for chart:",
                min_value=1,
                max_value=60,
                value=years,
                step=1,
                key="chart_years",
            )
            default_return = max(3.0, round(exp_return * 100, 1))
            chart_return = st.slider(
                "Assumed average annual return (%):",
                min_value=1.0,
                max_value=20.0,
                value=default_return,
                step=0.5,
                key="chart_return",
            )

            months_chart = chart_years * 12
            vals_chart, contrib_chart = [], []
            v, c = 0.0, 0.0
            for _ in range(months_chart):
                v = v * (1 + chart_return / 100 / 12) + chart_monthly
                c += chart_monthly
                vals_chart.append(v)
                contrib_chart.append(c)

        with col_chart:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(vals_chart, label="Portfolio Value", color="#2563eb", linewidth=3)
            ax.plot(contrib_chart, label="Total Contributions", color="#9ca3af", linestyle="--")
            ax.set_xlabel("Months")
            ax.set_ylabel("Value ($)")
            ax.set_title("Projected Growth (simple compounding model)")
            ax.legend()
            st.pyplot(fig)

    # ========================== MONTE CARLO =======================
    elif page == "🎲 Monte Carlo":
        st.markdown("<div class='section-title'>Monte Carlo Simulation</div>", unsafe_allow_html=True)
        st.write(
            "We use historical ETF volatility to simulate many possible paths and estimate a range of potential final outcomes."
        )

        st.write(f"**Bad market (10% scenario):** ${p10:,.0f}")
        st.write(f"**Average market (50% scenario):** ${p50:,.0f}")
        st.write(f"**Good market (90% scenario):** ${p90:,.0f}")
        st.write("These are Monte Carlo–predicted end values for your portfolio.")

        fig2, ax2 = plt.subplots(figsize=(7, 4))
        ax2.hist(sim_results, bins=50, color="#60a5fa", edgecolor="black")
        ax2.set_title("Monte Carlo Simulation of Final Wealth")
        ax2.set_xlabel("Final Wealth ($)")
        ax2.set_ylabel("Frequency")
        st.pyplot(fig2)

    # ======================== SUMMARY & GOAL ======================
    elif page == "🎯 Summary & Goal":
        risk_descriptions = {
            "low": "Your portfolio is positioned conservatively, prioritizing stability.",
            "medium": "Your portfolio balances growth potential with risk management.",
            "high": "Your portfolio is positioned for higher growth potential, with greater market risk."
        }

        st.markdown(
            f"Your target is **${target:,.0f}**. "
            f"{risk_descriptions.get(risk.lower(), '')}"
        )

        st.markdown("<div class='section-title'>Goal Progress Summary</div>", unsafe_allow_html=True)

        st.markdown(
            f"""
            <div class="summary-box">
            <strong>Goal:</strong> {goal.title()}<br>
            <strong>Target amount:</strong> ${target:,.0f}<br>
            <strong>Median projected wealth (Monte Carlo):</strong> ${p50:,.0f}<br>
            <strong>Average projected wealth:</strong> ${final_avg:,.0f}<br>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r_annual = max(exp_return, 0.0001)
        r_monthly = r_annual / 12
        n_current = years * 12

        # --------- Option A logic: use full Monte Carlo range ----------
        if target < p10:
            # Target is below even the bad-case outcome
            st.success(
                f"Even in the **bad market** scenario (~${p10:,.0f}), your portfolio is projected "
                f"to exceed your target of **${target:,.0f}**. You are conservatively positioned."
            )

        elif p10 <= target <= p90:
            # Target is inside the simulated range
            if p50 >= target:
                st.success(
                    f"Your target of **${target:,.0f}** lies within the Monte Carlo range "
                    f"(${p10:,.0f} – ${p90:,.0f}), and the median projection (~${p50:,.0f}) "
                    f"meets or slightly exceeds it. Your plan is broadly on track."
                )
            else:
                st.info(
                    f"Your target of **${target:,.0f}** lies inside the Monte Carlo range "
                    f"(${p10:,.0f} – ${p90:,.0f}). Some simulated paths fall short, others exceed it, "
                    f"so the goal is **possible but not guaranteed**. Consider increasing contributions "
                    f"or extending the duration if you want higher confidence."
                )

        else:
            # target > p90 → only now show shortfall + suggestions
            shortfall = target - p50
            
            st.write(f"You are short by **${shortfall:,.0f}** to reach your target.")

            # Option 1: same monthly, extra years
            try:
                n_needed = math.log(target * r_monthly / monthly_investment + 1) / math.log(1 + r_monthly)
                years_needed = n_needed / 12
                extra_years = max(0, years_needed - years)
            except (ValueError, ZeroDivisionError):
                years_needed = years
                extra_years = 0

            # Option 2: same years, higher monthly
            try:
                fv_factor = ((1 + r_monthly) ** n_current - 1) / r_monthly
                monthly_required = target / fv_factor
                extra_monthly = monthly_required - monthly_investment
            except ZeroDivisionError:
                monthly_required = monthly_investment
                extra_monthly = 0

            st.info(
                f"To move closer to your target, you could either:\n"
                f"- Keep investing about **${monthly_investment:,.2f}/month**, but extend the horizon to roughly "
                f"**{years_needed:,.1f} years** (≈ **{extra_years:,.1f} extra years**).\n"
                f"- Or keep the **{years}-year** horizon, but increase your monthly amount to about "
                f"${monthly_required:,.2f}/month (≈ ${extra_monthly:,.2f} more each month)."
            )

        st.write("")
        st.markdown("### High-Level Summary")
        st.markdown(
            f"""
            - Monthly investment: **${monthly_investment:,.2f}**  
            - Duration: **{years} years** ({years*12} months)  
            - Expected annual portfolio return (weighted): **{exp_return*100:.2f}%**  

            **Monte Carlo projected outcomes (final wealth):**
            - Bad market (10%): **${p10:,.0f}**  
            - Median market (50%): **${p50:,.0f}**  
            - Good market (90%): **${p90:,.0f}**  
            """
        )

    # ============================== ABOUT ==========================
    elif page == "ℹ️ About":
        st.markdown("<div class='section-title'>ℹ️ About This Project</div>", unsafe_allow_html=True)
        st.markdown(
            """
            This app is designed as a **realistic, presentation-ready investment demo**.

            It combines:
            - User inputs (salary, savings %, years, goal, risk)
            - Historical ETF data from Yahoo Finance
            - A RandomForestRegressor model to estimate forward returns
            - Professional-style risk/goal allocation models for multiple ETFs
            - Monte Carlo simulation to show a range of possible outcomes

            It is **for education only** and **not** personal financial advice.
            """
        )

# MAIN CARD END
st.markdown("</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='footer'>© 2025 AI Investment Recommender • Educational use only.</div>",
    unsafe_allow_html=True,
)
