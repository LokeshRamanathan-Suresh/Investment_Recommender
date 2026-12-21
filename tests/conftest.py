from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_FILE = PROJECT_ROOT / "src" / "investment_app.py"


def _build_market_data(seed: int = 1234, periods: int = 108) -> pd.DataFrame:
    """Make reproducible monthly adjusted-close prices for all project ETFs."""
    source = np.random.default_rng(seed)
    tickers = ["VTI", "SCHD", "QQQ", "ARKK", "VXUS", "BND", "IEF", "SHY", "VNQ"]
    dates = pd.date_range("2012-01-31", periods=periods, freq="ME")
    columns = {}
    for index, ticker in enumerate(tickers):
        monthly_returns = source.normal(loc=0.004 + index * 0.0002, scale=0.025 + index * 0.001, size=periods)
        monthly_returns = np.clip(monthly_returns, -0.20, 0.20)
        columns[ticker] = 100.0 * np.cumprod(1.0 + monthly_returns)
    close = pd.DataFrame(columns, index=dates)
    close.columns = pd.MultiIndex.from_product([["Close"], close.columns])
    return close


@pytest.fixture

def analysis_context(monkeypatch):
    """Compile the real analysis function without executing Streamlit UI code.

    The application module performs UI work at import time. We therefore use
    Python's AST to load only its actual ETF configuration and
    `run_full_analysis` function, then inject deterministic local market data
    in place of yfinance. No production source is copied or reimplemented.
    """
    source = APP_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(APP_FILE))
    selected = []
    wanted_assignments = {"ETFS", "BASE_WEIGHTS", "GOAL_FACTORS"}

    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "run_full_analysis":
            selected.append(node)
        elif isinstance(node, ast.Assign):
            names = {
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            }
            if names & wanted_assignments:
                selected.append(node)

    found_functions = [n.name for n in selected if isinstance(n, ast.FunctionDef)]
    found_assignments = {
        target.id
        for node in selected
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert "run_full_analysis" in found_functions
    assert wanted_assignments.issubset(found_assignments)

    market_data = _build_market_data()

    class FakeYFinance:
        def __init__(self):
            self.calls = []

        def download(self, tickers, start, auto_adjust, progress):
            self.calls.append(
                {
                    "tickers": list(tickers),
                    "start": start,
                    "auto_adjust": auto_adjust,
                    "progress": progress,
                }
            )
            return market_data.copy()

    fake_yf = FakeYFinance()
    namespace = {
        "np": np,
        "pd": pd,
        "yf": fake_yf,
        "RandomForestRegressor": RandomForestRegressor,
    }
    module = ast.Module(body=selected, type_ignores=[])
    code = compile(ast.fix_missing_locations(module), str(APP_FILE), "exec")
    exec(code, namespace)

    return SimpleNamespace(
        run=namespace["run_full_analysis"],
        etfs=namespace["ETFS"],
        base_weights=namespace["BASE_WEIGHTS"],
        goal_factors=namespace["GOAL_FACTORS"],
        yf=fake_yf,
        market_data=market_data,
    )
