from __future__ import annotations

import numpy as np


EXPECTED_TICKERS = {"VTI", "SCHD", "QQQ", "ARKK", "VXUS", "BND", "IEF", "SHY", "VNQ"}


def _run(context, risk="medium", goal="retirement", salary=60000, investment_percentage=15, years=3):
    return context.run(
        salary=salary,
        investment_percentage=investment_percentage,
        years=years,
        risk=risk,
        goal=goal,
    )


def test_project_etf_universe_contains_expected_nine_funds(analysis_context):
    assert set(analysis_context.etfs) == EXPECTED_TICKERS


def test_base_allocations_have_complete_ticker_coverage_and_nonnegative_values(analysis_context):
    for risk, weights in analysis_context.base_weights.items():
        assert risk in {"low", "medium", "high"}
        assert set(weights) == EXPECTED_TICKERS
        assert all(value >= 0 for value in weights.values())


def test_goal_factors_cover_every_etf(analysis_context):
    for goal, factors in analysis_context.goal_factors.items():
        assert goal in {"retirement", "education", "housing", "general"}
        assert set(factors) == EXPECTED_TICKERS
        assert all(value > 0 for value in factors.values())


def test_analysis_downloads_configured_tickers_and_uses_adjusted_prices(analysis_context):
    _run(analysis_context)

    assert len(analysis_context.yf.calls) == 1
    call = analysis_context.yf.calls[0]
    assert set(call["tickers"]) == EXPECTED_TICKERS
    assert call["start"] == "2012-01-01"
    assert call["auto_adjust"] is True
    assert call["progress"] is False


def test_analysis_returns_expected_result_sections(analysis_context):
    result = _run(analysis_context)

    expected = {
        "monthly_returns", "stats", "pred_df", "final", "recommendations",
        "portfolio", "sim_results", "p10", "p50", "p90", "exp_return", "final_avg",
    }
    assert expected.issubset(result)


def test_portfolio_weights_are_finite_nonnegative_and_normalized(analysis_context):
    result = _run(analysis_context)
    weights = result["portfolio"]

    assert set(weights.index) == EXPECTED_TICKERS
    assert np.isfinite(weights.to_numpy()).all()
    assert (weights.to_numpy() >= 0).all()
    assert np.isclose(float(weights.sum()), 1.0)


def test_random_forest_predictions_cover_all_etfs_and_are_finite(analysis_context):
    result = _run(analysis_context)
    predictions = result["pred_df"]

    assert set(predictions["Ticker"]) == EXPECTED_TICKERS
    assert len(predictions) == len(EXPECTED_TICKERS)
    assert np.isfinite(predictions["PredictedReturn"].to_numpy()).all()


def test_monte_carlo_returns_two_thousand_paths_and_ordered_percentiles(analysis_context):
    result = _run(analysis_context)

    assert result["sim_results"].shape == (2000,)
    assert np.isfinite(result["sim_results"]).all()
    assert result["p10"] <= result["p50"] <= result["p90"]
    assert np.isclose(result["p10"], np.percentile(result["sim_results"], 10))
    assert np.isclose(result["p50"], np.percentile(result["sim_results"], 50))
    assert np.isclose(result["p90"], np.percentile(result["sim_results"], 90))


def test_simulation_and_model_outputs_are_reproducible(analysis_context):
    first = _run(analysis_context, risk="medium", goal="retirement")
    second = _run(analysis_context, risk="medium", goal="retirement")

    assert np.allclose(first["portfolio"].to_numpy(), second["portfolio"].to_numpy())
    assert np.allclose(first["sim_results"], second["sim_results"])
    assert np.isclose(first["p50"], second["p50"])


def test_low_risk_profile_excludes_growth_tickers_with_zero_base_weight(analysis_context):
    result = _run(analysis_context, risk="low", goal="retirement")

    assert np.isclose(result["portfolio"]["QQQ"], 0.0)
    assert np.isclose(result["portfolio"]["ARKK"], 0.0)


def test_high_risk_profile_includes_aggressive_growth_allocation(analysis_context):
    result = _run(analysis_context, risk="high", goal="general")

    assert result["portfolio"]["QQQ"] > 0.0
    assert result["portfolio"]["ARKK"] > 0.0


def test_risk_profile_changes_portfolio_weights(analysis_context):
    low = _run(analysis_context, risk="low", goal="retirement")["portfolio"]
    high = _run(analysis_context, risk="high", goal="retirement")["portfolio"]

    assert not np.allclose(low.to_numpy(), high.to_numpy())


def test_goal_selection_changes_portfolio_weights(analysis_context):
    retirement = _run(analysis_context, risk="medium", goal="retirement")["portfolio"]
    education = _run(analysis_context, risk="medium", goal="education")["portfolio"]

    assert not np.allclose(retirement.to_numpy(), education.to_numpy())


def test_doubling_contribution_inputs_doubles_simulated_end_values(analysis_context):
    baseline = _run(analysis_context, salary=60000, investment_percentage=15)
    doubled = _run(analysis_context, salary=120000, investment_percentage=15)

    assert np.allclose(doubled["sim_results"], baseline["sim_results"] * 2.0)
    assert np.isclose(doubled["final_avg"], baseline["final_avg"] * 2.0)


def test_reported_average_matches_simulation_mean(analysis_context):
    result = _run(analysis_context)

    assert np.isclose(result["final_avg"], float(np.mean(result["sim_results"])))


def test_risk_and_goal_fallback_is_not_silently_assumed_to_be_valid(analysis_context):
    # The implementation directly indexes BASE_WEIGHTS[risk], so unknown risk
    # names fail fast. Unknown goals use the documented general-goal factors.
    import pytest

    with pytest.raises(KeyError):
        _run(analysis_context, risk="unknown", goal="retirement")

    fallback = _run(analysis_context, risk="medium", goal="not-a-goal")
    general = _run(analysis_context, risk="medium", goal="general")
    assert np.allclose(fallback["portfolio"].to_numpy(), general["portfolio"].to_numpy())
