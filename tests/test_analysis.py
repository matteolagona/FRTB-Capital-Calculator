import numpy as np
import pandas as pd
import pytest

from frtb_sbm.analysis.contributions import euler_contributions, incremental_capital, standalone_capital
from frtb_sbm.analysis.curvature import loss_profile
from frtb_sbm.analysis.hedging import hedge_sweep
from frtb_sbm.analysis.risk_weights import expected_shortfall, historical_shortfall
from frtb_sbm.data import svensson, zero_from_par
from frtb_sbm.market import RiskFactor


def test_euler_contributions_add_up(workspace):
    capital = workspace.calculator.capital()
    contributions = euler_contributions(workspace.calculator, capital.binding, 1e-4)
    assert contributions.sum() == pytest.approx(capital.total, rel=1e-6)


def test_contributions_of_two_factors_in_closed_form(calculator):
    # Two dollars-like exposures of 3 and 4 with correlation 60% across the buckets
    table = calculator(delta=[
        ("a", "FX", "USD", "USD", None, None, 3.0), ("b", "FX", "GBP", "GBP", None, None, 4.0),
    ])
    weight = 0.15 / np.sqrt(2)
    charge = weight * np.sqrt(9 + 16 + 2 * 0.6 * 12)
    expected = [weight**2 * (9 + 0.6 * 12) / charge, weight**2 * (16 + 0.6 * 12) / charge]
    np.testing.assert_allclose(euler_contributions(table, "medium", 1e-4), expected, rtol=1e-6)
    incremental = incremental_capital(table)
    assert incremental.loc["a", "medium"] == pytest.approx(charge - 4 * weight)


def test_standalone_desks_exceed_the_whole_book(workspace):
    desks = standalone_capital(workspace.calculator, workspace.desks)
    assert desks["total"].sum() > workspace.calculator.capital().total


def test_hedge_sweep_in_closed_form(calculator):
    table = calculator(delta=[
        ("a", "FX", "USD", "USD", None, None, 100), ("b", "FX", "GBP", "GBP", None, None, 7),
    ])
    sweep = hedge_sweep(table, "FX", "a", "b", np.array([0.0, 0.6, 1.0]))
    np.testing.assert_allclose(sweep["medium"], [1.0, 0.8, np.sqrt(0.8)])
    np.testing.assert_allclose(sweep["low"], np.sqrt([1.0, 1.36 - 1.2 * 0.45, 2 - 2 * 0.45]))
    np.testing.assert_allclose(sweep["high"], np.sqrt([1.0, 1.36 - 1.2 * 0.75, 0.5]))


def test_loss_profile_approximations_agree_for_small_shocks(workspace):
    position = workspace.position("AAPL call Jun. 2027")
    profile = loss_profile(position, RiskFactor("Equity", 8, "AAPL"), workspace.market, np.array([-0.5, 0.01, 0.5]))
    assert profile.loc[0.01, "delta"] == pytest.approx(profile.loc[0.01, "full"])
    assert (profile.loc[[-0.5, 0.5], "full"] > profile.loc[[-0.5, 0.5], "delta"]).all()


def test_expected_shortfall():
    returns = -np.arange(1.0, 101.0)
    assert expected_shortfall(returns, 0.975) == pytest.approx((100 + 99 + 0.5 * 98) / 2.5)
    sample = np.random.default_rng(3).standard_normal(1_000_000)
    assert expected_shortfall(sample, 0.975) == pytest.approx(2.3378, abs=0.01)


def test_historical_shortfall_scales_with_the_liquidity_horizon():
    prices = pd.Series(np.exp(np.random.default_rng(1).normal(0, 0.01, 800).cumsum()))
    ten, forty = (historical_shortfall(prices, days, 0.975, 10, 250) for days in (10, 40))
    assert forty["stressed"] == pytest.approx(2 * ten["stressed"])
    assert ten["stressed"] >= ten["full_sample"]


def test_zero_curve_reprices_the_par_bonds():
    tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 10])
    np.testing.assert_allclose(zero_from_par(tenors, np.full(7, 0.04)), 2 * np.log(1.02), rtol=1e-9)
    par = np.array([0.03, 0.031, 0.033, 0.035, 0.036, 0.038, 0.042])
    zero = zero_from_par(tenors, par)
    times = np.arange(1, 21) / 2
    discounts = np.exp(-np.interp(times, tenors, zero) * times)
    assert par[-1] / 2 * discounts.sum() + discounts[-1] == pytest.approx(1.0)


def test_svensson_limits():
    short, long = svensson(np.array([1e-6, 1e6]), 3.0, -1.0, 2.0, 1.0, 1.5, 8.0)
    assert (short, long) == (pytest.approx(2.0, abs=1e-4), pytest.approx(3.0, abs=1e-4))
