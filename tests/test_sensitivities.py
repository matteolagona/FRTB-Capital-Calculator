from dataclasses import replace

import numpy as np
import pytest
import QuantLib as ql
from scipy.stats import norm

from frtb_sbm.instruments import Bond, FxOption, Position, Share, Swap
from frtb_sbm.market import RiskFactor
from frtb_sbm.pricing import bachelier, black
from frtb_sbm.sensitivities import compute_sensitivities, curvature, delta, delta_by_tenor, tenor_split, vega


@pytest.mark.parametrize("kind, option", [("call", ql.Option.Call), ("put", ql.Option.Put)])
def test_formulas_against_quantlib(kind, option):
    assert black(105, 100, 0.7, 0.25, 0.97, kind) == pytest.approx(
        ql.blackFormula(option, 100, 105, 0.25 * np.sqrt(0.7), 0.97)
    )
    assert bachelier(0.03, 0.035, 2.0, 0.008, 4.4, kind) == pytest.approx(
        ql.bachelierBlackFormula(option, 0.035, 0.03, 0.008 * np.sqrt(2.0), 4.4)
    )


def test_delta_of_linear_instruments_in_closed_form(workspace):
    market, regulation = workspace.market, workspace.regulation
    share = Position("s", "d", 100, Share("AAPL", "USD"))
    assert delta(share, RiskFactor("Equity", 8, "AAPL"), market) == pytest.approx(share.value(market))
    assert delta(share, RiskFactor("FX", "USD", "USD"), market) == pytest.approx(share.value(market))
    bond = Position("b", "d", 1e6, Bond("USD", 0.0, 4.0, 1, "Bank A"))
    by_tenor = delta_by_tenor(bond, RiskFactor("GIRR", "USD", "USD"), market, regulation)
    exposure = -4.0 * bond.value(market)
    assert {tenor for tenor, value in by_tenor.items() if value} == {3.0, 5.0}
    assert by_tenor[3.0] == pytest.approx(exposure / 2, rel=2e-4)
    assert by_tenor[5.0] == pytest.approx(exposure / 2, rel=2e-4)
    credit = delta_by_tenor(bond, RiskFactor("CSR", 3, "Bank A"), market, regulation)
    assert sum(credit.values()) == pytest.approx(exposure, rel=2e-4)


def test_swap_at_the_par_rate_is_worth_zero(workspace):
    market = workspace.market
    discounts = market.discount("EUR", np.arange(1, 8))
    swap = Swap("EUR", (1 - discounts[-1]) / discounts.sum(), 7)
    assert swap.value(market) == pytest.approx(0.0, abs=1e-14)


def test_option_sensitivities_against_closed_form(workspace):
    market = workspace.market
    position = workspace.position("AAPL call Jun. 2027")
    option = position.instrument
    spot, dividend = market.equities["AAPL"], market.dividend_yields["AAPL"]
    discount = market.discount("USD", option.expiry)
    forward = spot * np.exp(-dividend * option.expiry) / discount
    width = option.volatility * np.sqrt(option.expiry)
    d1 = np.log(forward / option.strike) / width + width / 2
    scale = position.quantity * market.fx["USD"] * discount * forward
    delta_cash, gamma_cash = scale * norm.cdf(d1), scale * norm.pdf(d1) / width
    computed = delta(position, RiskFactor("Equity", 8, "AAPL"), market)
    # The shock of 1% goes in one direction, so half of the gamma remains inside of the delta
    assert computed == pytest.approx(delta_cash + 0.5 * 0.01 * gamma_cash, rel=1e-3)
    assert vega(position, market) == pytest.approx(scale * norm.pdf(d1) * width, rel=1e-6)


def test_fx_option_on_a_foreign_pair(workspace):
    market, regulation = workspace.market, workspace.regulation
    position = workspace.position("GBP call USD put 1y")
    slopes = [
        (position.value(market.shocked(factor, 1e-5)) - position.value(market.shocked(factor, -1e-5))) / 2e-5
        for factor in (RiskFactor("FX", "GBP", "GBP"), RiskFactor("FX", "USD", "USD"))
    ]
    # The value is homogeneous of degree one in the two exchange rates
    assert sum(slopes) == pytest.approx(position.value(market), rel=1e-5)
    factor = RiskFactor("FX", "GBP", "GBP")
    shock = regulation.curvature_weight("FX", "GBP")
    sterling = delta(position, factor, market)
    up, _ = curvature(position, factor, market, regulation, sterling)
    change = position.value(market.shocked(factor, shock)) - position.value(market)
    assert up == pytest.approx(-(change - shock * sterling) / 1.5)


def test_reporting_currency_is_not_a_risk_factor(workspace):
    table = workspace.sensitivities.delta
    assert "EUR" not in set(table.loc[table["risk_class"] == "FX", "bucket"])


def test_curvature_only_for_options_and_with_the_sign_of_gamma(workspace):
    table = workspace.sensitivities.curvature
    options = {p.id: p.quantity for p in workspace.positions if p.instrument.is_option}
    assert set(table["position"]) == set(options)
    main = table[table["risk_class"] != "GIRR"].set_index("position")[["up", "down"]]
    for position, row in main.iterrows():
        assert (row > 0).all() if options[position] < 0 else (row < 0).all()


def test_curvature_of_linear_instruments_is_zero(workspace):
    market, regulation = workspace.market, workspace.regulation
    for name, factor in (("AAPL shares", RiskFactor("Equity", 8, "AAPL")), ("USD forward 6m", RiskFactor("FX", "USD", "USD")),
                         ("WTI Jun. 2027 future", RiskFactor("Commodity", 2, "WTI"))):
        position = workspace.position(name)
        total = sum(delta_by_tenor(position, factor, market, regulation).values())
        losses = curvature(position, factor, market, regulation, total)
        np.testing.assert_allclose(losses, 0.0, atol=1e-4)


def test_book_of_long_options_has_no_curvature_charge(workspace):
    longs = [p for p in workspace.positions if p.instrument.is_option and p.quantity > 0]
    weights = workspace.calculator.selection([p.id for p in longs])
    components = workspace.calculator.capital(weights).components
    assert components.xs("Curvature", level="measure").loc[["Equity", "Commodity", "FX"]].to_numpy() == pytest.approx(0)


def test_tenor_split_keeps_the_total_and_the_maturity():
    split = tenor_split(4.0, [0.5, 1, 3, 5, 10])
    assert split == {3.0: 0.5, 5.0: 0.5}
    assert tenor_split(0.2, [0.5, 1, 3, 5, 10]) == {0.5: 1.0}
    assert tenor_split(15, [0.5, 1, 3, 5, 10]) == {10.0: 1.0}


def test_put_call_parity_in_the_sensitivities(workspace):
    market = workspace.market
    call = FxOption("USD", "EUR", "call", 0.94, 0.5, 0.08)
    positions = [Position("c", "d", 1.0e6, call), Position("p", "d", -1.0e6, replace(call, kind="put"))]
    table = compute_sensitivities(positions, market, workspace.book, workspace.regulation)
    assert table.vega["sensitivity"].sum() == pytest.approx(0.0, abs=1e-3)
    assert table.curvature.groupby(["risk_class", "bucket"], observed=True)[["up", "down"]].sum().abs().loc["FX"].to_numpy() == pytest.approx(0, abs=1e-3)
