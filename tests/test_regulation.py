import numpy as np
import pandas as pd
import pytest

from frtb_sbm.regulation import Regulation


def factors(names, tenors, underlying=None):
    return pd.DataFrame({"name": names, "tenor": tenors, "underlying_tenor": underlying or np.nan})


def test_interest_rate_correlations_follow_the_formula_of_the_footnote(parameters):
    tenors = np.array(parameters["girr"]["tenors"], dtype=float)
    gap = np.abs(tenors[:, None] - tenors[None, :]) / np.minimum(tenors[:, None], tenors[None, :])
    expected = np.maximum(np.exp(-0.03 * gap), 0.40)
    np.testing.assert_allclose(parameters["girr"]["tenor_correlation"], expected, atol=5.1e-4)


def test_vega_weights_follow_the_liquidity_horizons(parameters):
    horizons = {"girr": 60, "csr": 120, "equity_large": 20, "equity_small": 60, "commodity": 120, "fx": 40}
    for name, days in horizons.items():
        assert parameters["vega"]["risk_weights"][name] == pytest.approx(min(0.55 * np.sqrt(days / 10), 1), abs=5e-5)


def test_tables_are_complete_and_symmetric(parameters):
    for table in (parameters["girr"]["tenor_correlation"], parameters["csr"]["sector_correlation"]):
        np.testing.assert_array_equal(np.array(table), np.array(table).T)
        np.testing.assert_array_equal(np.diag(table), 1.0)
    assert len(parameters["girr"]["risk_weights"]) == len(parameters["girr"]["tenors"]) == 10
    assert list(parameters["csr"]["risk_weights"]) == list(range(1, 19))
    assert list(parameters["equity"]["risk_weights"]) == list(range(1, 14))
    assert list(parameters["commodity"]["risk_weights"]) == list(range(1, 12))


def test_correlation_scenarios(regulation):
    medium = np.array([0.0, 0.15, 0.50, 0.75, 0.90, 1.0])
    np.testing.assert_allclose(regulation.scenario(medium, "high"), [0.0, 0.1875, 0.625, 0.9375, 1.0, 1.0])
    np.testing.assert_allclose(regulation.scenario(medium, "low"), [0.0, 0.1125, 0.375, 0.5625, 0.80, 1.0])
    np.testing.assert_array_equal(regulation.scenario(medium, "medium"), medium)


def test_reduced_weights_apply_only_to_specified_currencies(parameters, regulation):
    assert regulation.delta_weight("GIRR", "USD", 5.0) == pytest.approx(0.011 / np.sqrt(2))
    assert regulation.delta_weight("GIRR", "PLN", 5.0) == 0.011
    assert regulation.delta_weight("FX", "GBP") == pytest.approx(0.15 / np.sqrt(2))
    assert regulation.delta_weight("FX", "PLN") == 0.15
    assert Regulation(parameters, "PLN").delta_weight("GIRR", "PLN", 5.0) == pytest.approx(0.011 / np.sqrt(2))
    assert Regulation(parameters, "PLN").delta_weight("FX", "USD") == 0.15
    assert Regulation(parameters, "EUR", reduced_weights=False).delta_weight("GIRR", "USD", 5.0) == 0.011


def test_curvature_uses_the_largest_delta_weight(regulation):
    assert regulation.curvature_weight("GIRR", "EUR") == pytest.approx(0.017 / np.sqrt(2))
    assert regulation.curvature_weight("Equity", 4) == 0.55
    assert regulation.curvature_weight("Commodity", 7) == 0.20


def test_credit_correlation_within_a_bucket(regulation):
    delta = regulation.factor_correlation("CSR", "Delta", 6, factors(["A", "B", "A"], [5.0, 10.0, 10.0]))
    np.testing.assert_allclose(delta[0], [1.0, 0.35 * 0.65, 0.65])
    curvature = regulation.factor_correlation("CSR", "Curvature", 6, factors(["A", "B"], [np.nan, np.nan]))
    assert curvature[0, 1] == pytest.approx(0.35**2)


def test_commodity_correlation_reproduces_the_example_of_the_text(regulation):
    # The example of MAR21.83 also has the 99.90% of the delivery location, which is not modelled
    rho = regulation.factor_correlation("Commodity", "Delta", 2, factors(["Brent", "WTI"], [1.0, 5.0]))
    assert rho[0, 1] == pytest.approx(0.95 * 0.99)


def test_vega_correlations(regulation):
    swaptions = factors(["EUR", "EUR"], [1.0, 5.0], [5.0, 10.0])
    rho = regulation.factor_correlation("GIRR", "Vega", "EUR", swaptions)
    assert rho[0, 1] == pytest.approx(np.exp(-0.01 * 4) * np.exp(-0.01 * 1))
    equity = regulation.factor_correlation("Equity", "Vega", 8, factors(["A", "B"], [0.5, 1.0]))
    assert equity[0, 1] == pytest.approx(0.25 * np.exp(-0.01))


@pytest.mark.parametrize("risk_class, b, c, expected", [
    ("GIRR", "EUR", "USD", 0.50), ("FX", "GBP", "USD", 0.60),
    ("CSR", 3, 11, 0.50), ("CSR", 3, 4, 0.05), ("CSR", 3, 12, 0.025), ("CSR", 8, 9, 0.05), ("CSR", 13, 17, 0.45),
    ("CSR", 17, 18, 0.75), ("CSR", 5, 16, 0.0),
    ("Equity", 1, 10, 0.15), ("Equity", 8, 12, 0.45), ("Equity", 12, 13, 0.75), ("Equity", 8, 11, 0.0),
    ("Commodity", 2, 7, 0.20), ("Commodity", 2, 11, 0.0),
])
def test_correlations_across_buckets(regulation, risk_class, b, c, expected):
    delta = regulation.bucket_correlation(risk_class, "Delta", [b, c])
    np.testing.assert_allclose(delta, [[1, expected], [expected, 1]])
    np.testing.assert_allclose(regulation.bucket_correlation(risk_class, "Curvature", [b, c]), delta**2)
