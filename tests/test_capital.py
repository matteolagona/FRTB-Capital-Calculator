import numpy as np
import pytest

from frtb_sbm.regulation import MEASURES, RISK_CLASSES, SCENARIOS


def test_interest_rate_delta_worked_example(calculator):
    # Weighted: 16000 / sqrt(2) and -8800 / sqrt(2), whose product is -70.4e6
    result = calculator(delta=[
        ("a", "GIRR", "EUR", "EUR", 1.0, None, 1_000_000), ("b", "GIRR", "EUR", "EUR", 5.0, None, -800_000),
    ]).capital().components.loc[("GIRR", "Delta")]
    squares = 128_000_000 + 38_720_000
    assert result["medium"] == pytest.approx(np.sqrt(squares - 2 * 0.887 * 70_400_000))
    assert result["low"] == pytest.approx(np.sqrt(squares - 2 * 0.774 * 70_400_000))
    assert result["high"] == pytest.approx(np.sqrt(squares - 2 * 70_400_000))


def test_equity_delta_worked_example(calculator):
    # Bucket 8: 50 and -20, so 2900 - 2 * 0.25 * 1000 = 2400. Bucket 12: -15
    result = calculator(delta=[
        ("a", "Equity", 8, "A", None, None, 100), ("b", "Equity", 8, "B", None, None, -40),
        ("c", "Equity", 12, "Index", None, None, -100),
    ])
    assert result.capital().components.loc[("Equity", "Delta"), "medium"] == pytest.approx(
        np.sqrt(2400 + 225 - 2 * 0.45 * 30 * 15)
    )
    assert result.breakdown("Equity", "Delta", "medium").buckets.loc[8, "charge"] == pytest.approx(np.sqrt(2400))


def test_vega_worked_example(calculator):
    result = calculator(vega=[
        ("a", "FX", "USD/EUR", "USD/EUR", 0.5, None, 100), ("b", "FX", "USD/EUR", "USD/EUR", 1.0, None, -50),
        ("c", "Equity", 8, "A", 1.0, None, 100),
    ]).capital().components
    assert result.loc[("FX", "Vega"), "medium"] == pytest.approx(np.sqrt(12500 - 10000 * np.exp(-0.01)))
    np.testing.assert_allclose(result.loc[("Equity", "Vega")], 77.78)


def test_curvature_squares_the_correlation_before_the_scenario(calculator):
    result = calculator(curvature=[
        ("a", "GIRR", "EUR", "EUR", None, None, 3.0, 0.0), ("b", "GIRR", "USD", "USD", None, None, 4.0, 0.0),
    ]).capital().components.loc[("GIRR", "Curvature")]
    np.testing.assert_allclose(
        result[list(SCENARIOS)], np.sqrt(25 + 2 * 12 * np.array([0.75 * 0.25, 0.25, 1.25 * 0.25]))
    )


def test_opposite_positions_in_the_same_factor_cancel(calculator):
    rows = [("a", "FX", "USD", "USD", None, None, 100), ("b", "FX", "USD", "USD", None, None, -100)]
    assert calculator(delta=rows).capital().total == 0.0


def test_total_is_the_largest_sum_and_not_the_sum_of_the_largest(workspace):
    capital = workspace.calculator.capital()
    assert list(capital.components.index) == [(r, m) for r in RISK_CLASSES for m in MEASURES]
    assert capital.total == capital.components.sum().max()
    assert capital.total < capital.components.max(axis=1).sum()


def test_capital_is_homogeneous_and_symmetric(workspace):
    weights = np.ones(len(workspace.positions))
    capital = workspace.calculator.capital
    assert capital(2.5 * weights).total == pytest.approx(2.5 * capital().total)
    components = capital(-weights).components
    linear = [key for key in components.index if key[1] != "Curvature"]
    np.testing.assert_allclose(components.loc[linear], capital().components.loc[linear])


def test_capital_does_not_depend_on_the_order(workspace):
    from frtb_sbm.capital import CapitalCalculator
    from frtb_sbm.sensitivities import compute_sensitivities

    shuffled = workspace.positions[::-1]
    table = compute_sensitivities(shuffled, workspace.market, workspace.book, workspace.regulation)
    other = CapitalCalculator(table, workspace.regulation, [position.id for position in shuffled])
    np.testing.assert_allclose(other.capital().components, workspace.calculator.capital().components, atol=1e-6)


def test_scenarios_order_directional_and_hedged_positions(calculator):
    long = calculator(delta=[("a", "FX", c, c, None, None, 100) for c in ("USD", "GBP")]).capital()
    hedged = calculator(delta=[("a", "FX", "USD", "USD", None, None, 100), ("b", "FX", "GBP", "GBP", None, None, -100)])
    assert long.binding == "high"
    assert hedged.capital().binding == "low"
