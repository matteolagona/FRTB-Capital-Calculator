from __future__ import annotations

import numpy as np
import pandas as pd

from frtb_sbm.capital import CapitalCalculator
from frtb_sbm.regulation import SCENARIOS


def euler_contributions(calculator: CapitalCalculator, scenario: str, step: float) -> pd.Series:
    contributions = {}
    for i, position in enumerate(calculator.positions):
        up, down = np.ones(len(calculator.positions)), np.ones(len(calculator.positions))
        up[i], down[i] = 1 + step, 1 - step
        change = calculator.capital(up).by_scenario[scenario] - calculator.capital(down).by_scenario[scenario]
        contributions[position] = change / (2 * step)
    return pd.Series(contributions, name="euler")


def incremental_capital(calculator: CapitalCalculator) -> pd.DataFrame:
    full = calculator.capital()
    rows = {}
    for i, position in enumerate(calculator.positions):
        weights = np.ones(len(calculator.positions))
        weights[i] = 0.0
        without = calculator.capital(weights)
        rows[position] = (full.by_scenario - without.by_scenario).to_dict() | {"total": full.total - without.total}
    return pd.DataFrame(rows).T[[*SCENARIOS, "total"]]


def standalone_capital(calculator: CapitalCalculator, groups: pd.Series) -> pd.DataFrame:
    rows = {}
    for group in groups.unique():
        capital = calculator.capital(calculator.selection(list(groups.index[groups == group])))
        rows[group] = capital.by_scenario.to_dict() | {"total": capital.total, "binding": capital.binding}
    return pd.DataFrame(rows).T
