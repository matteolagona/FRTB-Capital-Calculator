from __future__ import annotations

import numpy as np
import pandas as pd

from frtb_sbm.capital import CapitalCalculator
from frtb_sbm.regulation import SCENARIOS


def hedge_sweep(
    calculator: CapitalCalculator, risk_class: str, position: str, hedge: str, ratios: np.ndarray
) -> pd.DataFrame:
    names = calculator.positions
    exposures = calculator.blocks[risk_class, "Delta"].weighted["sensitivity"].sum(axis=1)
    base, other = exposures[names.index(position)], exposures[names.index(hedge)]
    rows = []
    for ratio in ratios:
        weights = np.zeros(len(names))
        weights[names.index(position)] = 1.0
        weights[names.index(hedge)] = -ratio * base / other
        rows.append([
            calculator.breakdown(risk_class, "Delta", scenario, weights).result.charge / abs(base)
            for scenario in SCENARIOS
        ])
    return pd.DataFrame(rows, index=pd.Index(ratios, name="hedge_ratio"), columns=list(SCENARIOS))
