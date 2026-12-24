from __future__ import annotations

import numpy as np
import pandas as pd

from frtb_sbm.instruments import Position
from frtb_sbm.market import Market, RiskFactor
from frtb_sbm.sensitivities import SHIFTS, delta


def loss_profile(position: Position, factor: RiskFactor, market: Market, shocks: np.ndarray) -> pd.DataFrame:
    base, slope = position.value(market), delta(position, factor, market)
    convexity = second_order(position, factor, market)
    full = np.array([base - position.value(market.shocked(factor, shock)) for shock in shocks])
    linear = -slope * shocks
    return pd.DataFrame(
        {"full": full, "delta": linear, "delta_gamma": linear - 0.5 * convexity * shocks**2},
        index=pd.Index(shocks, name="shock"),
    )


def second_order(position: Position, factor: RiskFactor, market: Market) -> float:
    shift = SHIFTS[factor.risk_class]
    up, down = (position.value(market.shocked(factor, sign * shift)) for sign in (1, -1))
    return (up - 2 * position.value(market) + down) / shift**2
