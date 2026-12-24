from __future__ import annotations

import numpy as np
import pandas as pd


def expected_shortfall(returns: np.ndarray, level: float) -> np.ndarray:
    losses = np.sort(-returns, axis=-1)[..., ::-1]
    # The observation at the quantile enters only with the fraction needed to reach the tail probability
    size = (1 - level) * losses.shape[-1]
    whole = int(size)
    return (losses[..., :whole].sum(axis=-1) + (size - whole) * losses[..., whole]) / size


def historical_shortfall(
    prices: pd.Series, liquidity_horizon: int, level: float, horizon: int, stressed_window: int
) -> pd.Series:
    returns = prices.dropna().pct_change(horizon).dropna()
    scale = np.sqrt(liquidity_horizon / horizon)

    def worst_side(values: np.ndarray) -> np.ndarray:
        return scale * np.maximum(expected_shortfall(values, level), expected_shortfall(-values, level))

    windows = np.lib.stride_tricks.sliding_window_view(returns.to_numpy(), stressed_window)
    stressed = worst_side(windows)
    return pd.Series({
        "full_sample": float(worst_side(returns.to_numpy())),
        "stressed": float(stressed.max()),
        "stress_end": returns.index[stressed_window - 1 + stressed.argmax()],
    })
