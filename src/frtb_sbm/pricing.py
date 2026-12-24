from __future__ import annotations

import numpy as np
from scipy.stats import norm


def black(forward: float, strike: float, expiry: float, volatility: float, discount: float, kind: str) -> float:
    sign = 1 if kind in ("call", "payer") else -1
    width = volatility * np.sqrt(expiry)
    d1 = np.log(forward / strike) / width + 0.5 * width
    return discount * sign * (forward * norm.cdf(sign * d1) - strike * norm.cdf(sign * (d1 - width)))


def bachelier(forward: float, strike: float, expiry: float, volatility: float, annuity: float, kind: str) -> float:
    sign = 1 if kind in ("call", "payer") else -1
    width = volatility * np.sqrt(expiry)
    d = sign * (forward - strike) / width
    return annuity * (sign * (forward - strike) * norm.cdf(d) + width * norm.pdf(d))
