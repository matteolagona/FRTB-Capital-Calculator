from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from frtb_sbm.instruments import Instrument, Position, Swaption
from frtb_sbm.market import Market, RiskFactor
from frtb_sbm.regulation import RISK_CLASSES, Regulation

SHIFTS = {"GIRR": 1e-4, "CSR": 1e-4, "Equity": 0.01, "Commodity": 0.01, "FX": 0.01}
VOLATILITY_STEP = 1e-4
NEGLIGIBLE = 1e-6
FACTOR_COLUMNS = ["risk_class", "bucket", "name", "tenor", "underlying_tenor"]


@dataclass(frozen=True)
class Sensitivities:
    delta: pd.DataFrame
    vega: pd.DataFrame
    curvature: pd.DataFrame


def bucket_of(risk_class: str, name: str, book: dict[str, Any]) -> str | int:
    group = {"CSR": "issuers", "Equity": "equities", "Commodity": "commodities"}.get(risk_class)
    return book[group][name]["bucket"] if group else name


def risk_factors(instrument: Instrument, book: dict[str, Any]) -> list[RiskFactor]:
    return [
        RiskFactor(risk_class, bucket_of(risk_class, name, book), name)
        for risk_class, names in instrument.exposures().items()
        for name in names
        if not (risk_class == "FX" and name == book["reporting_currency"])
    ]


def delta(position: Position, factor: RiskFactor, market: Market) -> float:
    shift = SHIFTS[factor.risk_class]
    return (position.value(market.shocked(factor, shift)) - position.value(market)) / shift


def delta_by_tenor(
    position: Position, factor: RiskFactor, market: Market, regulation: Regulation
) -> dict[float | None, float]:
    return {
        tenor: delta(position, RiskFactor(factor.risk_class, factor.bucket, factor.name, tenor), market)
        for tenor in regulation.tenors(factor.risk_class)
    }


def vega(position: Position, market: Market) -> float:
    instrument = position.instrument
    volatility = instrument.volatility
    up = instrument.with_volatility(volatility + VOLATILITY_STEP * volatility).value(market)
    down = instrument.with_volatility(volatility - VOLATILITY_STEP * volatility).value(market)
    return position.quantity * (up - down) / (2 * VOLATILITY_STEP)


def tenor_split(maturity: float, tenors: list[float]) -> dict[float, float]:
    weights = [np.interp(maturity, tenors, np.eye(len(tenors))[i]) for i in range(len(tenors))]
    return {float(tenor): float(weight) for tenor, weight in zip(tenors, weights) if weight > 0}


def _vega_factor(instrument: Instrument, book: dict[str, Any]) -> tuple[str, str | int, str]:
    if isinstance(instrument, Swaption):
        return "GIRR", instrument.currency, instrument.currency
    if hasattr(instrument, "pair"):
        return "FX", instrument.pair, instrument.pair
    risk_class = "Equity" if instrument.name in book["equities"] else "Commodity"
    return risk_class, bucket_of(risk_class, instrument.name, book), instrument.name


def main_factor(instrument: Instrument, book: dict[str, Any]) -> RiskFactor:
    risk_class = _vega_factor(instrument, book)[0]
    return next(factor for factor in risk_factors(instrument, book) if factor.risk_class == risk_class)


def _vega_rows(position: Position, market: Market, book: dict[str, Any], regulation: Regulation) -> list[dict]:
    instrument, grid = position.instrument, regulation.parameters["vega"]
    risk_class, bucket, name = _vega_factor(instrument, book)
    total = vega(position, market)
    underlying = {None: 1.0}
    if risk_class == "GIRR":
        underlying = tenor_split(instrument.underlying_maturity, grid["underlying_tenors"])
    return [
        {"risk_class": risk_class, "bucket": bucket, "name": name, "tenor": tenor, "underlying_tenor": other,
         "sensitivity": total * weight * share}
        for tenor, weight in tenor_split(instrument.expiry, grid["option_tenors"]).items()
        for other, share in underlying.items()
    ]


def curvature_scalar(instrument: Instrument, factor: RiskFactor, regulation: Regulation) -> float:
    pair = getattr(instrument, "pair", None)
    if factor.risk_class == "FX" and pair and regulation.reporting_currency not in pair.split("/"):
        return regulation.parameters["fx"]["curvature_scalar"]
    return 1.0


def curvature(
    position: Position, factor: RiskFactor, market: Market, regulation: Regulation, total_delta: float
) -> tuple[float, float]:
    shock = regulation.curvature_weight(factor.risk_class, factor.bucket)
    base = position.value(market)
    up = -(position.value(market.shocked(factor, shock)) - base - shock * total_delta)
    down = -(position.value(market.shocked(factor, -shock)) - base + shock * total_delta)
    scalar = curvature_scalar(position.instrument, factor, regulation)
    return up / scalar, down / scalar


def compute_sensitivities(
    positions: list[Position], market: Market, book: dict[str, Any], regulation: Regulation
) -> Sensitivities:
    deltas, vegas, curvatures = [], [], []
    for position in positions:
        label = {"position": position.id, "desk": position.desk}
        for factor in risk_factors(position.instrument, book):
            keys = label | {"risk_class": factor.risk_class, "bucket": factor.bucket, "name": factor.name}
            by_tenor = delta_by_tenor(position, factor, market, regulation)
            deltas += [keys | {"tenor": tenor, "sensitivity": value} for tenor, value in by_tenor.items()]
            if position.instrument.is_option:
                up, down = curvature(position, factor, market, regulation, sum(by_tenor.values()))
                curvatures.append(keys | {"up": up, "down": down})
        if position.instrument.is_option:
            vegas += [label | row for row in _vega_rows(position, market, book, regulation)]
    return Sensitivities(*(_table(rows) for rows in (deltas, vegas, curvatures)))


def _table(rows: list[dict]) -> pd.DataFrame:
    table = pd.DataFrame(rows)
    for column in ("tenor", "underlying_tenor"):
        table[column] = pd.to_numeric(table[column]) if column in table else np.nan
    values = [column for column in ("sensitivity", "up", "down") if column in table]
    table["risk_class"] = pd.Categorical(table["risk_class"], RISK_CLASSES, ordered=True)
    kept = table[(table[values].abs() > NEGLIGIBLE).any(axis=1)]
    return kept[["position", "desk", *FACTOR_COLUMNS, *values]].reset_index(drop=True)
