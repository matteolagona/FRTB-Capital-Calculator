from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from frtb_sbm.config import resolve_path


@dataclass(frozen=True)
class RiskFactor:
    risk_class: str
    bucket: str | int
    name: str
    tenor: float | None = None


@dataclass(frozen=True)
class Market:
    curve_tenors: np.ndarray
    curves: dict[str, np.ndarray]
    spread_tenors: np.ndarray
    spreads: dict[str, np.ndarray]
    fx: dict[str, float]
    equities: dict[str, float]
    dividend_yields: dict[str, float]
    commodity_tenors: np.ndarray
    contracts: dict[str, float]
    commodity_shifts: dict[str, np.ndarray]

    def discount(self, currency: str, time, issuer: str | None = None):
        rate = np.interp(time, self.curve_tenors, self.curves[currency])
        if issuer is not None:
            rate = rate + np.interp(time, self.spread_tenors, self.spreads[issuer])
        return np.exp(-rate * np.asarray(time))

    def future(self, commodity: str, contract: str, time: float) -> float:
        shift = np.interp(time, self.commodity_tenors, self.commodity_shifts[commodity])
        return self.contracts[contract] * (1 + shift)

    def shocked(self, factor: RiskFactor, size: float) -> Market:
        name = factor.name
        if factor.risk_class == "GIRR":
            return replace(self, curves=_shifted(self.curves, name, self.curve_tenors, factor.tenor, size))
        if factor.risk_class == "CSR":
            return replace(self, spreads=_shifted(self.spreads, name, self.spread_tenors, factor.tenor, size))
        if factor.risk_class == "Commodity":
            shifts = _shifted(self.commodity_shifts, name, self.commodity_tenors, factor.tenor, size)
            return replace(self, commodity_shifts=shifts)
        if factor.risk_class == "Equity":
            return replace(self, equities=self.equities | {name: self.equities[name] * (1 + size)})
        return replace(self, fx=self.fx | {name: self.fx[name] * (1 + size)})


def _shifted(curves: dict[str, np.ndarray], name: str, tenors: np.ndarray, tenor: float | None, size: float):
    shift = size if tenor is None else np.where(tenors == tenor, size, 0.0)
    return curves | {name: curves[name] + shift}


def load_market(files: dict[str, str], book: dict[str, Any], regulation: dict[str, Any]) -> Market:
    curves = pd.read_csv(resolve_path(files["curves"]), index_col="tenor")
    prices = pd.read_csv(resolve_path(files["prices"]), index_col="name")
    spreads = pd.read_csv(resolve_path(files["spreads"]), index_col="series")["spread"]
    spread_tenors = np.array(regulation["csr"]["tenors"], dtype=float)
    commodity_tenors = np.array(regulation["commodity"]["tenors"], dtype=float)
    foreign = [currency for currency in curves.columns if currency != book["reporting_currency"]]
    contracts = {position["contract"] for position in book["positions"] if "contract" in position}
    return Market(
        curve_tenors=curves.index.to_numpy(dtype=float),
        curves={currency: curves[currency].to_numpy() for currency in curves.columns},
        spread_tenors=spread_tenors,
        spreads={
            issuer: np.full(len(spread_tenors), spreads[data["spread"]] if data["spread"] else 0.0)
            for issuer, data in book["issuers"].items()
        },
        fx={book["reporting_currency"]: 1.0} | {currency: prices.loc[currency, "price"] for currency in foreign},
        equities={name: prices.loc[name, "price"] for name in book["equities"]},
        dividend_yields={
            name: data.get("dividend_yield", prices.loc[name, "dividend_yield"])
            for name, data in book["equities"].items()
        },
        commodity_tenors=commodity_tenors,
        contracts={contract: prices.loc[contract, "price"] for contract in sorted(contracts)},
        commodity_shifts={name: np.zeros(len(commodity_tenors)) for name in book["commodities"]},
    )
