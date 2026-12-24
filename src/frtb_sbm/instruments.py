from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from frtb_sbm.market import Market
from frtb_sbm.pricing import bachelier, black


@dataclass(frozen=True)
class Instrument:
    is_option: ClassVar[bool] = False

    # Names of the risk factors by risk class, FX is limited to the currencies other than the reporting one
    def exposures(self) -> dict[str, list[str]]:
        raise NotImplementedError

    def value(self, market: Market) -> float:
        raise NotImplementedError

    def with_volatility(self, volatility: float) -> Instrument:
        return replace(self, volatility=volatility)


def coupon_times(maturity: float, frequency: int) -> np.ndarray:
    return np.arange(maturity, 1e-9, -1 / frequency)[::-1]


@dataclass(frozen=True)
class Bond(Instrument):
    currency: str
    coupon: float
    maturity: float
    frequency: int
    issuer: str

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.currency], "CSR": [self.issuer], "FX": [self.currency]}

    def value(self, market: Market) -> float:
        times = coupon_times(self.maturity, self.frequency)
        discounts = market.discount(self.currency, times, self.issuer)
        return market.fx[self.currency] * (self.coupon / self.frequency * discounts.sum() + discounts[-1])


@dataclass(frozen=True)
class Swap(Instrument):
    currency: str
    fixed_rate: float
    years: int

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.currency], "FX": [self.currency]}

    def value(self, market: Market) -> float:
        discounts = market.discount(self.currency, np.arange(1, self.years + 1))
        return market.fx[self.currency] * (1 - discounts[-1] - self.fixed_rate * discounts.sum())


@dataclass(frozen=True)
class Swaption(Instrument):
    is_option: ClassVar[bool] = True

    currency: str
    kind: str
    strike: float
    expiry: float
    years: int
    volatility: float

    @property
    def underlying_maturity(self) -> float:
        return float(self.years)

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.currency], "FX": [self.currency]}

    def value(self, market: Market) -> float:
        discounts = market.discount(self.currency, self.expiry + np.arange(self.years + 1))
        annuity = discounts[1:].sum()
        forward = (discounts[0] - discounts[-1]) / annuity
        price = bachelier(forward, self.strike, self.expiry, self.volatility, annuity, self.kind)
        return market.fx[self.currency] * price


@dataclass(frozen=True)
class Share(Instrument):
    name: str
    currency: str

    def exposures(self) -> dict[str, list[str]]:
        return {"Equity": [self.name], "FX": [self.currency]}

    def value(self, market: Market) -> float:
        return market.fx[self.currency] * market.equities[self.name]


@dataclass(frozen=True)
class EquityOption(Instrument):
    is_option: ClassVar[bool] = True

    name: str
    currency: str
    kind: str
    strike: float
    expiry: float
    volatility: float

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.currency], "Equity": [self.name], "FX": [self.currency]}

    def value(self, market: Market) -> float:
        discount = market.discount(self.currency, self.expiry)
        carry = np.exp(-market.dividend_yields[self.name] * self.expiry) / discount
        forward = market.equities[self.name] * carry
        price = black(forward, self.strike, self.expiry, self.volatility, discount, self.kind)
        return market.fx[self.currency] * price


@dataclass(frozen=True)
class FxForward(Instrument):
    base: str
    quote: str
    strike: float
    expiry: float

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.base, self.quote], "FX": [self.base, self.quote]}

    def value(self, market: Market) -> float:
        receive = market.fx[self.base] * market.discount(self.base, self.expiry)
        return receive - self.strike * market.fx[self.quote] * market.discount(self.quote, self.expiry)


@dataclass(frozen=True)
class FxOption(Instrument):
    is_option: ClassVar[bool] = True

    base: str
    quote: str
    kind: str
    strike: float
    expiry: float
    volatility: float

    @property
    def pair(self) -> str:
        return f"{self.base}/{self.quote}"

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.base, self.quote], "FX": [self.base, self.quote]}

    def value(self, market: Market) -> float:
        discount = market.discount(self.quote, self.expiry)
        spot = market.fx[self.base] / market.fx[self.quote]
        forward = spot * market.discount(self.base, self.expiry) / discount
        return market.fx[self.quote] * black(forward, self.strike, self.expiry, self.volatility, discount, self.kind)


@dataclass(frozen=True)
class Future(Instrument):
    name: str
    currency: str
    contract: str
    expiry: float

    def exposures(self) -> dict[str, list[str]]:
        return {"Commodity": [self.name], "FX": [self.currency]}

    # The daily settlement resets the value to zero, hence only the change of the price matters
    def value(self, market: Market) -> float:
        change = market.future(self.name, self.contract, self.expiry) - market.contracts[self.contract]
        return market.fx[self.currency] * change


@dataclass(frozen=True)
class FutureOption(Instrument):
    is_option: ClassVar[bool] = True

    name: str
    currency: str
    contract: str
    kind: str
    strike: float
    expiry: float
    future_expiry: float
    volatility: float

    def exposures(self) -> dict[str, list[str]]:
        return {"GIRR": [self.currency], "Commodity": [self.name], "FX": [self.currency]}

    def value(self, market: Market) -> float:
        forward = market.future(self.name, self.contract, self.future_expiry)
        discount = market.discount(self.currency, self.expiry)
        price = black(forward, self.strike, self.expiry, self.volatility, discount, self.kind)
        return market.fx[self.currency] * price


@dataclass(frozen=True)
class Position:
    id: str
    desk: str
    quantity: float
    instrument: Instrument

    def value(self, market: Market) -> float:
        return self.quantity * self.instrument.value(market)


TYPES = {
    "bond": Bond, "swap": Swap, "swaption": Swaption, "share": Share, "equity_option": EquityOption,
    "fx_forward": FxForward, "fx_option": FxOption, "future": Future, "future_option": FutureOption,
}


def load_positions(book: dict[str, Any], valuation_date: str) -> list[Position]:
    start = pd.Timestamp(valuation_date)
    underlyings = book["equities"] | book["commodities"]
    positions = []
    for entry in book["positions"]:
        data = dict(entry)
        if data.get("name") in underlyings:
            data["currency"] = underlyings[data["name"]]["currency"]
        for key in ("maturity", "expiry", "future_expiry"):
            if key in data:
                data[key] = (pd.Timestamp(data[key]) - start).days / 365
        kind = TYPES[data["type"]]
        instrument = kind(**{field.name: data[field.name] for field in fields(kind)})
        positions.append(Position(data["id"], data["desk"], float(data["quantity"]), instrument))
    return positions
