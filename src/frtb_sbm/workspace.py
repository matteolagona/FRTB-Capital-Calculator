from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from frtb_sbm.capital import CapitalCalculator
from frtb_sbm.config import load_config
from frtb_sbm.instruments import Position, load_positions
from frtb_sbm.market import Market, load_market
from frtb_sbm.regulation import Regulation
from frtb_sbm.sensitivities import Sensitivities, compute_sensitivities


@dataclass(frozen=True)
class Workspace:
    config: dict[str, Any]
    book: dict[str, Any]
    regulation: Regulation
    market: Market
    positions: list[Position]
    sensitivities: Sensitivities
    calculator: CapitalCalculator

    @property
    def desks(self) -> pd.Series:
        return pd.Series({position.id: position.desk for position in self.positions}, name="desk")

    def position(self, name: str) -> Position:
        return next(position for position in self.positions if position.id == name)


def load_workspace(reduced_weights: bool = True) -> Workspace:
    config, book, parameters = load_config(), load_config("book.yaml"), load_config("regulation.yaml")
    regulation = Regulation(parameters, book["reporting_currency"], reduced_weights)
    market = load_market(config["snapshot"], book, parameters)
    positions = load_positions(book, config["valuation_date"])
    sensitivities = compute_sensitivities(positions, market, book, regulation)
    calculator = CapitalCalculator(sensitivities, regulation, [position.id for position in positions])
    return Workspace(config, book, regulation, market, positions, sensitivities, calculator)
