from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from frtb_sbm.aggregation import (
    BucketCharge,
    ClassCharge,
    bucket_charge,
    class_charge,
    curvature_bucket_charge,
    curvature_class_charge,
)
from frtb_sbm.regulation import MEASURES, RISK_CLASSES, SCENARIOS, Regulation
from frtb_sbm.sensitivities import FACTOR_COLUMNS, Sensitivities


@dataclass(frozen=True)
class Block:
    risk_class: str
    measure: str
    factors: pd.DataFrame
    weighted: dict[str, np.ndarray]


@dataclass(frozen=True)
class Breakdown:
    result: ClassCharge
    buckets: pd.DataFrame


@dataclass(frozen=True)
class Capital:
    components: pd.DataFrame

    @property
    def by_scenario(self) -> pd.Series:
        return self.components.sum()

    @property
    def binding(self) -> str:
        return str(self.by_scenario.idxmax())

    @property
    def total(self) -> float:
        return float(self.by_scenario.max())


class CapitalCalculator:
    def __init__(self, sensitivities: Sensitivities, regulation: Regulation, positions: list[str]):
        self.regulation = regulation
        self.positions = positions
        self.blocks: dict[tuple[str, str], Block] = {}
        for measure in MEASURES:
            table = getattr(sensitivities, measure.lower())
            for risk_class in RISK_CLASSES:
                part = table[table["risk_class"] == risk_class]
                if not part.empty:
                    self.blocks[risk_class, measure] = self._block(risk_class, measure, part)

    def _block(self, risk_class: str, measure: str, table: pd.DataFrame) -> Block:
        columns = ["up", "down"] if measure == "Curvature" else ["sensitivity"]
        factors = table[FACTOR_COLUMNS].drop_duplicates().sort_values(FACTOR_COLUMNS[1:]).reset_index(drop=True)
        keys = pd.MultiIndex.from_frame(factors[FACTOR_COLUMNS[1:]])
        column = keys.get_indexer(pd.MultiIndex.from_frame(table[FACTOR_COLUMNS[1:]]))
        row = pd.Index(self.positions).get_indexer(table["position"])
        weights = self._risk_weights(risk_class, measure, factors)
        weighted = {}
        for name in columns:
            matrix = np.zeros((len(self.positions), len(factors)))
            np.add.at(matrix, (row, column), table[name].to_numpy())
            weighted[name] = matrix * weights
        return Block(risk_class, measure, factors.assign(risk_weight=weights), weighted)

    def _risk_weights(self, risk_class: str, measure: str, factors: pd.DataFrame) -> np.ndarray:
        if measure == "Curvature":
            return np.ones(len(factors))
        if measure == "Vega":
            return np.array([self.regulation.vega_weight(risk_class, bucket) for bucket in factors["bucket"]])
        return np.array([
            self.regulation.delta_weight(risk_class, bucket, tenor)
            for bucket, tenor in zip(factors["bucket"], factors["tenor"])
        ])

    def weighted_factors(self, risk_class: str, measure: str, weights: np.ndarray | None = None) -> pd.DataFrame:
        block = self.blocks[risk_class, measure]
        weights = np.ones(len(self.positions)) if weights is None else weights
        return block.factors.assign(**{name: weights @ matrix for name, matrix in block.weighted.items()})

    def breakdown(
        self, risk_class: str, measure: str, scenario: str, weights: np.ndarray | None = None
    ) -> Breakdown:
        factors, rules = self.weighted_factors(risk_class, measure, weights), self.regulation
        charges: dict[str | int, BucketCharge] = {}
        for bucket, group in factors.groupby("bucket", sort=True):
            rho = rules.scenario(rules.factor_correlation(risk_class, measure, bucket, group), scenario)
            other = rules.is_other_bucket(risk_class, bucket)
            if measure == "Curvature":
                charges[bucket] = curvature_bucket_charge(
                    group["up"].to_numpy(), group["down"].to_numpy(), rho, other
                )
            else:
                charges[bucket] = bucket_charge(group["sensitivity"].to_numpy(), rho, other)
        gamma = rules.scenario(rules.bucket_correlation(risk_class, measure, list(charges)), scenario)
        own = np.array([item.charge for item in charges.values()])
        net = np.array([item.net for item in charges.values()])
        aggregate = curvature_class_charge if measure == "Curvature" else class_charge
        result = aggregate(own, net, gamma)
        buckets = pd.DataFrame(
            {"charge": own, "net": result.net, "side": [item.side for item in charges.values()]},
            index=pd.Index(charges, name="bucket"),
        )
        return Breakdown(result, buckets)

    def capital(self, weights: np.ndarray | None = None) -> Capital:
        components = {
            key: {scenario: self.breakdown(*key, scenario, weights).result.charge for scenario in SCENARIOS}
            for key in self.blocks
        }
        table = pd.DataFrame(components).T.rename_axis(["risk_class", "measure"])
        return Capital(table.reindex(pd.MultiIndex.from_product([RISK_CLASSES, MEASURES], names=table.index.names)).fillna(0.0))

    def selection(self, positions: list[str]) -> np.ndarray:
        return np.isin(self.positions, positions).astype(float)
