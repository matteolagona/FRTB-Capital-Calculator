from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

SCENARIOS = ("low", "medium", "high")
RISK_CLASSES = ("GIRR", "CSR", "Equity", "Commodity", "FX")
MEASURES = ("Delta", "Vega", "Curvature")


class Regulation:
    def __init__(self, parameters: dict[str, Any], reporting_currency: str, reduced_weights: bool = True):
        self.parameters = parameters
        self.reporting_currency = reporting_currency
        self.reduced_weights = reduced_weights

    def tenors(self, risk_class: str) -> list[float | None]:
        if risk_class in ("Equity", "FX"):
            return [None]
        return [float(tenor) for tenor in self.parameters[risk_class.lower()]["tenors"]]

    def _divisor(self, risk_class: str, currency: str) -> float:
        if not self.reduced_weights:
            return 1.0
        if risk_class == "GIRR":
            specified = {*self.parameters["specified_currencies"], self.reporting_currency}
            return np.sqrt(2) if currency in specified else 1.0
        # Two currencies which are both paired with the dollar form a first-order cross
        pairs = {*self.parameters["specified_usd_pairs"], "USD"}
        return np.sqrt(2) if {currency, self.reporting_currency} <= pairs else 1.0

    def delta_weight(self, risk_class: str, bucket: str | int, tenor: float | None = None) -> float:
        if risk_class == "GIRR":
            table = dict(zip(self.tenors("GIRR"), self.parameters["girr"]["risk_weights"]))
            return table[tenor] / self._divisor(risk_class, bucket)
        if risk_class == "FX":
            return self.parameters["fx"]["risk_weight"] / self._divisor(risk_class, bucket)
        return self.parameters[risk_class.lower()]["risk_weights"][bucket]

    def curvature_weight(self, risk_class: str, bucket: str | int) -> float:
        return max(self.delta_weight(risk_class, bucket, tenor) for tenor in self.tenors(risk_class))

    def vega_weight(self, risk_class: str, bucket: str | int) -> float:
        weights = self.parameters["vega"]["risk_weights"]
        if risk_class != "Equity":
            return weights[risk_class.lower()]
        equity = self.parameters["equity"]
        small = bucket in equity["small_cap_buckets"] or bucket == equity["other_bucket"]
        return weights["equity_small" if small else "equity_large"]

    def is_other_bucket(self, risk_class: str, bucket: str | int) -> bool:
        return risk_class in ("CSR", "Equity") and bucket == self.parameters[risk_class.lower()]["other_bucket"]

    def factor_correlation(self, risk_class: str, measure: str, bucket: str | int, factors: pd.DataFrame) -> np.ndarray:
        names, tenors = factors["name"].to_numpy(), factors["tenor"].to_numpy()
        same_name = names[:, None] == names[None, :]
        correlation = np.where(same_name, 1.0, self._name_correlation(risk_class, bucket))
        if measure == "Delta" and risk_class == "GIRR":
            position = [self.tenors("GIRR").index(tenor) for tenor in tenors]
            correlation = np.array(self.parameters["girr"]["tenor_correlation"])[np.ix_(position, position)]
        elif measure == "Delta" and risk_class in ("CSR", "Commodity"):
            across = self.parameters[risk_class.lower()]["tenor_correlation"]
            correlation = correlation * np.where(tenors[:, None] == tenors[None, :], 1.0, across)
        elif measure == "Vega":
            correlation = correlation * self._maturity_correlation(tenors)
            if risk_class == "GIRR":
                correlation = correlation * self._maturity_correlation(factors["underlying_tenor"].to_numpy())
        return correlation**2 if measure == "Curvature" else np.minimum(correlation, 1.0)

    def _name_correlation(self, risk_class: str, bucket: str | int) -> float:
        parameters = self.parameters.get(risk_class.lower(), {})
        if risk_class == "CSR":
            return parameters["index_name_correlation" if bucket in parameters["index_buckets"] else "name_correlation"]
        if risk_class in ("Equity", "Commodity"):
            return parameters["name_correlation"].get(bucket, 0.0)
        return 1.0

    def _maturity_correlation(self, maturities: np.ndarray) -> np.ndarray:
        gap = np.abs(maturities[:, None] - maturities[None, :])
        shorter = np.minimum(maturities[:, None], maturities[None, :])
        return np.exp(-self.parameters["vega"]["maturity_decay"] * (gap / shorter).astype(float))

    def bucket_correlation(self, risk_class: str, measure: str, buckets: list[str | int]) -> np.ndarray:
        correlation = np.array([[1.0 if b == c else self._gamma(risk_class, b, c) for c in buckets] for b in buckets])
        return correlation**2 if measure == "Curvature" else correlation

    def _gamma(self, risk_class: str, b: str | int, c: str | int) -> float:
        parameters = self.parameters[risk_class.lower()]
        if risk_class == "CSR":
            sector = parameters["sector_correlation"][parameters["sectors"][b]][parameters["sectors"][c]]
            rated = max(b, c) < parameters["other_bucket"]
            different_quality = rated and (b >= 9) != (c >= 9)
            return sector * (parameters["rating_correlation"] if different_quality else 1.0)
        if risk_class == "Equity":
            values, indices = parameters["bucket_correlation"], parameters["index_buckets"]
            if parameters["other_bucket"] in (b, c):
                return 0.0
            if b in indices and c in indices:
                return values["indices"]
            return values["sector_index" if b in indices or c in indices else "sectors"]
        if risk_class == "Commodity" and parameters["uncorrelated_bucket"] in (b, c):
            return 0.0
        return parameters["bucket_correlation"]

    def scenario(self, correlation: np.ndarray, name: str) -> np.ndarray:
        if name == "high":
            return np.minimum(self.parameters["scenarios"]["high_multiplier"] * correlation, 1.0)
        if name == "low":
            return np.maximum(2 * correlation - 1, self.parameters["scenarios"]["low_multiplier"] * correlation)
        return correlation
