from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BucketCharge:
    charge: float
    net: float
    side: str = ""


@dataclass(frozen=True)
class ClassCharge:
    charge: float
    net: np.ndarray
    alternative: bool = False


def _quadratic_form(own: np.ndarray, cross: np.ndarray, correlation: np.ndarray) -> float:
    off_diagonal = correlation - np.diag(np.diag(correlation))
    return float(own @ own + cross @ off_diagonal @ cross)


def _both_not_negative(values: np.ndarray) -> np.ndarray:
    negative = values < 0
    return np.where(negative[:, None] & negative[None, :], 0.0, 1.0)


def bucket_charge(weighted: np.ndarray, correlation: np.ndarray, other: bool = False) -> BucketCharge:
    if other:
        return BucketCharge(float(np.abs(weighted).sum()), float(weighted.sum()))
    variance = _quadratic_form(weighted, weighted, correlation)
    return BucketCharge(np.sqrt(max(variance, 0.0)), float(weighted.sum()))


def curvature_bucket_charge(
    up: np.ndarray, down: np.ndarray, correlation: np.ndarray, other: bool = False
) -> BucketCharge:
    sides = {}
    for side, losses in (("up", up), ("down", down)):
        positive = np.maximum(losses, 0.0)
        if other:
            sides[side] = float(positive.sum())
        else:
            variance = _quadratic_form(positive, losses, correlation * _both_not_negative(losses))
            sides[side] = np.sqrt(max(variance, 0.0))
    if sides["up"] == sides["down"]:
        side = "up" if up.sum() > down.sum() else "down"
    else:
        side = max(sides, key=sides.get)
    return BucketCharge(sides[side], float((up if side == "up" else down).sum()), side)


def class_charge(charges: np.ndarray, net: np.ndarray, correlation: np.ndarray) -> ClassCharge:
    variance = _quadratic_form(charges, net, correlation)
    alternative = variance < 0
    if alternative:
        net = np.clip(net, -charges, charges)
        variance = _quadratic_form(charges, net, correlation)
    return ClassCharge(np.sqrt(max(variance, 0.0)), net, alternative)


def curvature_class_charge(charges: np.ndarray, net: np.ndarray, correlation: np.ndarray) -> ClassCharge:
    variance = _quadratic_form(charges, net, correlation * _both_not_negative(net))
    return ClassCharge(np.sqrt(max(variance, 0.0)), net)
