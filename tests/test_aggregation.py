import numpy as np
import pytest

from frtb_sbm.aggregation import bucket_charge, class_charge, curvature_bucket_charge, curvature_class_charge

RNG = np.random.default_rng(7)


def pair(rho):
    return np.array([[1.0, rho], [rho, 1.0]])


def test_limits_of_the_correlation():
    weighted = np.array([3.0, 4.0])
    assert bucket_charge(weighted, pair(1.0)).charge == pytest.approx(7.0)
    assert bucket_charge(weighted, pair(0.0)).charge == pytest.approx(5.0)
    assert bucket_charge(np.array([3.0, -3.0]), pair(1.0)).charge == 0.0
    assert bucket_charge(np.array([-3.0]), np.eye(1)).charge == pytest.approx(3.0)


def test_bucket_and_class_against_explicit_sums():
    size = 6
    noise = RNG.uniform(0, 0.6, (size, size))
    rho = np.triu(noise, 1) + np.triu(noise, 1).T + np.eye(size)
    weighted, charges = RNG.normal(size=size), RNG.uniform(3, 5, size)
    double = sum(weighted[k] * weighted[m] * rho[k, m] for k in range(size) for m in range(size) if k != m)
    assert bucket_charge(weighted, rho).charge == pytest.approx(np.sqrt(sum(weighted**2) + double))
    across = sum(charges[b] ** 2 for b in range(size)) + double
    assert class_charge(charges, weighted, rho).charge == pytest.approx(np.sqrt(across))


def test_negative_variance_is_floored():
    impossible = np.array([[1, 1, 1], [1, 1, 0], [1, 0, 1.0]])
    assert bucket_charge(np.array([-1.0, 1.0, 1.0]), impossible).charge == 0.0


def test_other_bucket_adds_absolute_values():
    assert bucket_charge(np.array([3.0, -4.0]), np.eye(2), other=True).charge == 7.0
    result = curvature_bucket_charge(np.array([3.0, -4.0]), np.array([1.0, 1.0]), np.eye(2), other=True)
    assert (result.charge, result.net, result.side) == (3.0, -1.0, "up")


def test_alternative_specification():
    # Two names of +1 against two names of -1, with 35% inside and 75% across the buckets
    inside = bucket_charge(np.array([1.0, 1.0]), pair(0.35))
    assert inside.charge**2 == pytest.approx(2.7)
    charges = np.full(2, inside.charge)
    result = class_charge(charges, np.array([2.0, -2.0]), pair(0.75))
    assert result.alternative
    np.testing.assert_allclose(result.net, [np.sqrt(2.7), -np.sqrt(2.7)])
    assert result.charge == pytest.approx(np.sqrt(5.4 - 1.5 * 2.7))
    assert not class_charge(charges, np.array([2.0, 2.0]), pair(0.75)).alternative


def test_curvature_worked_example():
    # Upward: 100^2 - 2 * 0.0625 * 100 * 40 = 9500, downward: 60^2 - 2 * 0.0625 * 30 * 60 = 3375
    first = curvature_bucket_charge(np.array([100.0, -40.0]), np.array([-30.0, 60.0]), pair(0.0625))
    assert (first.side, first.net) == ("up", 60.0)
    assert first.charge == pytest.approx(np.sqrt(9500))
    second = curvature_bucket_charge(np.array([-50.0]), np.array([-20.0]), np.eye(1))
    assert (second.charge, second.side, second.net) == (0.0, "down", -20.0)
    total = curvature_class_charge(np.array([first.charge, 0.0]), np.array([60.0, -20.0]), pair(0.0225))
    assert total.charge == pytest.approx(np.sqrt(9500 - 2 * 0.0225 * 60 * 20))


def test_two_gains_do_not_create_curvature():
    result = curvature_bucket_charge(np.array([-5.0, -8.0]), np.array([-2.0, -1.0]), pair(0.5))
    assert result.charge == 0.0
    assert curvature_class_charge(np.zeros(2), np.array([-5.0, -8.0]), pair(0.5)).charge == 0.0


def test_equal_sides_are_decided_by_the_sum():
    result = curvature_bucket_charge(np.array([-1.0]), np.array([-3.0]), np.eye(1))
    assert (result.side, result.net) == ("up", -1.0)
