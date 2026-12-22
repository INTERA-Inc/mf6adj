"""
Tests the saturation smoothing shared by the lake, well, cell, and storage terms.

Cases:
  - test_saturation_values      : the saturation is MODFLOW's sQuadraticSaturation
                                  at the ends, inside each rounding, and between.
  - test_derivative_matches_fd  : the derivative is a central difference of the
                                  saturation, over intervals of several thicknesses.
  - test_scalar_matches_array    : the scalar saturation equals the array one.
  - test_no_rounding            : with no rounding the saturation is linear.
  - test_no_thickness           : an interval of no thickness is full at or above
                                  its bottom and has no slope.
  - test_cubic_values           : the cubic saturation is MODFLOW's sQSaturation,
                                  with its default and its drain coefficients.
  - test_cubic_derivative_matches_fd : the cubic derivative is a central
                                  difference of the cubic saturation.
"""

import pathlib as pl
import sys

import numpy as np
import pytest

try:
    import mf6adj
except ImportError:
    sys.path.insert(0, str(pl.Path("../").resolve()))
    import mf6adj

from mf6adj.utils.utils_smoothing import (
    cubic_saturation,
    cubic_saturation_derivative,
    quadratic_saturation,
    quadratic_saturation_derivative,
    quadratic_saturation_scalar,
)

EPS = 0.1


def test_saturation_values():
    scale = 1.0 / (1.0 - EPS)
    fraction = np.array([-0.5, 0.0, 0.05, 0.5, 0.95, 1.0, 1.5])
    expected = np.array(
        [
            0.0,
            0.0,
            scale * 0.5 * 0.05**2 / EPS,
            scale * 0.5 + 0.5 * (1.0 - scale),
            1.0 - scale * 0.5 * 0.05**2 / EPS,
            1.0,
            1.0,
        ]
    )
    top, bot = np.full(7, 3.0), np.full(7, 1.0)
    sat = quadratic_saturation(top, bot, bot + 2.0 * fraction, EPS)
    np.testing.assert_allclose(sat, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("thickness", [0.5, 2.0, 40.0])
def test_derivative_matches_fd(thickness):
    fraction = np.array([0.02, 0.07, 0.3, 0.6, 0.93, 0.98])
    bot = np.full(fraction.shape, -1.0)
    top = bot + thickness
    x = bot + thickness * fraction
    dx = 1.0e-6 * thickness
    fd = (
        quadratic_saturation(top, bot, x + dx, EPS)
        - quadratic_saturation(top, bot, x - dx, EPS)
    ) / (2.0 * dx)
    np.testing.assert_allclose(
        quadratic_saturation_derivative(top, bot, x, EPS), fd, rtol=1e-6
    )


def test_scalar_matches_array():
    fraction = np.r_[np.linspace(-0.1, 1.1, 241), 0.5 * EPS, 1.0 - 0.5 * EPS]
    expected = quadratic_saturation(
        np.ones_like(fraction), np.zeros_like(fraction), fraction, EPS
    )
    actual = [quadratic_saturation_scalar(float(f), EPS) for f in fraction]
    np.testing.assert_array_equal(actual, expected)


def test_no_rounding():
    top, bot = np.full(3, 4.0), np.zeros(3)
    x = np.array([1.0, 2.0, 5.0])
    np.testing.assert_array_equal(
        quadratic_saturation(top, bot, x, 0.0), [0.25, 0.5, 1.0]
    )
    np.testing.assert_array_equal(
        quadratic_saturation_derivative(top, bot, x, 0.0), [0.25, 0.25, 0.0]
    )


def test_no_thickness():
    top = bot = np.full(3, 2.0)
    x = np.array([1.9, 2.0, 2.1])
    np.testing.assert_array_equal(quadratic_saturation(top, bot, x), [0.0, 1.0, 1.0])
    np.testing.assert_array_equal(quadratic_saturation_derivative(top, bot, x), 0.0)


@pytest.mark.parametrize("c1, c2", [(-2.0, 3.0), (-1.0, 2.0)])
def test_cubic_values(c1, c2):
    fraction = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    expected = np.where(
        fraction < 0.0,
        0.0,
        np.where(fraction < 1.0, c1 * fraction**3 + c2 * fraction**2, 1.0),
    )
    top, bot = np.full(7, 3.0), np.full(7, 1.0)
    sat = cubic_saturation(top, bot, bot + 2.0 * fraction, c1, c2)
    np.testing.assert_allclose(sat, expected, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("thickness", [0.5, 2.0, 40.0])
def test_cubic_derivative_matches_fd(thickness):
    fraction = np.array([0.02, 0.3, 0.6, 0.98])
    bot = np.full(fraction.shape, -1.0)
    top = bot + thickness
    x = bot + thickness * fraction
    dx = 1.0e-6 * thickness
    fd = (
        cubic_saturation(top, bot, x + dx, -1.0, 2.0)
        - cubic_saturation(top, bot, x - dx, -1.0, 2.0)
    ) / (2.0 * dx)
    np.testing.assert_allclose(
        cubic_saturation_derivative(top, bot, x, -1.0, 2.0), fd, rtol=1e-6
    )
