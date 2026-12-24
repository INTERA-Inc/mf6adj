"""
Tests the saturation smoothing shared by the lake, well, cell, and storage terms.

Cases:
  - test_saturation_values      : the saturation is MODFLOW's sQuadraticSaturation
                                  at the ends, inside each rounding, and between.
  - test_derivative_matches_fd  : the derivative is a central difference of the
                                  saturation, over intervals of several thicknesses.
  - test_scalar_matches_array    : the scalar saturation equals the array one.
  - test_default_eps            : the default rounding is MODFLOW's, 1e-6.
  - test_no_rounding            : with no rounding the saturation is linear, and
                                  its slope is MODFLOW's below the bottom too.
  - test_no_thickness           : an interval of no thickness is full at or above
                                  its bottom and has no slope, with or without
                                  rounding.
  - test_cubic_values           : the cubic saturation is MODFLOW's sQSaturation,
                                  with its default and its drain coefficients.
  - test_cubic_derivative_matches_fd : the cubic derivative is a central
                                  difference of the cubic saturation.
  - test_cubic_derivative_outside : the cubic derivative is zero below and above
                                  the interval.
  - test_linear_derivative      : the slope of the saturation with no rounding is
                                  one over the thickness inside the interval and
                                  zero outside it.
  - test_interval_derivatives   : the slopes with the top and bottom are central
                                  differences, for the linear and cubic forms.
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
    SATURATION_EPS,
    cubic_saturation,
    cubic_saturation_derivative,
    interval_derivatives,
    linear_saturation_derivative,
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


def test_default_eps():
    assert SATURATION_EPS == 1.0e-6
    top, bot = np.full(4, 1.0), np.zeros(4)
    x = np.array([0.5e-6, 0.3, 1.0 - 0.5e-6, 2.0])
    np.testing.assert_array_equal(
        quadratic_saturation(top, bot, x), quadratic_saturation(top, bot, x, 1.0e-6)
    )
    np.testing.assert_array_equal(
        quadratic_saturation_derivative(top, bot, x),
        quadratic_saturation_derivative(top, bot, x, 1.0e-6),
    )


def test_no_rounding():
    top, bot = np.full(4, 4.0), np.zeros(4)
    x = np.array([-1.0, 1.0, 2.0, 5.0])
    np.testing.assert_array_equal(
        quadratic_saturation(top, bot, x, 0.0), [0.0, 0.25, 0.5, 1.0]
    )
    # MODFLOW clips the head to the bottom, where the slope is not zero
    np.testing.assert_array_equal(
        quadratic_saturation_derivative(top, bot, x, 0.0), [0.25, 0.25, 0.25, 0.0]
    )


def test_no_thickness():
    top = bot = np.full(3, 2.0)
    x = np.array([1.9, 2.0, 2.1])
    np.testing.assert_array_equal(quadratic_saturation(top, bot, x), [0.0, 1.0, 1.0])
    np.testing.assert_array_equal(quadratic_saturation_derivative(top, bot, x), 0.0)
    np.testing.assert_array_equal(
        quadratic_saturation_derivative(top, bot, x, 0.0), 0.0
    )


@pytest.mark.parametrize("c1, c2", [(None, None), (-1.0, 2.0)])
def test_cubic_values(c1, c2):
    fraction = np.array([-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5])
    a, b = (-2.0, 3.0) if c1 is None else (c1, c2)
    expected = np.where(
        fraction < 0.0,
        0.0,
        np.where(fraction < 1.0, a * fraction**3 + b * fraction**2, 1.0),
    )
    top, bot = np.full(7, 3.0), np.full(7, 1.0)
    x = bot + 2.0 * fraction
    if c1 is None:
        sat = cubic_saturation(top, bot, x)
    else:
        sat = cubic_saturation(top, bot, x, c1, c2)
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


def test_cubic_derivative_outside():
    top, bot = np.full(4, 3.0), np.full(4, 1.0)
    x = np.array([0.5, 3.0, 3.5, 2.0])
    slope = cubic_saturation_derivative(top, bot, x, -1.0, 2.0)
    np.testing.assert_array_equal(slope[:3], 0.0)
    assert slope[3] > 0.0


def test_linear_derivative():
    """The slope is one over the thickness inside, and zero outside."""
    x = np.array([-1.0, 1.0, 2.0, 4.999, 5.0, 7.0])
    expected = np.array([0.0, 0.25, 0.25, 0.25, 0.0, 0.0])
    assert np.array_equal(linear_saturation_derivative(5.0, 1.0, x), expected)


@pytest.mark.parametrize("form", ["linear", "cubic"])
def test_interval_derivatives(form):
    """The slopes with the ends of the interval are central differences."""
    if form == "linear":

        def sat(top, bot, x):
            return quadratic_saturation(top, bot, x, eps=0.0)

        slope = linear_saturation_derivative
    else:
        sat, slope = cubic_saturation, cubic_saturation_derivative
    top, bot = 7.0, 3.0
    x = np.linspace(3.1, 6.9, 39)
    dtop, dbot = interval_derivatives(slope(top, bot, x), top, bot, x)
    d = 1.0e-6
    expected_top = (sat(top + d, bot, x) - sat(top - d, bot, x)) / (2.0 * d)
    expected_bot = (sat(top, bot + d, x) - sat(top, bot - d, x)) / (2.0 * d)
    assert np.allclose(dtop, expected_top, rtol=1.0e-7, atol=1.0e-9)
    assert np.allclose(dbot, expected_bot, rtol=1.0e-7, atol=1.0e-9)
