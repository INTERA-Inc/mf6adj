"""Saturation smoothing as MODFLOW 6 forms it in SmoothingFunctions.f90.

MODFLOW 6 rounds the two corners of a saturation that otherwise follows the
head linearly over an interval, so that the conductance and storage that
depend on it have a continuous slope.
"""

import numpy as np

# the smoothing fraction MODFLOW 6 uses where none is given (DEM6)
SATURATION_EPS = 1.0e-6


def _saturated_fraction(top, bot, x):
    """Return the interval thickness and the fraction of it below ``x``."""
    thickness, rise = np.broadcast_arrays(
        np.asarray(top - bot, dtype=float), np.asarray(x - bot, dtype=float)
    )
    over = np.divide(
        rise, thickness, out=np.zeros_like(thickness), where=thickness > 0.0
    )
    return thickness, np.clip(over, 0.0, 1.0)


def quadratic_saturation(top, bot, x, eps=SATURATION_EPS) -> np.ndarray:
    """Return the smoothed saturation over an interval (sQuadraticSaturation).

    An interval of no thickness is fully saturated at or above its bottom.

    Parameters
    ----------
    top, bot : ndarray
        Top and bottom of the interval.
    x : ndarray or float
        Head the saturation is taken at.
    eps : float
        Fraction of the interval each corner is rounded over.

    Returns
    -------
    ndarray
        Smoothed saturation, between zero and one.
    """
    thickness, fraction = _saturated_fraction(top, bot, x)
    if eps <= 0.0:
        sat = fraction
    else:
        scale = 1.0 / (1.0 - eps)
        sat = scale * fraction + 0.5 * (1.0 - scale)
        sat = np.where(fraction < eps, scale * 0.5 * fraction**2 / eps, sat)
        remaining = 1.0 - fraction
        sat = np.where(
            fraction >= 1.0 - eps, 1.0 - scale * 0.5 * remaining**2 / eps, sat
        )
        sat = np.where(fraction >= 1.0, 1.0, sat)
    return np.where(thickness > 0.0, sat, np.asarray(x >= bot, dtype=float))


def quadratic_saturation_scalar(fraction: float, eps: float = SATURATION_EPS) -> float:
    """Return the smoothed saturation of one saturated fraction.

    The same function as :func:`quadratic_saturation`, for a caller that loops
    over single values, where the array form costs far more than the result.
    """
    if fraction <= 0.0:
        return 0.0
    if fraction >= 1.0:
        return 1.0
    scale = 1.0 / (1.0 - eps)
    if fraction < eps:
        return scale * 0.5 * (fraction * fraction) / eps
    if fraction < 1.0 - eps:
        return scale * fraction + 0.5 * (1.0 - scale)
    remaining = 1.0 - fraction
    return 1.0 - scale * 0.5 * (remaining * remaining) / eps


def quadratic_saturation_slope(fraction, eps=SATURATION_EPS) -> np.ndarray:
    """Return the slope of the smoothed saturation with the saturated fraction.

    Parameters
    ----------
    fraction : ndarray
        Saturated fraction of the interval, between zero and one.
    eps : float
        Fraction of the interval each corner is rounded over.

    Returns
    -------
    ndarray
        Slope, zero once the interval is full.
    """
    fraction = np.asarray(fraction, dtype=float)
    scale = 1.0 / (1.0 - eps) if eps < 1.0 else 1.0
    if eps <= 0.0:
        return np.where(fraction < 1.0, scale, 0.0)
    return np.where(
        fraction < eps,
        scale * fraction / eps,
        np.where(
            fraction < 1.0 - eps,
            scale,
            np.where(fraction < 1.0, scale * (1.0 - fraction) / eps, 0.0),
        ),
    )


def quadratic_saturation_derivative(top, bot, x, eps=SATURATION_EPS) -> np.ndarray:
    """Return the slope of the smoothed saturation with head.

    This is sQuadraticSaturationDerivative; it is zero over an interval of no
    thickness.

    Parameters
    ----------
    top, bot : ndarray
        Top and bottom of the interval.
    x : ndarray or float
        Head the slope is taken at.
    eps : float
        Fraction of the interval each corner is rounded over.

    Returns
    -------
    ndarray
        Slope of the saturation with respect to ``x``.
    """
    thickness, fraction = _saturated_fraction(top, bot, x)
    slope = quadratic_saturation_slope(fraction, eps)
    return np.divide(
        slope, thickness, out=np.zeros_like(thickness), where=thickness > 0.0
    )


def cubic_saturation(top, bot, x, c1=-2.0, c2=3.0) -> np.ndarray:
    """Return the cubic saturation over an interval (sQSaturation).

    Parameters
    ----------
    top, bot : ndarray
        Top and bottom of the interval, with top above bottom.
    x : ndarray or float
        Head the saturation is taken at.
    c1, c2 : float
        Coefficients of the cubic and quadratic terms.

    Returns
    -------
    ndarray
        Saturation, between zero and one.
    """
    w = np.asarray(x - bot, dtype=float)
    b = np.asarray(top - bot, dtype=float)
    s = w / b
    y = (c1 / b**3) * w**3 + (c2 / b**2) * w**2
    return np.where(s < 0.0, 0.0, np.where(s < 1.0, y, 1.0))


def cubic_saturation_derivative(top, bot, x, c1=-2.0, c2=3.0) -> np.ndarray:
    """Return the slope of the cubic saturation with head (sQSaturationDerivative).

    Parameters
    ----------
    top, bot : ndarray
        Top and bottom of the interval, with top above bottom.
    x : ndarray or float
        Head the slope is taken at.
    c1, c2 : float
        Coefficients of the cubic and quadratic terms.

    Returns
    -------
    ndarray
        Slope of the saturation with respect to ``x``, zero outside the interval.
    """
    w = np.asarray(x - bot, dtype=float)
    b = np.asarray(top - bot, dtype=float)
    s = w / b
    y = (c1 * 3.0 / b**3) * w**2 + (c2 * 2.0 / b**2) * w
    return np.where((s >= 0.0) & (s < 1.0), y, 0.0)


def linear_saturation_derivative(top, bot, x) -> np.ndarray:
    """Return the slope with head of the saturation with no rounding.

    The saturation is :func:`quadratic_saturation` with ``eps`` of zero. The
    slope is zero outside the interval, where the saturation does not change.

    Parameters
    ----------
    top, bot : ndarray
        Top and bottom of the interval, with top above bottom.
    x : ndarray or float
        Head the slope is taken at.

    Returns
    -------
    ndarray
        Slope of the saturation with respect to ``x``.
    """
    w = np.asarray(x - bot, dtype=float)
    b = np.asarray(top - bot, dtype=float)
    s = w / b
    return np.where((s >= 0.0) & (s < 1.0), 1.0 / b, 0.0)


def interval_derivatives(slope, top, bot, x) -> tuple:
    """Return the slopes of a saturation with the top and bottom of its interval.

    A saturation that is a function of the fraction ``(x - bot) / (top - bot)``
    follows the ends of the interval through its slope with ``x``.

    Parameters
    ----------
    slope : ndarray
        Slope of the saturation with respect to ``x``.
    top, bot : ndarray
        Top and bottom of the interval, with top above bottom.
    x : ndarray or float
        Head the slope was taken at.

    Returns
    -------
    tuple[ndarray, ndarray]
        Slopes with respect to the top and to the bottom.
    """
    fraction = np.asarray(x - bot, dtype=float) / np.asarray(top - bot, dtype=float)
    return -slope * fraction, slope * (fraction - 1.0)
