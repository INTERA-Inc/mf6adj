"""Head-dependent boundaries: their derivatives, and the corner a drain has.

A general-head, drain, or river boundary carries a flow that follows both the
head in the cell and the values the boundary is given, so a performance measure
has a sensitivity to each.

A drain without a drainage depth switches on and off at its elevation, so its
flow is not differentiable there. The derivative is minus the conductance
approaching from above and zero approaching from below, and a converged solution
leaves drains sitting on that corner because a drain pins the head at its
elevation.
"""

import numpy as np

from ..utils.utils_smoothing import (
    cubic_saturation,
    cubic_saturation_derivative,
    linear_saturation_derivative,
    quadratic_saturation,
)

DRAIN_CORNER_TOL = 1.0e-6
"""Default head above a drain elevation below which the entry is on the corner."""


def drain_corner_entries(group, head, tol=DRAIN_CORNER_TOL):
    """Return the drain entries whose activation state is unresolved.

    Parameters
    ----------
    group : h5py.Group
        Forward-solution group for one drain package.
    head : ndarray
        Simulated head for every node.
    tol : float, optional
        Head above the drain elevation below which the entry is on the corner.
        A value of zero disables the check.

    Returns
    -------
    ndarray
        Boolean mask, true where the entry sits on the corner.
    """
    if tol <= 0.0 or "elev" not in group:
        return np.zeros(group["hcof"].shape[0], dtype=bool)

    nodes = group["nodelist"][:] - 1
    hcof = group["hcof"][:]
    above = head[nodes] - group["elev"][:]
    # an active drain this close to its elevation carries no flow and turns off
    # under any drawdown, so its conductance is not a defensible derivative
    corner = (hcof != 0.0) & (above <= tol)
    # a drain with a drainage depth turns on smoothly, so it has no corner
    if "drndepth" in group:
        corner &= group["drndepth"][:] == 0.0
    return corner


def drop_corner_entries(group, hcof, head, tol=DRAIN_CORNER_TOL):
    """Zero the drain entries that sit on the corner.

    Parameters
    ----------
    group : h5py.Group
        Forward-solution group for one drain package.
    hcof : ndarray
        Boundary hcof for the package.
    head : ndarray
        Simulated head for every node.
    tol : float, optional
        Head above the drain elevation below which the entry is on the corner.

    Returns
    -------
    tuple[ndarray, int]
        Adjusted hcof and the number of entries that were zeroed.
    """
    corner = drain_corner_entries(group, head, tol)
    ncorner = int(corner.sum())
    if ncorner == 0:
        return hcof, 0
    adjusted = hcof.copy()
    adjusted[corner] = 0.0
    return adjusted, ncorner


def drain_depth_scaling(head, elev, depth, cubic):
    """Return the drainage-depth scaling of drains and its head derivative.

    MODFLOW 6 scales the flow of a drain with a nonzero drainage depth by a
    factor that rises from zero to one between the lower and upper of its
    elevation and its elevation plus the depth, and drives the flow from the
    lower of the two.

    Parameters
    ----------
    head : ndarray
        Head in each drain's cell.
    elev : ndarray
        Drain elevation.
    depth : ndarray
        Drainage depth, nonzero.
    cubic : bool
        Whether the package uses the cubic form rather than the linear one.

    Returns
    -------
    tuple[ndarray, ndarray, ndarray]
        Elevation the flow is driven from, scaling factor, and derivative of
        the factor with respect to the head.
    """
    head = np.asarray(head, dtype=float)
    top = np.maximum(elev + depth, elev)
    bot = np.minimum(elev + depth, elev)
    if cubic:
        factor = cubic_saturation(top, bot, head, c1=-1.0, c2=2.0)
        dfactor = cubic_saturation_derivative(top, bot, head, c1=-1.0, c2=2.0)
    else:
        # with no rounding the factor is linear over the interval
        factor = quadratic_saturation(top, bot, head, eps=0.0)
        dfactor = linear_saturation_derivative(top, bot, head)
    return bot, factor, dfactor


def drain_depth_hcof(group, hcof, head):
    """Add the head dependence of the drainage-depth scaling to drain hcof.

    MODFLOW 6's hcof for a drain with a drainage depth is minus its scaling
    factor times its conductance, which leaves out how the factor follows the
    head. A flux measure on the drain needs the whole derivative.

    Parameters
    ----------
    group : h5py.Group
        Forward-solution group for one drain package.
    hcof : ndarray
        Boundary hcof for the package.
    head : ndarray
        Simulated head for every node.

    Returns
    -------
    ndarray
        Derivative of each drain's flow with respect to its cell head.
    """
    if "drndepth" not in group:
        return hcof
    depth = group["drndepth"][:]
    with_depth = depth != 0.0
    if not np.any(with_depth):
        return hcof
    nodes = group["nodelist"][:] - 1
    cond = group["cond"][:] * group["auxmult"][:]
    cubic = bool(group["icubic_scaling"][0])
    h = head[nodes][with_depth]
    bot, _, dfactor = drain_depth_scaling(
        h, group["elev"][:][with_depth], depth[with_depth], cubic
    )
    adjusted = np.array(hcof, dtype=float)
    adjusted[with_depth] += cond[with_depth] * dfactor * (bot - h)
    return adjusted


# the prefixes of the datasets that contain the head derivative of a package's
# exchange that its hcof and the assembled flow equations do not include
HEAD_TERM_PREFIXES = ("lake", "uzf")


def measure_hcof(group, hcof) -> np.ndarray:
    """Return a package's hcof plus the head derivative it lacks.

    A lake's exchange follows the head through its conductance, and a UZF
    cell's through its smoothing functions, as well as through the head
    difference; the hcof contains only the coefficient of the head in a linear
    form of the exchange.
    """
    for prefix in HEAD_TERM_PREFIXES:
        if f"{prefix}_dterm_h" in group:
            return hcof + group[f"{prefix}_dterm_h"][:]
    return hcof


def matrix_head_terms(sol_dataset, gwf_package_dict, nrow, fixed_nodes) -> np.ndarray:
    """Return the diagonal terms that correct the matrix to the exchange derivatives.

    Under the standard formulation MODFLOW uses a lake connection's
    conductance from the previous iteration, and its Newton terms for UZF are
    not the derivative of the exchange, so the difference is added to the
    diagonal.

    Parameters
    ----------
    sol_dataset : h5py.Group
        Forward-solution group for one time step.
    gwf_package_dict : dict
        Mapping of package types to package names.
    nrow : int
        Number of rows in the matrix.
    fixed_nodes : ndarray
        Zero-based nodes held at a constant head, whose rows are not
        corrected.

    Returns
    -------
    ndarray
        The term for each row's diagonal.
    """
    diagonal = np.zeros(int(nrow))
    for pnames in gwf_package_dict.values():
        for pname in pnames:
            if pname not in sol_dataset:
                continue
            grp = sol_dataset[pname]
            for prefix in HEAD_TERM_PREFIXES:
                name = f"{prefix}_dterm_h_matrix"
                if name in grp:
                    np.add.at(diagonal, grp["nodelist"][:] - 1, grp[name][:])
    diagonal[fixed_nodes] = 0.0
    return diagonal


def lam_drhs_dbnd(
    lamb: np.ndarray,
    head: np.ndarray,
    sp_dict: dict,
    direct_weights: dict,
    ptype: str | None = None,
    fixed_nodes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return adjoint-weighted derivatives with respect to boundary terms.

    The ``sp_dict["bound"]`` array is interpreted positionally with
    ``bound[0]`` as boundary head and optional ``bound[1]`` as boundary
    conductance. A drain below its elevation and a river above a head below
    its bottom are formed as MODFLOW forms them, where ``sp_dict["hcof"]``
    marks them and ``sp_dict["rhs"]`` holds the river's leakage.

    Parameters
    ----------
    lamb : ndarray
        Adjoint state array.
    head : ndarray
        Head array.
    sp_dict : dict
        Stress-package data for a single time step containing at least
        ``node`` and ``bound`` arrays, and ``auxmult`` where the package
        scales its values by an auxiliary multiplier.
    direct_weights : dict
        Node to weight for the entries this measure takes from this package.
        A boundary the measure does not name has no direct contribution.
    ptype : str, optional
        Package type, ``"drn6"`` or ``"riv6"`` where the boundary is not
        always connected to the aquifer. A drain package may also give
        ``sp_dict["drndepth"]`` and ``sp_dict["icubic_scaling"]``.
    fixed_nodes : ndarray, optional
        Zero-based nodes held at a constant head, where MODFLOW ignores a
        stress-package entry, so an entry there has no sensitivities.

    A package whose exchange follows its level by more than the conductance,
    a lake, gives that derivative for each entry in ``sp_dict["level_slope"]``.

    Returns
    -------
    tuple[ndarray, ndarray]
        Two arrays containing derivatives with respect to the head-like
        boundary term and the conductance-like boundary term,
        respectively.
    """
    result_head = np.zeros_like(lamb)
    result_cond = np.zeros_like(lamb)

    # for id in sp_dict:
    # A cell can carry more than one boundary from the same package - a
    # lake connected both vertically and horizontally to the same cell, or
    # two river reaches in one cell - and each one contributes to that
    # cell's residual, so the derivatives accumulate rather than overwrite.
    auxmult = sp_dict.get("auxmult")
    hcof = sp_dict.get("hcof")
    rhs = sp_dict.get("rhs")
    level_slope = sp_dict.get("level_slope")
    fixed = np.zeros(lamb.shape, dtype=bool)
    if fixed_nodes is not None:
        fixed[fixed_nodes] = True
    depth = sp_dict.get("drndepth") if ptype == "drn6" else None
    if depth is not None:
        _add_drain_depth_terms(
            lamb,
            head,
            sp_dict,
            direct_weights,
            depth,
            auxmult,
            result_head,
            result_cond,
            fixed,
        )
    for i, (node, bound) in enumerate(zip(sp_dict["node"], sp_dict["bound"])):
        n = node - 1
        # MODFLOW ignores a stress-package entry in a constant-head cell
        if fixed[n]:
            continue
        # MODFLOW forms no head term where a drain is below its elevation or a
        # river is above a head below its bottom. The drain then carries no
        # flow, so its values have no effect, and the river leaks at a rate set
        # by its stage less its bottom rather than less the head. A zero
        # conductance also gives no head term, so the head is checked too. A
        # drain with a drainage depth was formed from its scaling above.
        if depth is not None and depth[i] != 0.0:
            continue
        disconnected = hcof is not None and hcof[i] == 0.0
        if disconnected and ptype == "drn6" and head[n] <= bound[0]:
            continue
        # A package may scale the values it is given by an auxiliary
        # multiplier, which MODFLOW applies to the conductance where it forms
        # its terms. The conductance sensitivity therefore carries it, and so
        # does the head sensitivity, which is the conductance itself.
        multiplier = 1.0 if auxmult is None else float(auxmult[i])
        boundcond = 1e10
        if len(bound) > 1:
            boundcond = bound[1] * multiplier
        # the second item in bound should be cond
        dlevel = boundcond if level_slope is None else float(level_slope[i])
        result_head[n] += lamb[n] * dlevel
        # Add the direct effect, only where the measure sums this
        # package's flux, and weighted the way the measure weights it
        weight = direct_weights.get(n, 0.0)
        if weight != 0.0:
            result_head[n] += weight * dlevel
        # a river given no conductance carries no leakage to say whether it is
        # perched, and its bottom is not stored, so it is formed as connected
        if disconnected and ptype == "riv6" and boundcond != 0.0:
            # the leakage MODFLOW puts on the right-hand side is minus the
            # conductance, with its multiplier, times the stage less the
            # bottom, so its derivative with respect to the conductance given
            # is that right-hand side over the conductance
            drive = -rhs[i] / bound[1]
            result_cond[n] += lamb[n] * drive
            if weight != 0.0:
                result_cond[n] += weight * drive
            continue
        # the first item in bound should be head
        lam_drhs_dcond = lamb[n] * bound[0]
        lam_dadcond_h = -1.0 * lamb[n] * head[n]
        result_cond[n] += (lam_drhs_dcond + lam_dadcond_h) * multiplier
        if weight != 0.0:
            result_cond[n] += weight * (bound[0] - head[n]) * multiplier

    return result_head, result_cond


def _add_drain_depth_terms(
    lamb,
    head,
    sp_dict,
    direct_weights,
    depth,
    auxmult,
    result_head,
    result_cond,
    fixed,
):
    """Add the sensitivities of the drains with a drainage depth.

    The flow is the scaling factor times the conductance times the lower
    elevation less the head, and the factor's interval moves with the
    elevation. The drains are formed together, since a package can hold many.
    """
    with_depth = (depth != 0.0) & ~fixed[np.asarray(sp_dict["node"]) - 1]
    if not np.any(with_depth):
        return
    nodes = np.asarray(sp_dict["node"])[with_depth] - 1
    bound = np.asarray(sp_dict["bound"])[with_depth]
    multiplier = (
        np.ones(nodes.size) if auxmult is None else np.asarray(auxmult)[with_depth]
    )
    cubic = bool(sp_dict.get("icubic_scaling", 1))
    h = head[nodes]
    bot, factor, dfactor = drain_depth_scaling(h, bound[:, 0], depth[with_depth], cubic)
    dq_delev = bound[:, 1] * multiplier * (factor + (h - bot) * dfactor)
    dq_dcond = factor * (bot - h) * multiplier
    weight = np.array([direct_weights.get(n, 0.0) for n in nodes])
    # a cell can hold more than one drain, so the terms accumulate
    np.add.at(result_head, nodes, (lamb[nodes] + weight) * dq_delev)
    np.add.at(result_cond, nodes, (lamb[nodes] + weight) * dq_dcond)
