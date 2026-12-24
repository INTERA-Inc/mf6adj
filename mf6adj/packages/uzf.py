"""The exchange of unsaturated-zone flow cells with the aquifer.

A UZF cell exchanges water with the aquifer through recharge at the water
table, discharge to land surface, and groundwater evapotranspiration. The
discharge is a drain with a drainage depth, and the evapotranspiration follows
the head over the extinction depth, so both have closed forms. Steady-state
recharge is the infiltration less what the cell rejects near land surface. In a
transient step the recharge is routed through the unsaturated zone by
kinematic waves, which are taken from the forward run here, so transient
recharge has no sensitivities and does not change with the head.

MODFLOW 6's own Newton terms for the package are not the derivative of the
exchange, so the derivative is formed here and the matrix is corrected to it.
"""

import numpy as np

from ..utils.utils_modflow import PackageReader
from ..utils.utils_smoothing import (
    cubic_saturation,
    cubic_saturation_derivative,
    interval_derivatives,
    linear_saturation_derivative,
    quadratic_saturation,
)
from .head_dependent import drain_depth_scaling

# the values a UZF cell has a sensitivity to
PARAMETERS = ("finf", "vks", "pet", "extdp", "surfdep")

# the extinction depth below which MODFLOW 6 forms no groundwater
# evapotranspiration, and the fraction of it the linear and square forms round
# the rate off over at the bottom (uzf-et.f90 and UzfEtUtil.f90)
MIN_EXTINCTION_DEPTH = 1.0e-6
LINEAR_ET_ROUNDING = 1.0e-4
SQUARE_ET_ROUNDING = 1.0e-3


def _recharge(h, cell):
    """Return the steady-state recharge and its derivatives."""
    area, finf, vks = cell["area"], cell["finf"], cell["vks"]
    celtop, surfdep, land = cell["celtop"], cell["surfdep"], cell["land"]
    applied = np.minimum(finf, vks)
    # a land-surface cell rejects infiltration linearly as the head rises
    # through the surface depression depth below its top
    bot = celtop - surfdep
    accepted = np.where(land, 1.0 - quadratic_saturation(celtop, bot, h, eps=0.0), 1.0)
    slope = np.where(land, linear_saturation_derivative(celtop, bot, h), 0.0)
    dtop, dbot = interval_derivatives(slope, celtop, bot, h)
    # with the depression depth, the top of the band moves by -1/2 and the
    # bottom by -3/2
    daccepted_dsurfdep = np.where(land, -(-0.5 * dtop - 1.5 * dbot), 0.0)
    return {
        "q": area * applied * accepted,
        "h": -area * applied * slope,
        # MODFLOW 6 ignores the infiltration given to a cell below land surface
        "finf": np.where(land & (finf <= vks), area * accepted, 0.0),
        "vks": np.where(finf > vks, area * accepted, 0.0),
        "surfdep": area * applied * daccepted_dsurfdep,
    }


def _seepage(h, cell):
    """Return the discharge to land surface, as negative inflow, and its derivatives.

    The discharge is a drain at the cell top with a drainage depth of the
    surface depression depth and the cubic scaling.
    """
    area, vks, celtop, surfdep = (
        cell["area"],
        cell["vks"],
        cell["celtop"],
        cell["surfdep"],
    )
    land = cell["land"] & cell["seep"]
    depth = np.where(land, surfdep, 1.0)
    _, factor, dfactor = drain_depth_scaling(h, celtop, depth, cubic=True)
    # the conductance per unit of vks
    per_vks = area / depth
    cond = vks * per_vks
    drive = celtop - h
    dtop, dbot = interval_derivatives(dfactor, celtop + depth, celtop, h)
    # with the depression depth, the top of the scaling interval moves by +1/2
    # and the bottom by -1/2
    dfactor_dsurfdep = 0.5 * dtop - 0.5 * dbot
    terms = {
        "q": cond * factor * drive,
        "h": cond * (dfactor * drive - factor),
        "vks": per_vks * factor * drive,
        "surfdep": -cond * factor * drive / depth
        + cond * (dfactor_dsurfdep * drive - 0.5 * factor),
    }
    return {key: np.where(land, value, 0.0) for key, value in terms.items()}


def _evapotranspiration(h, cell):
    """Return the groundwater evapotranspiration, as a loss, and its derivatives."""
    area, pet, extdp = cell["area"], cell["gwpet"], cell["extdp"]
    surface, celtop, celbot = cell["landtop"], cell["celtop"], cell["celbot"]
    form = cell["gwet"]
    bot = surface - extdp
    linear = form == 1
    rounding = np.where(linear, LINEAR_ET_ROUNDING, SQUARE_ET_ROUNDING) * extdp
    # the linear form evaluates the rounding at the head, or at the bottom of
    # the extinction depth plus the cell thickness where that is lower
    cap = bot + (celtop - celbot)
    capped = linear & (h > cap)
    xr = np.where(capped, cap, h)
    rtop = bot + rounding
    rounded = cubic_saturation(rtop, bot, xr)
    drounded = cubic_saturation_derivative(rtop, bot, xr)
    rdtop, rdbot = interval_derivatives(drounded, rtop, bot, xr)
    rounded_dh = np.where(capped, 0.0, drounded)
    # where that limit applies, it moves with the extinction depth, land
    # surface, and the cell top
    rounded_dext = (
        rdtop * (-1.0 + rounding / extdp) - rdbot - np.where(capped, drounded, 0.0)
    )
    rounded_dsurfdep = -0.5 * (rdtop + rdbot) - np.where(capped, drounded, 0.0)
    # the linear form also scales the rate by the fraction of the extinction
    # depth the water table has risen through
    lin = np.where(linear, quadratic_saturation(surface, bot, h, eps=0.0), 1.0)
    dlin = np.where(linear, linear_saturation_derivative(surface, bot, h), 0.0)
    ldtop, ldbot = interval_derivatives(dlin, surface, bot, h)
    lin_dext = -ldbot
    lin_dsurfdep = -0.5 * (ldtop + ldbot)
    on = (form > 0) & (h >= celbot) & (extdp >= MIN_EXTINCTION_DEPTH)
    land = cell["land"]
    terms = {
        "q": area * pet * lin * rounded,
        "h": area * pet * (dlin * rounded + lin * rounded_dh),
        # MODFLOW passes a cell below land surface its rate and surface from
        # the cell above it, so it has no sensitivity to its own, and sets the
        # rate to zero where evapotranspiration from the unsaturated zone takes
        # all of it
        "pet": np.where(land & ~cell["pet_used"], area * lin * rounded, 0.0),
        "extdp": area * pet * (lin_dext * rounded + lin * rounded_dext),
        "surfdep": np.where(
            land,
            area * pet * (lin_dsurfdep * rounded + lin * rounded_dsurfdep),
            0.0,
        ),
    }
    return {key: np.where(on, value, 0.0) for key, value in terms.items()}


def exchange(h, cell, steady):
    """Return the exchange of each UZF cell with the aquifer and its derivatives.

    Parameters
    ----------
    h : ndarray
        Head in each UZF cell's aquifer cell.
    cell : dict
        Arrays for each UZF cell: ``area``, ``finf``, ``vks``, ``surfdep``,
        ``celtop``, ``celbot``, ``landtop``, ``gwpet``, ``pet_used``,
        ``extdp``, ``land``, ``seep``, ``gwet``, and ``active``.
    steady : bool
        Whether the step is steady state; recharge is formed only then.

    Returns
    -------
    dict[str, ndarray]
        The flow into the aquifer, ``q``, its derivative with respect to the
        head, ``h``, and with respect to each of :data:`PARAMETERS`.
    """
    h = np.asarray(h, dtype=float)
    names = ("q", "h", *PARAMETERS)
    total = {name: np.zeros_like(h) for name in names}
    # a cell with no extinction depth divides by it, and is masked afterwards
    with np.errstate(divide="ignore", invalid="ignore"):
        seep = _seepage(h, cell)
        et = _evapotranspiration(h, cell)
    for name in names:
        total[name] += seep.get(name, 0.0) - et.get(name, 0.0)
    if steady:
        rch = _recharge(h, cell)
        for name in names:
            total[name] += rch.get(name, 0.0)
    active = cell["active"]
    return {name: np.where(active, value, 0.0) for name, value in total.items()}


def forward_terms(gwf, gwf_name: str, tag: str, head, steady: bool) -> dict:
    """Return the UZF terms the adjoint needs at one time step.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow API instance.
    gwf_name : str
        Name of the groundwater-flow model.
    tag : str
        UZF package name.
    head : ndarray
        Simulated head for every node.
    steady : bool
        Whether the step is steady state.

    Returns
    -------
    dict[str, ndarray]
        The head derivative that the hcof and the assembled matrix lack, and
        the derivative of the exchange with respect to each value, keyed by
        dataset name.
    """
    pkg = PackageReader(gwf, gwf_name, tag)
    value, renamed = pkg.value, pkg.renamed
    nbound = int(value("NBOUND")[0])
    nodes = value("NODELIST")[:nbound] - 1
    ibound = gwf.get_value(gwf.get_var_address("IBOUND", gwf_name))
    land = value("LANDFLAG")[:nbound] == 1
    gwpet = renamed("GW_PET", "GWPET")[:nbound]
    cell = {
        "area": value("UZFAREA")[:nbound],
        "finf": value("FINF")[:nbound],
        "vks": value("VKS")[:nbound],
        "surfdep": value("SURFDEP")[:nbound],
        "celtop": value("CELTOP")[:nbound],
        "celbot": value("CELBOT")[:nbound],
        "landtop": value("LANDTOP")[:nbound],
        "gwpet": gwpet,
        # evapotranspiration from the unsaturated zone took all of the rate
        "pet_used": (gwpet <= 0.0) & (value("PET")[:nbound] > 0.0),
        "extdp": renamed("EXT_DEPTH", "EXTDP")[:nbound],
        "land": land,
        "seep": np.full(nbound, int(value("ISEEPFLAG")[0]) == 1),
        "gwet": np.full(nbound, int(value("IGWETFLAG")[0])),
        "active": ibound[nodes] > 0,
    }
    terms = exchange(head[nodes], cell, steady)
    hcof = value("HCOF")[:nbound]
    newton = int(value("INEWTON")[0]) != 0
    deriv = value("DERIV")[:nbound] if newton else np.zeros(nbound)
    dterm_h = np.where(cell["active"], terms["h"] - hcof, 0.0)
    data = {
        "uzf_dterm_h": dterm_h,
        # MODFLOW adds hcof and, under Newton, its own derivative to the
        # diagonal, so the matrix is corrected by the difference
        "uzf_dterm_h_matrix": np.where(cell["active"], dterm_h - deriv, 0.0),
        "uzf_q": terms["q"],
        "uzf_stacked": np.array(
            [int(np.any(renamed("CELL_BELOW", "IVERTCON")[:nbound] > 0))]
        ),
        "uzf_mover": np.array([int(value("IMOVER")[0])]),
    }
    for name in PARAMETERS:
        data[f"uzf_dq_d{name}"] = terms[name]
    return data


def parameter_sensitivities(group, lamb, direct_weights, fixed_nodes) -> dict:
    """Return the sensitivity to each UZF value at one time step.

    Parameters
    ----------
    group : h5py.Group
        Forward-solution group for one UZF package.
    lamb : ndarray
        Adjoint state for every node.
    direct_weights : dict
        Node to weight for the entries a measure takes from this package.
    fixed_nodes : ndarray
        Zero-based nodes held at a constant head.

    Returns
    -------
    dict[str, ndarray]
        Sensitivity for every node, keyed by value name.
    """
    nodes = group["nodelist"][:] - 1
    weight = np.array([direct_weights.get(n, 0.0) for n in nodes])
    free = np.ones(nodes.size, dtype=bool)
    free[np.isin(nodes, fixed_nodes)] = False
    result = {}
    for name in PARAMETERS:
        sens = np.zeros_like(lamb)
        dq = group[f"uzf_dq_d{name}"][:]
        # a cell can contain more than one UZF cell, so the terms accumulate
        np.add.at(sens, nodes[free], ((lamb[nodes] + weight) * dq)[free])
        result[name] = sens
    return result
