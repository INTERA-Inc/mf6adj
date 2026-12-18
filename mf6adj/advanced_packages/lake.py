"""Lake (LAK) coupling for the adjoint solution.

A lake stage is a dependent variable, so the adjoint system is bordered with
the lake water balance rather than holding the stage fixed. The lake specifics
live here so the adjoint solver stays free of package detail, and so the other
advanced packages can follow the same shape.
"""

import numpy as np
import scipy.sparse as sparse

from ..utils.utils_modflow import get_input_context_address, has_input_context
from .maw import saturation_derivative

# MODFLOW 6 treats a connection interval thinner than this as having none
DPREC = 2.220446049250313e-16

# the smoothing fraction MODFLOW 6 rounds the lake saturation over
SATURATION_EPS = 1.0e-6

# Depth over an outlet invert below this is treated as no flow, because
# MODFLOW 6 smooths the rating curve to zero there and the derivative of that
# smoothing is not reproduced here.
OUTLET_MIN_DEPTH = 1.0e-6

# An outlet discharge follows a power of the depth over its invert, so the
# derivative is that exponent times the discharge divided by the depth.
# 0 is a specified rate, 1 is Manning, 2 is a weir.
OUTLET_EXPONENT = {0: 0.0, 1: 5.0 / 3.0, 2: 1.5}


def table_slope(stage, stages, values) -> float:
    """Return the slope of a lake table at a stage.

    MODFLOW 6 interpolates between table rows, so the slope is that of the row
    interval holding the stage; outside the table the nearest interval is used.

    Parameters
    ----------
    stage : float
        Lake stage.
    stages : ndarray
        Table stages, increasing.
    values : ndarray
        Table values at those stages.

    Returns
    -------
    float
        Slope of ``values`` with respect to stage.
    """
    nrow = stages.shape[0]
    irow = 0
    for i in range(nrow - 1):
        if stage >= stages[i]:
            irow = i
    span = stages[irow + 1] - stages[irow]
    if span <= 0.0:
        return 0.0
    return float((values[irow + 1] - values[irow]) / span)


def quadratic_saturation(top, bot, x, eps) -> np.ndarray:
    """Return the smoothed saturated fraction MODFLOW 6 takes over an interval.

    An interval of no thickness is fully saturated at or above its bottom.
    """
    thickness = np.asarray(top - bot, dtype=float)
    over = np.divide(
        x - bot, thickness, out=np.zeros_like(thickness), where=thickness > 0.0
    )
    fraction = np.clip(over, 0.0, 1.0)
    scale = 1.0 / (1.0 - eps)
    sat = scale * fraction + 0.5 * (1.0 - scale)
    sat = np.where(fraction < eps, scale * 0.5 * fraction**2 / eps, sat)
    remaining = 1.0 - fraction
    sat = np.where(fraction >= 1.0 - eps, 1.0 - scale * 0.5 * remaining**2 / eps, sat)
    sat = np.where(fraction >= 1.0, 1.0, sat)
    return np.where(thickness > 0.0, sat, (x >= bot).astype(float))


def surface_slopes(stage, sarea, top, bot, idx) -> tuple:
    """Return the slopes of each lake's volume and surface area with stage.

    Parameters
    ----------
    stage : ndarray
        Stage of each lake.
    sarea : ndarray
        Surface area of each connection; zero for all but vertical ones.
    top, bot : ndarray
        Top and bottom of each connection's interval.
    idx : ndarray
        Zero-based pointer from each lake to its first connection.

    Returns
    -------
    tuple[ndarray, ndarray]
        Slope of volume and slope of surface area, for each lake.
    """
    nlakes = stage.shape[0]
    dvds = np.zeros(nlakes)
    dsads = np.zeros(nlakes)
    for ilak in range(nlakes):
        conns = slice(idx[ilak], idx[ilak + 1])
        s = stage[ilak]
        sat = quadratic_saturation(top[conns], bot[conns], s, SATURATION_EPS)
        dsat = saturation_derivative(top[conns], bot[conns], s, SATURATION_EPS)
        # MODFLOW stores nothing over a connection below its bottom
        slope = np.where(
            s >= bot[conns], sarea[conns] * (dsat * (s - bot[conns]) + sat), 0.0
        )
        dvds[ilak] = slope.sum()
        dsads[ilak] = (sarea[conns] * dsat).sum()
    return dvds, dsads


def conductance_terms(gwf, gwf_name, value, stage, ictype, top, bot) -> tuple:
    """Return how each connection's exchange follows its conductance.

    A connection's conductance is the saturated fraction of the interval it
    covers times its saturated conductance, and MODFLOW takes that fraction at
    a value set by the stage and the head, so the exchange follows both through
    the conductance as well as through their difference. This is the first
    part, for the flow into the aquifer.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.
    gwf_name : str
        Name of the groundwater-flow model.
    value : callable
        Returns a copy of a lake package variable by name.
    stage : ndarray
        Stage of the lake each connection belongs to.
    ictype : ndarray
        Connection type: 0 vertical, 1 horizontal, 2 and 3 embedded.
    top, bot : ndarray
        Top and bottom of each connection's interval.

    Returns
    -------
    tuple[ndarray, ndarray, ndarray]
        The conductance derivative times the stage less the head, with respect
        to the stage and with respect to the head, and one where the stage is
        at or above the bottom of the connection, so the exchange follows it.
    """
    nconn = stage.shape[0]
    # the package node list holds each connection's cell in every release,
    # where the connection array was renamed
    node = value("NODELIST")[:nconn] - 1
    head = gwf.get_value(gwf.get_var_address("X", gwf_name))[node]
    satcond = value("SATCOND")[:nconn]
    icelltype = gwf.get_value(gwf.get_var_address("ICELLTYPE", gwf_name, "NPF"))

    # the value the saturated fraction is taken at, each side capped at the
    # top of the interval
    capped_stage = np.minimum(stage, top)
    capped_head = np.minimum(head, top)
    stage_below = (stage < top).astype(float)
    head_below = (head < top).astype(float)
    if int(value("IGWHCOPT")[0]) > 0:
        x = capped_head
        dxds = np.zeros(nconn)
        dxdh = head_below
    elif int(value("INEWTON")[0]) != 0:
        x = np.maximum(capped_stage, capped_head)
        upstream_lake = capped_stage >= capped_head
        dxds = np.where(upstream_lake, stage_below, 0.0)
        dxdh = np.where(upstream_lake, 0.0, head_below)
    else:
        x = 0.5 * (capped_stage + capped_head)
        dxds = 0.5 * stage_below
        dxdh = 0.5 * head_below

    # MODFLOW uses the full conductance for a vertical connection with no
    # surface depression and for a horizontal one into a cell it does not
    # convert; an embedded connection follows the lake table instead
    varies = ((ictype == 0) & (np.abs(top - bot) >= DPREC)) | (
        (ictype == 1) & (icelltype[node] != 0)
    )
    dsat = np.where(varies, saturation_derivative(top, bot, x, SATURATION_EPS), 0.0)

    # the exchange holds the stage and the head at or above the bottom
    drop = np.maximum(stage, bot) - np.maximum(head, bot)
    dcond = satcond * dsat * drop
    return dcond * dxds, dcond * dxdh, (stage >= bot).astype(float)


def forward_terms(gwf, gwf_name: str, tag: str) -> dict:
    """Return the water-balance terms of a lake package for one time step.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.
    gwf_name : str
        Name of the groundwater-flow model.
    tag : str
        Lake package name from the GWF name file.

    Returns
    -------
    dict
        Stage, storage and evaporating surface against stage, outlets, and the
        lake each connection belongs to. ``lake_is_free`` marks a lake whose
        stage is solved, as opposed to one held constant or inactive.
    """

    input_context = has_input_context(gwf_name, tag, "RAINFALL", gwf)

    def value(name):
        return gwf.get_value(gwf.get_var_address(name, gwf_name, tag.upper())).copy()

    def input_value(name, old_name=None):
        """Return a package input array from where this MODFLOW 6 build holds it."""
        if input_context:
            addr = get_input_context_address(gwf_name, tag, name)
            return gwf.get_value(addr).copy()
        return value(old_name or name)

    def optional(name, default, read=value):
        """Return a package quantity, or a default where MODFLOW omits it.

        A package exposes only what its options bring in, so a lake with no
        mover has no receiver count and one with no rainfall has no rate.
        """
        try:
            return read(name)
        except Exception:
            return np.full(nlakes, default)

    # IDXLAKECONN is a one-based pointer into the connection arrays
    idx = value("IDXLAKECONN") - 1
    nlakes = int(value("NLAKES")[0])
    sarea = value("SAREA")

    lake_of_conn = np.zeros(idx[-1], dtype=int)
    surface_area = np.zeros(nlakes)
    for ilak in range(nlakes):
        lake_of_conn[idx[ilak] : idx[ilak + 1]] = ilak
        surface_area[ilak] = sarea[idx[ilak] : idx[ilak + 1]].sum()

    # ibound is negative for a lake held at a constant stage and zero for an
    # inactive one; only a positive ibound has a water balance to solve
    is_free = (value("IBOUND") > 0).astype(int)

    # Without a table, a lake stores water and catches rain over the vertical
    # connections it covers, each wetted over its surface depression depth.
    # With a stage-volume-area table the lake's storage and its evaporating
    # surface both follow the table instead, so take their slopes at the
    # current stage.
    stage = value("XNEWPAK")
    stage_old = value("XOLDPAK")
    nconn = lake_of_conn.shape[0]
    top = value("TELEV")[:nconn]
    bot = value("BELEV")[:nconn]
    dvds, dsads = surface_slopes(stage, sarea[:nconn], top, bot, idx)
    # the storage carried back to the previous step is the slope at that step's
    # stage, which differs once a step crosses a table interval
    dvds_old, _ = surface_slopes(stage_old, sarea[:nconn], top, bot, idx)
    if int(value("NTABLES")[0]) > 0:
        itab = value("IALAKTAB") - 1
        tabstage = value("TABSTAGE")
        tabvolume = value("TABVOLUME")
        tabsarea = value("TABSAREA")
        for ilak in range(nlakes):
            rows = slice(itab[ilak], itab[ilak + 1])
            # a package can table some lakes and not others
            if tabstage[rows].shape[0] < 2:
                continue
            dvds[ilak] = table_slope(stage[ilak], tabstage[rows], tabvolume[rows])
            dvds_old[ilak] = table_slope(
                stage_old[ilak], tabstage[rows], tabvolume[rows]
            )
            dsads[ilak] = table_slope(stage[ilak], tabstage[rows], tabsarea[rows])

    # an embedded connection's conductance follows the wetted area in the
    # lake table, and that derivative is not formed
    nembedded = np.zeros(nlakes, dtype=int)
    ictype = value("ICTYPE")[:nconn]
    for iconn in range(nconn):
        if ictype[iconn] == 2 or ictype[iconn] == 3:
            nembedded[lake_of_conn[iconn]] += 1

    dterm_s, dterm_h, wet = conductance_terms(
        gwf, gwf_name, value, stage[lake_of_conn], ictype, top, bot
    )
    # an inactive lake exchanges nothing
    active = value("IBOUND")[lake_of_conn] != 0
    dterm_s = np.where(active, dterm_s, 0.0)
    dterm_h = np.where(active, dterm_h, 0.0)

    nreceivers = int(optional("NRECEIVERS", 0)[0])
    noutlets = int(value("NOUTLETS")[0])
    if noutlets > 0:
        # LAKEIN and LAKEOUT are one-based; LAKEOUT of zero or less leaves the
        # model rather than feeding another lake
        outlet = {
            "outlet_lakein": value("LAKEIN") - 1,
            "outlet_lakeout": value("LAKEOUT") - 1,
            "outlet_type": value("IOUTTYPE"),
            "outlet_invert": input_value("INVERT", "OUTINVERT"),
            "outlet_dmax": value("OUTDMAX"),
            "outlet_rate": value("SIMOUTRATE"),
        }
    else:
        outlet = {}

    return {
        **outlet,
        "lake_dsads": dsads,
        "lake_dvds": dvds,
        "lake_dvds_old": dvds_old,
        "lake_evaporation": optional("EVAPORATION", 0.0, input_value),
        "lake_is_free": is_free,
        "lake_dterm_h": dterm_h,
        # under the Newton-Raphson formulation MODFLOW puts the head part in
        # the matrix itself; under the standard formulation it does not
        "lake_dterm_h_matrix": np.zeros_like(dterm_h)
        if int(value("INEWTON")[0]) != 0
        else dterm_h,
        "lake_dterm_s": dterm_s,
        "lake_wet": wet,
        "lake_nembedded": nembedded,
        "lake_noutlets": np.full(nlakes, noutlets, dtype=int),
        "lake_nreceivers": np.full(nlakes, nreceivers, dtype=int),
        "lake_of_conn": lake_of_conn,
        "lake_rainfall": optional("RAINFALL", 0.0, input_value),
        "lake_stage": stage,
        "lake_stage_old": stage_old,
        "lake_surface_area": surface_area,
    }


def measure_hcof(group, hcof) -> np.ndarray:
    """Return a lake's hcof with the part its conductance adds.

    A measure of the exchange follows the head through the conductance as well
    as through the head difference, and only the second is in the hcof.
    """
    if "lake_dterm_h" not in group:
        return hcof
    return hcof + group["lake_dterm_h"][:]


def level_slope(group):
    """Return how each connection's exchange follows the lake stage.

    Returns
    -------
    ndarray or None
        The conductance where the stage is at or above the bottom of the
        connection, plus the part the conductance itself adds; None for a
        package that is not a lake.
    """
    if "lake_dterm_s" not in group:
        return None
    return group["bound"][:, 1] * group["lake_wet"][:] + group["lake_dterm_s"][:]


def matrix_head_terms(sol_dataset, gwf_package_dict, nrow, fixed_nodes) -> np.ndarray:
    """Return the head part of the lake exchange the matrix does not hold.

    Under the standard formulation MODFLOW holds a connection's conductance
    fixed in the matrix, so the part of the exchange that follows the head
    through the conductance is added to the diagonal here. A lake held at a
    constant stage has it too.

    Parameters
    ----------
    sol_dataset : h5py.Group
        Forward-solution group for one time step.
    gwf_package_dict : dict
        Mapping of package types to package names.
    nrow : int
        Number of rows in the matrix.
    fixed_nodes : ndarray
        Zero-based nodes held at a constant head, whose rows MODFLOW leaves
        alone.

    Returns
    -------
    ndarray
        The term for each row's diagonal.
    """
    diagonal = np.zeros(int(nrow))
    for pname in gwf_package_dict.get("lak6", []):
        if pname not in sol_dataset:
            continue
        grp = sol_dataset[pname]
        if "lake_dterm_h_matrix" not in grp:
            continue
        np.add.at(diagonal, grp["nodelist"][:] - 1, grp["lake_dterm_h_matrix"][:])
    diagonal[fixed_nodes] = 0.0
    return diagonal


class LakeCoupling:
    """The lake rows of the bordered adjoint system.

    One instance follows a performance measure through its backward sweep and
    holds the state that spans time steps: the column each free lake occupies
    and the storage each carries back to the previous step.
    """

    def __init__(self, logger=None):
        """Initialize the coupling.

        Parameters
        ----------
        logger : object, optional
            Logger used to report where a lake is only partly differentiated.
        """
        self.logger = logger
        self.carry = {}
        self.columns = {}
        self._warned = set()

    def reset_step(self) -> None:
        """Forget the previous time step's lake state."""
        self.columns = {}
        self.carry = {}

    def _warn(self, message: str) -> None:
        if self.logger is not None:
            self.logger.warning(message)

    def _warn_once(self, pname: str, grp, free) -> None:
        """Warn where a free lake's water balance is differentiated only in part."""
        if pname in self._warned:
            return
        self._warned.add(pname)

        dvds = grp["lake_dvds"][:]
        for ilak in range(free.shape[0]):
            if free[ilak] and dvds[ilak] <= 0.0:
                self._warn(
                    f"lake {ilak + 1} of '{pname}' has a free stage and no "
                    "storage against stage, so its water balance cannot "
                    "constrain the adjoint. A lake with no vertical connection "
                    "and no table has no surface area to store against."
                )

        if "lake_nreceivers" in grp and grp["lake_nreceivers"][:].max() > 0:
            self._warn(
                f"lake package '{pname}' receives water through the mover. "
                "That inflow follows the state of the package providing it, "
                "and the derivative is not formed, so the sensitivity is "
                "approximate."
            )

        if "lake_nembedded" in grp and grp["lake_nembedded"][:].max() > 0:
            self._warn(
                f"lake package '{pname}' has embedded connections. Their "
                "conductance follows the wetted area in the lake table, and "
                "that derivative is not formed, so the sensitivity is "
                "approximate."
            )

    def blocks(self, sol_dataset, gwf_package_dict) -> list:
        """Return the free-stage lakes and the terms coupling them to the aquifer.

        Parameters
        ----------
        sol_dataset : h5py.Group
            Forward-solution group for one time step.
        gwf_package_dict : dict
            Mapping of package types to package names.

        Returns
        -------
        list
            One entry per lake package. A lake held at a constant stage is left
            out, since its stage is not a dependent variable.
        """
        found = []
        for ptype, pnames in gwf_package_dict.items():
            if ptype != "lak6":
                continue
            for pname in pnames:
                if pname not in sol_dataset:
                    continue
                grp = sol_dataset[pname]
                if "lake_of_conn" not in grp:
                    continue
                free = grp["lake_is_free"][:] == 1
                if not free.any():
                    continue

                self._warn_once(pname, grp, free)

                outlets = {}
                if "outlet_lakein" in grp:
                    outlets = {
                        "lakein": grp["outlet_lakein"][:],
                        "lakeout": grp["outlet_lakeout"][:],
                        "type": grp["outlet_type"][:],
                        "invert": grp["outlet_invert"][:],
                        "dmax": grp["outlet_dmax"][:],
                        "rate": grp["outlet_rate"][:],
                    }

                found.append(
                    {
                        "name": pname,
                        "node": grp["nodelist"][:] - 1,
                        "cond": grp["bound"][:, 1],
                        "hcof": grp["hcof"][:],
                        "dterm_s": grp["lake_dterm_s"][:],
                        "wet": grp["lake_wet"][:],
                        "dterm_h": grp["lake_dterm_h"][:],
                        "lake_of_conn": grp["lake_of_conn"][:],
                        "area": grp["lake_surface_area"][:],
                        "dvds": grp["lake_dvds"][:],
                        "dvds_old": grp["lake_dvds_old"][:],
                        "rainfall": grp["lake_rainfall"][:],
                        "dsads": grp["lake_dsads"][:],
                        "evaporation": grp["lake_evaporation"][:],
                        "stage": grp["lake_stage"][:],
                        "free": free,
                        "outlets": outlets,
                    }
                )
        return found

    def dfds(self, entries, kk, blocks) -> dict:
        """Return the derivative of the measure with respect to each lake stage.

        A flux measure on a lake sums the exchange at the cells it names, and
        that exchange depends on the lake stage as well as on the head.

        Returns
        -------
        dict
            ``(package name, lake)`` mapped to the derivative.
        """
        result = {}
        for block in blocks:
            weights = {
                pfr.inode: pfr.weight
                for pfr in entries
                if pfr.kperkstp == kk and pfr.pm_type == block["name"]
            }
            if not weights:
                continue
            for iconn in range(block["node"].shape[0]):
                node = int(block["node"][iconn])
                if node not in weights:
                    continue
                key = (block["name"], int(block["lake_of_conn"][iconn]))
                # the conductance follows the stage too
                dqds = float(block["cond"][iconn]) * float(block["wet"][iconn])
                dqds += float(block["dterm_s"][iconn])
                result[key] = result.get(key, 0.0) + weights[node] * dqds
        return result

    def outlet_derivative(self, block, ioutlet) -> float:
        """Return the derivative of an outlet discharge with respect to stage."""
        outlets = block["outlets"]
        ilak = int(outlets["lakein"][ioutlet])
        exponent = OUTLET_EXPONENT.get(int(outlets["type"][ioutlet]), 0.0)
        if exponent == 0.0:
            return 0.0

        depth = float(block["stage"][ilak]) - float(outlets["invert"][ioutlet])
        dmax = float(outlets["dmax"][ioutlet])
        if depth < OUTLET_MIN_DEPTH:
            return 0.0
        if dmax > 0.0 and depth > dmax:
            # the rating is evaluated at the capped depth, so it stops
            # responding to the stage
            return 0.0

        # the rate is negative leaving the lake
        discharge = -float(outlets["rate"][ioutlet])
        return exponent * discharge / depth

    def augment(self, amat, rhs, blocks, dt, dfds, nnodes, transient=True):
        """Border the adjoint system with the lake water-balance equations.

        Returns
        -------
        tuple
            The bordered matrix and the bordered right-hand side. The column
            each free lake occupies is kept on the instance.
        """
        self.columns = {}
        ilake = 0
        for block in blocks:
            for ilak in range(block["free"].shape[0]):
                if block["free"][ilak]:
                    self.columns[(block["name"], ilak)] = ilake
                    ilake += 1
        nlake = ilake

        # dR/ds for the aquifer rows, dL/dh for the lake rows, and the lake's
        # own storage and conductance on the diagonal
        drds = sparse.lil_matrix((int(nnodes), int(nlake)))
        dldh = sparse.lil_matrix((int(nlake), int(nnodes)))
        diag = np.zeros(nlake)
        for block in blocks:
            for iconn in range(block["node"].shape[0]):
                key = (block["name"], int(block["lake_of_conn"][iconn]))
                if key not in self.columns:
                    continue
                node = int(block["node"][iconn])
                cond = float(block["cond"][iconn])
                icol = self.columns[key]
                # A lake perched above the water table leaks at a rate set by
                # its bed rather than by the head beneath it, and MODFLOW marks
                # that by leaving hcof at zero, so the head side drops out. A
                # stage below the bottom of the connection is held at that
                # bottom, so the stage side drops out. The conductance follows
                # the stage and the head as well, which adds to both sides.
                dterm_s = float(block["dterm_s"][iconn])
                dqds = cond * float(block["wet"][iconn]) + dterm_s
                drds[node, icol] += dqds
                dldh[icol, node] += float(block["hcof"][iconn]) + float(
                    block["dterm_h"][iconn]
                )
                diag[icol] += dqds

        for key, icol in self.columns.items():
            for block in blocks:
                if block["name"] != key[0]:
                    continue
                ilak = key[1]
                # a steady-state step has no change in lake storage
                if transient:
                    diag[icol] += float(block["dvds"][ilak]) / dt
                # a lake whose surface grows with stage evaporates more as it
                # rises, and catches more rain, which act in opposite senses
                net_rate = float(block["evaporation"][ilak]) - float(
                    block["rainfall"][ilak]
                )
                diag[icol] += net_rate * float(block["dsads"][ilak])

        dlds = sparse.lil_matrix((int(nlake), int(nlake)))
        for icol in range(nlake):
            dlds[icol, icol] = diag[icol]

        # an outlet drains the lake it leaves, and fills the lake it enters
        for block in blocks:
            outlets = block["outlets"]
            if not outlets:
                continue
            for ioutlet in range(outlets["lakein"].shape[0]):
                source = (block["name"], int(outlets["lakein"][ioutlet]))
                if source not in self.columns:
                    continue
                dqds = self.outlet_derivative(block, ioutlet)
                if dqds == 0.0:
                    continue
                icol = self.columns[source]
                dlds[icol, icol] += dqds
                destination = (block["name"], int(outlets["lakeout"][ioutlet]))
                if destination in self.columns:
                    dlds[self.columns[destination], icol] -= dqds

        # amat is already transposed, so the lake blocks are transposed too
        bordered = sparse.bmat(
            [
                [amat, dldh.transpose()],
                [drds.transpose(), dlds.transpose()],
            ],
            format="csr",
        )

        # same convention as the aquifer rows: the carry-back from the later
        # time step minus the measure's own derivative
        rhs_lake = np.zeros(nlake)
        for key, icol in self.columns.items():
            rhs_lake[icol] = self.carry.get(key, 0.0) - dfds.get(key, 0.0)
        return bordered, np.concatenate((rhs, rhs_lake))

    def split(self, lamb, blocks, dt, nnodes, carry_back=True):
        """Take the lake stages off the solution and carry their storage back.

        Parameters
        ----------
        carry_back : bool
            False for a steady-state step, and for an instantaneous measure,
            where each time step is solved on its own.

        Returns
        -------
        ndarray
            The aquifer part of the adjoint state.
        """
        lake_lamb = lamb[nnodes:]
        self.carry = {}
        if carry_back:
            for block in blocks:
                for key, icol in self.columns.items():
                    if key[0] != block["name"]:
                        continue
                    # the storage that links the steps is the slope at the
                    # previous step's stage
                    dvds = float(block["dvds_old"][key[1]])
                    self.carry[key] = dvds / dt * lake_lamb[icol]
        return lamb[:nnodes]
