"""Multi-aquifer well (MAW) coupling for the adjoint solution.

A multi-aquifer well head is a dependent variable, and MODFLOW solves it with
the flow equations rather than separately, so the equation of each well is
already one of the flow equations the adjoint is taken from. Unlike a lake or a
reach, no equation has to be added for a well or its equation rebuilt.

What is left is the right-hand side of each well's equation, the derivative of
a performance measure with respect to the well head, and the storage that links
one time step to the next.
"""

import numpy as np

from ..utils.utils_modflow import PackageReader
from ..utils.utils_smoothing import quadratic_saturation_derivative
from .coupling import PackageCoupling

# MODFLOW 6 marks a well option that was not given with this value
NOT_SET = 1.0e20


def forward_terms(gwf, gwf_name: str, tag: str) -> dict:
    """Return the well terms of a multi-aquifer well package for one time step.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        The running MODFLOW 6 groundwater-flow model.
    gwf_name : str
        Name of the groundwater-flow model.
    tag : str
        Multi-aquifer well package name from the GWF name file.

    Returns
    -------
    dict
        Where the equation of each well sits among the flow equations, the
        well each connection belongs to, the conductance of each connection, and
        the terms of the well's own storage. ``well_is_free`` marks a well whose
        head is solved, as opposed to one with a constant head or an inactive
        one. ``well_rate_limited`` marks a package whose rate follows the well
        head through a shutoff, a pumping-rate reduction, or a flowing well.
    """

    pkg = PackageReader(gwf, gwf_name, tag)
    value, optional = pkg.value, pkg.optional

    # IDXLOCNODE is the one-based position of the well's equation among the
    # flow equations, which already counts the wells of any package before it
    row = value("IDXLOCNODE") - 1
    nwells = row.shape[0]
    # IMAP is the one-based well each connection belongs to
    well_of_conn = value("IMAP") - 1

    # MODFLOW keeps a well's status in the model ibound, at the position of its
    # equation: positive for a well whose head is solved, zero for an inactive
    # one, and negative for one with a constant head. Only
    # the first has a water balance to solve, and the sign separates the other
    # two, which do not have the same terms.
    ibound = gwf.get_value(gwf.get_var_address("IBOUND", gwf_name))
    status = ibound[row]
    is_free = (status > 0).astype(int)

    # The well stores water over its own area, and MODFLOW clips the head it
    # stores against to the screen, so a well whose head left the screen
    # between the two steps stores nothing more as that head moves.
    head_old = value("XOLDPAK")
    head_sto_old = value("XOLDSTO")
    stores = is_free * (head_sto_old == head_old)

    # A connection's conductance follows the upstream head through the
    # saturated fraction of the screen it covers, so the exchange follows that
    # head twice over. Under the Newton-Raphson formulation the flow equations
    # contain the second part, and a measure of the exchange needs it too.
    # Under the standard formulation MODFLOW uses the conductance of the
    # previous iteration. The flow equations do not contain how it follows the
    # head, and the measure omits it as well.
    cond = value("SIMCOND")
    # MODFLOW scales the conductance a connection is given by the saturated
    # fraction of the screen, so a sensitivity to the value the user gives
    # contains that fraction
    satcond = value("SATCOND")
    sat = np.divide(cond, satcond, out=np.ones_like(cond), where=satcond > 0.0)
    head = value("HEAD")
    node = value("NODELIST") - 1
    hgwf = gwf.get_value(gwf.get_var_address("X", gwf_name))[node]
    hmaw = head[well_of_conn]
    # the derivative attaches to whichever side is upstream
    maw_upstream = hmaw > hgwf
    # MODFLOW pins the saturation at one in a cell it does not convert, where
    # the conductance is the full thickness and does not follow the head
    icelltype = gwf.get_value(gwf.get_var_address("ICELLTYPE", gwf_name, "NPF"))
    # an inactive well or connection exchanges nothing and MODFLOW forms no
    # Newton term for it; IBOUNDCONN is absent before 6.9.0, where every
    # connection is active
    conn_active = (optional("IBOUNDCONN", 1, cond.shape[0]) != 0) & (
        status[well_of_conn] != 0
    )
    if int(value("INEWTON")[0]) != 0:
        dsatdh = quadratic_saturation_derivative(
            value("TOPSCRN"),
            value("BOTSCRN"),
            np.maximum(hmaw, hgwf),
            float(value("SATOMEGA")[0]),
        )
        # the same term MODFLOW forms: the slope of the conductance times the
        # head difference that drives the exchange
        dterm = np.where(
            (icelltype[node] != 0) & conn_active,
            dsatdh * value("SATCOND") * (hgwf - hmaw),
            0.0,
        )
    else:
        dterm = np.zeros_like(cond)

    # a rate that follows the well head is in the well's equation only where
    # MODFLOW assembled its derivative, which is the Newton-Raphson formulation
    limited = (
        (optional("SHUTOFFLEVEL", NOT_SET, nwells) < NOT_SET)
        | (optional("PUMPELEV", NOT_SET, nwells) < NOT_SET)
        | (optional("REDUCTION_LENGTH", NOT_SET, nwells) < NOT_SET)
        | (optional("FWCONDSIM", 0.0, nwells) > 0.0)
    ).astype(int)

    return {
        "well_area": value("AREA"),
        "well_cond": cond,
        "well_dterm": dterm,
        "well_head": head,
        "well_maw_upstream": maw_upstream.astype(int),
        "well_head_old": head_old,
        "well_is_free": is_free,
        "well_imover": np.full(nwells, int(optional("IMOVER", 0, 1)[0]), dtype=int),
        "well_iss": np.full(nwells, int(value("IMAWISS")[0]), dtype=int),
        "well_of_conn": well_of_conn,
        "well_rate_limited": limited,
        "well_row": row,
        "well_status": status,
        "well_sat": sat,
        "well_stores": stores,
    }


class MawCoupling(PackageCoupling):
    """The multi-aquifer well equations of the adjoint.

    One coupling is made for each performance measure and used while the
    adjoint is solved backward through the time steps. It keeps what links one
    time step to the next: where the equation of each well sits, and the
    storage term that links each well to the previous step.
    """

    def __init__(self, logger=None):
        """Initialize the coupling.

        Parameters
        ----------
        logger : object, optional
            Logger used to report where a well is only partly differentiated.
        """
        super().__init__(logger)
        self.carry = {}
        self.rows = {}

    def reset_step(self) -> None:
        """Forget the previous time step's well state."""
        self.rows = {}
        self.carry = {}

    def _warn_once(self, pname: str, grp, is_newton: bool) -> None:
        """Warn where a well's equation is differentiated only in part."""
        if pname in self._warned:
            return
        self._warned.add(pname)

        if not is_newton and grp["well_rate_limited"][:].max() > 0:
            self._warn(
                f"multi-aquifer well package '{pname}' limits a rate on the "
                "well head, through a shutoff, a pumping-rate reduction, or a "
                "flowing well, and the flow model did not use the "
                "Newton-Raphson formulation. The limited rate is taken from the "
                "forward run, and how the limit follows the head is omitted, "
                "so the sensitivity is approximate."
            )

        if grp["well_imover"][:].max() > 0:
            self._warn(
                f"multi-aquifer well package '{pname}' exchanges water through "
                "the mover. That flow is taken from the forward run, and how it "
                "follows the state of the package on the other side is "
                "omitted, so the sensitivity is approximate."
            )

    def blocks(
        self, sol_dataset, gwf_package_dict, is_newton=True, fixed_nodes=None
    ) -> list:
        """Return the wells and the terms coupling them to the aquifer.

        Parameters
        ----------
        sol_dataset : h5py.Group
            Forward-solution group for one time step.
        gwf_package_dict : dict
            Mapping of package types to package names.
        is_newton : bool, optional
            Whether the flow model used the Newton-Raphson formulation.
        fixed_nodes : ndarray, optional
            Zero-based nodes with a constant head.

        Returns
        -------
        list
            The well terms of each multi-aquifer well package.
        """
        found = []
        for ptype, pnames in gwf_package_dict.items():
            if ptype != "maw6":
                continue
            for pname in pnames:
                if pname not in sol_dataset:
                    continue
                grp = sol_dataset[pname]
                if "well_row" not in grp:
                    continue

                self._warn_once(pname, grp, is_newton)

                node = grp["nodelist"][:] - 1
                found.append(
                    {
                        "name": pname,
                        "node": node,
                        # MODFLOW keeps a connection in a constant-head cell in
                        # the well's equation, but reports no flow through it
                        "fixed": (
                            np.zeros(node.shape, dtype=bool)
                            if fixed_nodes is None
                            else np.isin(node, fixed_nodes)
                        ),
                        "cond": grp["well_cond"][:],
                        "area": grp["well_area"][:],
                        "dterm": grp["well_dterm"][:],
                        "head": grp["well_head"][:],
                        "maw_upstream": grp["well_maw_upstream"][:] == 1,
                        "free": grp["well_is_free"][:] == 1,
                        "iss": grp["well_iss"][:],
                        "row": grp["well_row"][:],
                        "status": grp["well_status"][:],
                        "sat": grp["well_sat"][:],
                        "stores": grp["well_stores"][:],
                        "well_of_conn": grp["well_of_conn"][:],
                    }
                )
        return found

    def claimed_rows(self, blocks) -> set:
        """Return where the equations of these packages' wells sit."""
        claimed = set()
        for block in blocks:
            claimed.update(int(row) for row in block["row"])
        return claimed

    @staticmethod
    def _weights(entries, kk, block) -> dict:
        """Return the weight this measure gives each node of one package."""
        return {
            pfr.inode: pfr.weight
            for pfr in entries
            if pfr.kperkstp == kk and pfr.pm_type == block["name"]
        }

    def dfds(self, entries, kk, blocks) -> dict:
        """Return the derivative of the measure with respect to each well head.

        A flux measure on a multi-aquifer well sums the exchange at the cells
        it names, and that exchange depends on the well head as well as on the
        head in the cell. Where the well is the upstream side, it also sets the
        conductance, and that part is included too.

        Returns
        -------
        dict
            ``(package name, well)`` mapped to the derivative.
        """
        result = {}
        for block in blocks:
            weights = self._weights(entries, kk, block)
            if not weights:
                continue
            for iconn in range(block["node"].shape[0]):
                node = int(block["node"][iconn])
                if node not in weights or block["fixed"][iconn]:
                    continue
                key = (block["name"], int(block["well_of_conn"][iconn]))
                value = float(block["cond"][iconn])
                if block["maw_upstream"][iconn]:
                    value -= float(block["dterm"][iconn])
                result[key] = result.get(key, 0.0) + weights[node] * value
        return result

    def measure_dfdh(self, entries, kk, blocks, nnodes) -> np.ndarray:
        """Return what a measure adds to the derivative with respect to head.

        The exchange follows the head in the cell twice over: through the head
        difference, which the package hcof already contains, and through the
        conductance, where the cell is the upstream side. Only the second is
        returned here.

        Returns
        -------
        ndarray
            Addition to the derivative of the measure with respect to head.
        """
        result = np.zeros(int(nnodes))
        for block in blocks:
            weights = self._weights(entries, kk, block)
            if not weights:
                continue
            for iconn in range(block["node"].shape[0]):
                node = int(block["node"][iconn])
                if (
                    node not in weights
                    or block["maw_upstream"][iconn]
                    or block["fixed"][iconn]
                ):
                    continue
                result[node] -= weights[node] * float(block["dterm"][iconn])
        return result

    def fill(self, rhs, blocks, dfds) -> np.ndarray:
        """Put the right-hand side of the well equations in place.

        The well equations are already among the flow equations, so only their
        right-hand side is formed here. It is the storage term from the later
        time step, less the measure's own derivative, as for the aquifer
        equations.

        Returns
        -------
        ndarray
            The right-hand side, with that of the well equations in place.
        """
        self.rows = {}
        for block in blocks:
            for iwell in range(block["row"].shape[0]):
                key = (block["name"], iwell)
                irow = int(block["row"][iwell])
                self.rows[key] = irow
                rhs[irow] = self.carry.get(key, 0.0) - dfds.get(key, 0.0)
        return rhs

    def sensitivities(self, lamb, head, blocks, entries, kk) -> dict:
        """Return the sensitivity of the measure to the terms of each package.

        A well solves its head against the rate it is given, or has a constant
        head and solves for nothing. Only one of the two is a term of
        the model in either case, and an inactive well exchanges nothing, so
        neither is. The two are reported separately rather than as one number
        whose meaning changes with the status of the well.

        The rate enters only the well's own equation, so the sensitivity to it
        is the adjoint state of that equation. If the head is constant instead,
        MODFLOW has replaced that equation with the head it is given, and the
        sensitivity to that head is the same adjoint state with its sign
        reversed.

        The conductance of a connection enters the equation of the cell and the
        equation of the well with opposite signs, and a measure of the exchange
        through that connection depends on it directly as well.

        Parameters
        ----------
        lamb : ndarray
            The solved adjoint state, with the aquifer part first, before the
            part belonging to the wells is separated.
        head : ndarray
            Simulated head for every node.
        blocks : list
            The well packages of this time step.
        entries : list
            Entries of the performance measure.
        kk : tuple
            Zero-based stress period and time step.

        Returns
        -------
        dict
            Package name mapped to the well numbers, the nodes the connections
            reach, the sensitivity to the rate of each well and to the head of
            each well with a constant head, and the sensitivity to the
            conductance of each connection.
        """
        result = {}
        for block in blocks:
            weights = self._weights(entries, kk, block)
            state = np.array([lamb[int(row)] for row in block["row"]], dtype=float)
            status = block["status"]
            rate = np.where(status > 0, state, 0.0)
            well_head = np.where(status < 0, -state, 0.0)
            cond = np.zeros(block["node"].shape[0])
            for iconn in range(block["node"].shape[0]):
                node = int(block["node"][iconn])
                iwell = int(block["well_of_conn"][iconn])
                # the head difference that drives the exchange through a unit
                # of conductance
                drop = float(block["head"][iwell]) - float(head[node])
                # a well with a constant head, or an inactive one, has no water
                # balance for the connection to enter, so only the cell responds
                well = state[iwell] if block["free"][iwell] else 0.0
                # a constant-head cell has no equation, and the
                # flow MODFLOW reports through its connection is zero
                if block["fixed"][iconn]:
                    aquifer, weight = 0.0, 0.0
                else:
                    aquifer, weight = lamb[node], weights.get(node, 0.0)
                # the conductance a user gives is scaled by the saturated
                # fraction of the screen before MODFLOW uses it
                cond[iconn] = float(block["sat"][iconn]) * (
                    (aquifer - well + weight) * drop
                )
            result[block["name"]] = {
                "well": np.arange(block["row"].shape[0]) + 1,
                "node": block["node"] + 1,
                "rate": rate,
                "head": well_head,
                "cond": cond,
            }
        return result

    def split(self, lamb, blocks, dt, nnodes, carry_back=True) -> np.ndarray:
        """Separate the well part of the solution and form its storage term.

        Parameters
        ----------
        lamb : ndarray
            The solved adjoint state, with the aquifer part first.
        blocks : list
            The well packages of this time step.
        dt : float
            Length of this time step.
        nnodes : int
            Number of aquifer cells.
        carry_back : bool
            False for a steady-state step, and for an instantaneous measure,
            where each time step is solved on its own.

        Returns
        -------
        ndarray
            The aquifer part of the adjoint state.
        """
        self.carry = {}
        if carry_back and dt > 0.0:
            for block in blocks:
                for key, irow in self.rows.items():
                    if key[0] != block["name"]:
                        continue
                    iwell = key[1]
                    # a steady-state well has no change in storage, and a well
                    # with a constant head, or an inactive one, has no water
                    # balance and no storage term, which MODFLOW marks by
                    # clipping the head it stores against
                    if block["iss"][iwell] != 0 or not block["stores"][iwell]:
                        continue
                    # MODFLOW releases the storage of the previous step into
                    # the right-hand side of this one, so the derivative of
                    # that side with respect to the previous head is negative,
                    # as it is for the aquifer
                    area = float(block["area"][iwell])
                    self.carry[key] = -area / dt * lamb[irow]
        return lamb[:nnodes]
