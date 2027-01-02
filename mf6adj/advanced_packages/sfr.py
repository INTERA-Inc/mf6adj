"""Streamflow routing (SFR) coupling for the adjoint solution.

A reach stage follows the flow through the reach, so it is a dependent variable
just as a lake stage is, and treating it as fixed omits how the stage responds
to a stress. The adjoint gains one equation per reach whose depth is solved, and
those equations contain the routing of water from reach to reach.

MODFLOW 6 sets a reach depth so that the Manning discharge equals the mean of
the flow entering and leaving the reach::

    qman(d) = (Q_in + Q_out) / 2,     Q_out = Q_in - leak

For a reach without a cross section the wetted perimeter is the reach width
with no depth dependence, so the discharge is a power of the depth::

    qman(d) = unitconv * width * d ** (5 / 3) * sqrt(slope) / roughness

and its derivative is that exponent times the discharge over the depth. A reach
with a cross section takes its discharge from the conveyance of the wetted
section instead, and that rating and its derivative are formed in
``sfr_cross_section``.
"""

import numpy as np
import scipy.sparse as sparse

from ..utils.utils_modflow import PackageReader
from .coupling import PackageCoupling
from .sfr_cross_section import mannings_section, wetted_perimeter
from .sfr_diversion import reach_coefficients

# The Manning discharge of a reach without a cross section is this power of the
# depth over the streambed, so its derivative is the exponent times the
# discharge over the depth.
MANNING_EXPONENT = 5.0 / 3.0

# MODFLOW 6 smooths the discharge to zero below this depth, and that smoothing
# is not reproduced here, so a shallower reach is treated as carrying no flow.
MIN_DEPTH = 1.0e-5


def _rating_discharge(width, depth, slope, rough, unitconv):
    """Return the Manning discharge of a reach without a cross section."""
    return unitconv * width * depth**MANNING_EXPONENT * np.sqrt(slope) / rough


def leakage_ratio(perimeter, dperimeter, cond, gwflow):
    """Return the leakage derivative in depth as a multiple of the conductance.

    The leakage is the conductance times the head difference across the
    streambed, and the conductance is the wetted perimeter times a factor the
    depth does not enter, so the leakage follows the depth as

        dleak / ddepth = cond * (1 + (dP / dd) / P * (stage - head))

    Only the term in parentheses is returned. It is multiplied later by the
    conductance MODFLOW reports, so a reach on an inactive cell, whose
    conductance is zero, has no leakage response. The head difference is taken
    from the leakage, which MODFLOW reports positive where a reach loses water.
    For a perched reach it is the stage less the streambed bottom, which is
    what MODFLOW uses in place of the head beneath the reach.
    """
    # a division by zero is avoided, but a negative wetted perimeter is kept:
    # MODFLOW still gives such a section a conductance, and the leakage
    # response keeps its direction
    head_difference = np.divide(
        gwflow, cond, out=np.zeros_like(cond), where=cond != 0.0
    )
    ratio = np.divide(
        dperimeter, perimeter, out=np.zeros_like(perimeter), where=perimeter != 0.0
    )
    return 1.0 + ratio * head_difference


def forward_terms(gwf, gwf_name: str, tag: str) -> dict:
    """Return the routing terms of a streamflow-routing package for one time step.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        The running MODFLOW 6 groundwater-flow model.
    gwf_name : str
        Name of the groundwater-flow model.
    tag : str
        Streamflow-routing package name from the GWF name file.

    Returns
    -------
    dict
        Depth, discharge, the derivative of discharge with respect to depth,
        the derivative of the leakage with respect to depth as a multiple of
        the conductance, and the reach network. ``reach_is_free`` marks a reach
        whose depth is solved, as opposed to one that is dry or has a specified
        stage, and ``reach_is_simple`` a reach with a specified stage that
        passes on what reaches it. ``reach_leak_cond`` is the conductance the
        leakage derivative is multiplied by, which for a perched reach is that
        of the streambed. ``reach_storage`` and ``reach_mover`` record whether
        the STORAGE option and the mover are used.
    """

    pkg = PackageReader(gwf, gwf_name, tag, "MANNING")
    value, input_value, optional = pkg.value, pkg.input_value, pkg.optional

    depth = value("DEPTH")
    nreach = depth.shape[0]
    # MODFLOW gives a reach with a specified stage (STATUS SIMPLE) a negative
    # status
    status = value("IBOUNDPAK")
    # set when the STORAGE option routes flow as a kinematic wave
    storage = np.atleast_1d(optional("ISTORAGE", 0, 1)).astype(int)
    # set when reaches exchange water through the mover
    mover = np.atleast_1d(optional("IMOVER", 0, 1)).astype(int)
    hcof = value("HCOF")
    dsflow = value("DSFLOW")
    width = value("WIDTH")
    slope = value("SLOPE")
    rough = input_value("MANNING", "ROUGH")
    unitconv = float(value("UNITCONV")[0])

    ncrosspts = optional("NCROSSPTS", 1, nreach)
    has_section = (ncrosspts > 1).astype(int)
    if has_section.max() > 0:
        iacross = value("IACROSS") - 1
        station = value("STATION")
        xsheight = value("XSHEIGHT")
        xsrough = value("XSROUGH")

    # the leakage of a reach follows its depth through the stage, and, where a
    # cross section sets the wetted perimeter, through the conductance as well
    hk = input_value("BEDK", "HK")
    length = value("LENGTH")
    bthick = value("BTHICK")
    gwflow = value("GWFLOW")
    perimeter = width.copy()
    dperimeter = np.zeros(nreach)

    discharge = np.zeros(nreach)
    ddischarge = np.zeros(nreach)
    for n in range(nreach):
        if depth[n] <= MIN_DEPTH:
            continue
        if has_section[n]:
            i0, i1 = int(iacross[n]), int(iacross[n + 1])
            perimeter[n], dperimeter[n] = wetted_perimeter(
                station[i0:i1], xsheight[i0:i1], depth[n]
            )
            discharge[n], ddischarge[n] = mannings_section(
                station[i0:i1],
                xsheight[i0:i1],
                xsrough[i0:i1],
                rough[n],
                unitconv,
                slope[n],
                depth[n],
            )
        else:
            discharge[n] = _rating_discharge(
                width[n], depth[n], slope[n], rough[n], unitconv
            )
            ddischarge[n] = MANNING_EXPONENT * discharge[n] / depth[n]

    cond = hk * length * perimeter / bthick
    dleak_ratio = leakage_ratio(perimeter, dperimeter, cond, gwflow)

    # A reach that gives up every drop it carries leaks its own inflow rather
    # than a head-dependent amount, which MODFLOW marks by leaving hcof at zero
    # while the reach still holds water. That leakage follows the reaches above
    # it rather than its own stage, and the reach equations follow them instead.
    # A reach with a specified stage that leaks all it receives is reported at
    # zero depth, so its depth is not used to recognize it.
    flow_limited = (
        (hcof == 0.0) & ((depth > MIN_DEPTH) | (status < 0)) & (dsflow <= 0.0)
    ).astype(int)

    # a reach that carries no water, whose leakage is limited by the flow it
    # carries, or whose stage is specified has no depth for the adjoint to
    # solve for
    is_free = ((depth > MIN_DEPTH) & (flow_limited == 0) & (status >= 0)).astype(int)

    # a reach with a specified stage passes on what reaches it less a leakage
    # that follows the head beneath it
    is_simple = ((status < 0) & (flow_limited == 0)).astype(int)

    # A reach above the water table leaks at a rate set by its stage over the
    # streambed bottom, which MODFLOW marks by leaving hcof at zero while the
    # reach still leaks. The conductance MODFLOW reports is then zero, but the
    # leakage still follows the depth, so the conductance of the streambed is
    # used for that reach instead.
    perched = ((is_free == 1) & (hcof == 0.0) & (gwflow != 0.0)).astype(int)
    leak_cond = np.where(perched == 1, cond, -hcof)

    # the reach network: idir is positive for a connection to an upstream reach
    ia = value("IA") - 1
    ja = value("JA") - 1
    idir = value("IDIR")
    ustrf = input_value("UPSTREAM_FRAC", "USTRF")

    # MODFLOW keeps the total of the shares its downstream reaches are given,
    # which leaves out both a diversion and an inactive reach, so it is read
    # rather than summed here
    ftotnd = value("FTOTND")

    ndiv = optional("NDIV", 0, nreach)
    idiv = optional("IDIV", 0, ja.shape[0])
    if ndiv.max() > 0:
        iadiv = value("IADIV") - 1
        divflow = input_value("DIVFLOW")
        divq = value("DIVQ")

    # what each diversion takes out of the flow a reach passes on, and what is
    # left for the reaches below it
    div_coefficient = np.zeros(ja.shape[0])
    outflow_factor = np.ones(nreach)
    undetermined = np.zeros(nreach, dtype=int)
    for n in range(nreach):
        taken_at = [
            icon
            for icon in range(ia[n], ia[n + 1])
            if idir[icon] <= 0 and idiv[icon] > 0
        ]
        if not taken_at or dsflow[n] <= 0.0:
            continue
        # the diversions are applied in the order of the connections, each
        # taking from what the one before it left
        positions = [int(iadiv[n] + idiv[icon] - 1) for icon in taken_at]
        coefficients, remaining, determined = reach_coefficients(
            float(dsflow[n]),
            [float(divflow[j]) for j in positions],
            [float(divq[j]) for j in positions],
        )
        for icon, coefficient in zip(taken_at, coefficients):
            div_coefficient[icon] = coefficient
        outflow_factor[n] = remaining
        undetermined[n] = 0 if determined else 1

    # The share of an upstream reach's outflow this reach receives. MODFLOW
    # pairs the two by looking down the upstream reach's own connections, and
    # the same pairing is made here so that a diversion is met on the
    # connection it is taken on.
    fraction = np.zeros(ja.shape[0])
    for n in range(nreach):
        for icon in range(ia[n], ia[n + 1]):
            if idir[icon] <= 0:
                continue
            iup = int(ja[icon])
            for jcon in range(ia[iup], ia[iup + 1]):
                if idir[jcon] > 0 or int(ja[jcon]) != n:
                    continue
                if idiv[jcon] > 0:
                    # this reach is fed by a diversion rather than by a share
                    fraction[icon] = div_coefficient[jcon]
                elif ftotnd[iup] > 0.0:
                    fraction[icon] = ustrf[n] / ftotnd[iup] * outflow_factor[iup]
                break

    return {
        "reach_ddischarge": ddischarge,
        "reach_depth": depth,
        "reach_dleak_ratio": dleak_ratio,
        "reach_discharge": discharge,
        "reach_fraction": fraction,
        "reach_has_section": has_section,
        "reach_flow_limited": flow_limited,
        "reach_ia": ia,
        "reach_idir": idir,
        "reach_is_free": is_free,
        "reach_is_simple": is_simple,
        "reach_ja": ja,
        "reach_leak_cond": leak_cond,
        "reach_ndiv": ndiv,
        "reach_storage": storage,
        "reach_mover": mover,
        "reach_undetermined_diversion": undetermined,
    }


class SfrCoupling(PackageCoupling):
    """The reach equations added to the adjoint.

    One coupling is made for each performance measure and used while the
    adjoint is solved backward through the time steps. A reach is taken to
    store nothing (the STORAGE option is warned about), so unlike a lake
    nothing is passed between time steps; the routing is solved within each
    step.
    """

    def __init__(self, logger=None):
        """Initialize the coupling.

        Parameters
        ----------
        logger : object, optional
            Logger used to report where a reach is only partly differentiated.
        """
        super().__init__(logger)
        self.columns = {}

    def reset_step(self) -> None:
        """Forget the previous time step's reach state."""
        self.columns = {}

    def _warn_once(self, pname: str, grp) -> None:
        """Warn where the response of a reach's routing is approximate.

        Each condition is reported on the first time step it occurs, rather than
        only if it occurs on the last time step, where the backward solution
        starts.
        """
        conditions = (
            (
                "reach_undetermined_diversion",
                "the flows at {reaches} leave the rule of a diversion open, "
                "because two rules divert the same amount there and respond "
                "differently. The diverted flow is taken from the forward run, "
                "so the whole of a change in the flow reaching the diversion "
                "is passed to the reaches below",
            ),
        )
        for flag, message in conditions:
            if (pname, flag) in self._warned or flag not in grp:
                continue
            marked = np.flatnonzero(np.asarray(grp[flag][:]) > 0)
            if marked.size == 0:
                continue
            self._warned.add((pname, flag))
            listed = ", ".join(str(int(n) + 1) for n in marked[:5])
            if marked.size > 5:
                listed += f", and {marked.size - 5} more"
            reaches = f"reach {listed}" if marked.size == 1 else f"reaches {listed}"
            self._warn(
                f"streamflow-routing package '{pname}': "
                + message.format(reaches=reaches)
                + ", so the sensitivity is approximate."
            )

    def _warn_options(self, pname: str, grp) -> None:
        """Warn once where water stored in or moved between reaches is taken
        from the forward run."""
        options = (
            (
                "reach_storage",
                "the STORAGE option routes flow as a kinematic wave, so in a "
                "transient step the reaches store water from one time step to "
                "the next. The adjoint treats the reaches as storing nothing, so "
                "the effect of a stress on later reach flows through that "
                "storage is omitted",
            ),
            (
                "reach_mover",
                "reaches exchange water through the mover. The water moved is "
                "taken from the forward run, and how it would follow the heads "
                "is omitted",
            ),
        )
        for flag, message in options:
            if (pname, flag) in self._warned or flag not in grp:
                continue
            if int(np.max(grp[flag][:])) != 1:
                continue
            self._warned.add((pname, flag))
            self._warn(
                f"streamflow-routing package '{pname}': {message}, so the "
                "sensitivity is approximate."
            )

    def blocks(self, sol_dataset, gwf_package_dict) -> list:
        """Return the reaches and the terms coupling them to the aquifer.

        Returns
        -------
        list
            The reach terms of each streamflow-routing package. A dry reach is
            left out.
        """
        found = []
        for ptype, pnames in gwf_package_dict.items():
            if ptype != "sfr6":
                continue
            for pname in pnames:
                if pname not in sol_dataset:
                    continue
                grp = sol_dataset[pname]
                if "reach_is_free" not in grp:
                    continue
                self._warn_options(pname, grp)
                free = grp["reach_is_free"][:] == 1
                if "reach_is_simple" in grp:
                    simple = grp["reach_is_simple"][:] == 1
                else:
                    simple = np.zeros(free.shape, dtype=bool)
                # a reach with a specified stage couples the aquifer to the
                # reaches below it even where no reach solves its own depth
                if not (free.any() or simple.any()):
                    continue

                self._warn_once(pname, grp)

                # a perched reach reports no conductance, so the one its leakage
                # follows the depth through is recorded beside it
                if "reach_leak_cond" in grp:
                    leak_cond = grp["reach_leak_cond"][:]
                else:
                    leak_cond = grp["bound"][:, 1]

                found.append(
                    {
                        "name": pname,
                        "node": grp["nodelist"][:] - 1,
                        "cond": grp["bound"][:, 1],
                        "hcof": grp["hcof"][:],
                        "ddischarge": grp["reach_ddischarge"][:],
                        "dleak": leak_cond * grp["reach_dleak_ratio"][:],
                        "flow_limited": grp["reach_flow_limited"][:] == 1,
                        "fraction": grp["reach_fraction"][:],
                        "free": free,
                        "ia": grp["reach_ia"][:],
                        "idir": grp["reach_idir"][:],
                        "ja": grp["reach_ja"][:],
                        "newton": bool(sol_dataset.attrs["is_newton"]),
                        "simple": simple,
                    }
                )
        return found

    def dfds(self, entries, kk, blocks) -> dict:
        """Return the derivative of the measure with respect to each reach depth.

        A flux measure on a reach sums the exchange at the cells it names, and
        that exchange depends on the reach stage as well as on the head.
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
            for ireach in range(block["node"].shape[0]):
                node = int(block["node"][ireach])
                if node not in weights:
                    continue
                if block["flow_limited"][ireach]:
                    # this reach leaks the whole flow it receives, so the
                    # measure follows the reaches above it
                    for kind, iup, share in self._upstream(block, ireach):
                        # a reach with a specified stage has no depth
                        if kind != "depth":
                            continue
                        ddepth, _ = self._outflow_derivatives(block, iup)
                        key = (block["name"], iup)
                        result[key] = (
                            result.get(key, 0.0) + weights[node] * share * ddepth
                        )
                    continue
                key = (block["name"], ireach)
                result[key] = result.get(key, 0.0) + weights[node] * float(
                    block["dleak"][ireach]
                )
        return result

    def _upstream(self, block, ireach, share=1.0):
        """Return the reaches above a reach whose state sets the flow entering it.

        The flow entering a reach follows the depth of each free reach above it,
        given as ("depth", reach, share), and the head beneath each reach with a
        specified stage above it, given as ("head", reach, share), where share is
        the part of that reach's outflow this reach receives. A reach with a
        specified stage passes on what reaches it, so the reaches above it are
        included too.
        """
        ia, ja, idir = block["ia"], block["ja"], block["idir"]

        def above(n, scale):
            return [
                (int(ja[icon]), scale * float(block["fraction"][icon]))
                for icon in range(ia[n], ia[n + 1])
                if idir[icon] > 0
            ]

        # the stream is followed upstream one reach at a time, so a long run of
        # reaches with a specified stage is followed to its end
        pending = above(ireach, share)[::-1]
        while pending:
            iup, fraction = pending.pop()
            if block["free"][iup]:
                yield "depth", iup, fraction
            elif block["simple"][iup]:
                yield "head", iup, fraction
                pending.extend(above(iup, fraction)[::-1])
            # a reach that already gave up its whole flow sends nothing on

    def _outflow_derivatives(self, block, iup):
        """Return how an upstream reach's outflow follows its depth and head.

        The flow leaving a reach is its Manning discharge less half of its
        leakage, so it follows the reach depth and the head beneath it.
        """
        ddepth = float(block["ddischarge"][iup]) - 0.5 * float(block["dleak"][iup])
        dhead = 0.5 * float(block["cond"][iup])
        return ddepth, dhead

    def measure_dfdh(self, entries, kk, blocks, nnodes):
        """Return what a measure on a flow-limited reach adds to df/dh.

        Such a reach leaks the whole flow it receives, so the measure follows
        the head beneath the reaches above it rather than the head beneath the
        reach itself.
        """
        extra = np.zeros(nnodes)
        for block in blocks:
            weights = {
                pfr.inode: pfr.weight
                for pfr in entries
                if pfr.kperkstp == kk and pfr.pm_type == block["name"]
            }
            if not weights:
                continue
            for ireach in range(block["node"].shape[0]):
                if not block["flow_limited"][ireach]:
                    continue
                node = int(block["node"][ireach])
                if node not in weights:
                    continue
                for kind, iup, share in self._upstream(block, ireach):
                    if kind == "depth":
                        _, dhead = self._outflow_derivatives(block, iup)
                    else:
                        dhead = -float(block["hcof"][iup])
                    extra[int(block["node"][iup])] += weights[node] * share * dhead
        return extra

    def augment(self, amat, rhs, blocks, dfds, nnodes):
        """Add the reach routing equations to the adjoint equations.

        Returns
        -------
        tuple
            The coefficients and the right-hand side of the adjoint equations
            with the reach equations added. Where the equation of each free
            reach sits is kept, so its solution can be taken off afterward.
        """
        self.columns = {}
        ireach = 0
        for block in blocks:
            for n in range(block["free"].shape[0]):
                if block["free"][n]:
                    self.columns[(block["name"], n)] = ireach
                    ireach += 1
        nreach = ireach

        drds = sparse.lil_matrix((int(nnodes), int(nreach)))
        drdh = sparse.lil_matrix((int(nreach), int(nnodes)))
        drdr = sparse.lil_matrix((int(nreach), int(nreach)))
        # a reach that leaks the whole flow it receives ties one aquifer cell to
        # another, so it changes the aquifer equations rather than adding a
        # reach equation
        dgwf = sparse.lil_matrix((int(nnodes), int(nnodes)))

        for block in blocks:
            # a reach that gives up all of the water it carries leaks its own
            # inflow, so the aquifer beneath it follows the reaches above
            for n in range(block["free"].shape[0]):
                if not block["flow_limited"][n]:
                    continue
                node = int(block["node"][n])
                for kind, iup, share in self._upstream(block, n):
                    if kind == "head":
                        # the outflow of a reach with a specified stage rises
                        # with the head beneath it as its leakage falls
                        dhead = -float(block["hcof"][iup])
                        dgwf[node, int(block["node"][iup])] += share * dhead
                        continue
                    ddepth, dhead = self._outflow_derivatives(block, iup)
                    upstream = (block["name"], iup)
                    if upstream in self.columns:
                        drds[node, self.columns[upstream]] += share * ddepth
                    dgwf[node, int(block["node"][iup])] += share * dhead

            for n in range(block["free"].shape[0]):
                key = (block["name"], n)
                if key not in self.columns:
                    continue
                icol = self.columns[key]
                node = int(block["node"][n])
                dleak = float(block["dleak"][n])

                # the aquifer sees the reach through its stage
                drds[node, icol] += dleak

                # under Newton MODFLOW's diagonal already includes the depth
                # response (sfr_fn), which the reach equation also contains, so it is
                # taken off
                if block["newton"]:
                    ddepth_dh = (
                        -0.5
                        * float(block["hcof"][n])
                        / (float(block["ddischarge"][n]) + 0.5 * dleak)
                    )
                    dgwf[node, node] -= dleak * ddepth_dh

                # the reach equation: the Manning discharge against the mean of
                # the flow in and out, so half of the leakage appears here
                drdr[icol, icol] += float(block["ddischarge"][n]) + 0.5 * dleak
                drdh[icol, node] += 0.5 * float(block["hcof"][n])

                # what this reach receives from the reaches above it
                for kind, iup, share in self._upstream(block, n):
                    upnode = int(block["node"][iup])
                    if kind == "head":
                        drdh[icol, upnode] += share * float(block["hcof"][iup])
                        continue
                    jcol = self.columns[(block["name"], iup)]
                    drdr[icol, jcol] -= share * float(block["ddischarge"][iup])
                    drdr[icol, jcol] += 0.5 * share * float(block["dleak"][iup])
                    # the flow leaving the upstream reach carries half of its
                    # leakage, so the head beneath it acts on this reach in the
                    # same direction as the head beneath this reach
                    drdh[icol, upnode] += 0.5 * share * float(block["hcof"][iup])

        # the adjoint equations are the flow equations transposed, so the reach
        # equations are transposed too
        bordered = sparse.bmat(
            [
                [amat + dgwf.transpose().tocsr(), drdh.transpose()],
                [drds.transpose(), drdr.transpose()],
            ],
            format="csr",
        )

        rhs_reach = np.zeros(nreach)
        for key, icol in self.columns.items():
            rhs_reach[icol] = -dfds.get(key, 0.0)
        return bordered, np.concatenate((rhs, rhs_reach))

    def split(self, lamb, nnodes):
        """Take the reach depths off the solution.

        A reach is taken to store nothing, so nothing is passed to the previous
        step.
        """
        return lamb[:nnodes]
