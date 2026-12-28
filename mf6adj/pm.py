import logging
import pathlib as pl
import types
from datetime import datetime
from typing import Any, List, Optional, Union

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import (
    LinearOperator,
    bicgstab,
    cg,
    gmres,
    lgmres,
    lsqr,
    spilu,
    spsolve,
    svds,
)

from .advanced_packages import LakeCoupling, MawCoupling, SfrCoupling
from .advanced_packages import lake as lake_terms
from .packages import head_dependent, hfb, npf, recharge, uzf, well
from .packages.head_dependent import (
    DRAIN_CORNER_TOL,
    drain_depth_hcof,
    drop_corner_entries,
)
from .utils.utils import SolverCallback
from .utils.utils_conditioning import (
    LOOSE_RESIDUAL,
    describe,
    diagonal_report,
    dry_cells,
    flagged_nodes,
    solve_residual,
)
from .utils.utils_fileio import _write_group_to_hdf
from .utils.utils_logger import _LoggerUtil
from .utils.utils_modflow import (
    assemble_matrix,
    get_mf6_bound_dict,
)

PathLike = Union[str, pl.Path]

# rows to a block of the block Jacobi preconditioner. Measured over the CONUS
# models, a block of this size solves in two thirds the time one of 5,000
# does, and one of 40,000 does not converge at all on the model whose full
# factorization is singular: a block that grows toward the whole matrix
# carries the same failure into the preconditioner
BLOCK_SIZE = 20000

# rows to a block above which the preconditioner is reported. A block of
# 40,000 did not converge on the CONUS model whose full factorization is
# singular, a block growing toward the whole matrix carrying that failure
# into the preconditioner
BLOCK_SIZE_LIMIT = 40000


# the fill the factorization is allowed, and what it is multiplied by on each
# attempt when SuperLU runs out of it, so the default tries 10, 30, and 60
FILL_FACTOR = 10
FILL_MULTIPLIERS = (1, 3, 6)

# a solve whose residual is this many times its right-hand side has not solved
# anything, whatever the solver reported
DIVERGED_RESIDUAL = 1.0


class AdjointSolveError(Exception):
    """An adjoint solve that returned values which are not numbers."""

    def __init__(self, message: str, kper: int, kstp: int):
        super().__init__(message)
        self.kper = kper
        self.kstp = kstp


class PerfMeasRecord:
    """Single record from a performance-measure block.

    Parameters
    ----------
    kper : int
        Zero-based stress period.
    kstp : int
        Zero-based time step.
    inode : int
        Zero-based node number.
    pm_type : str
        Either ``head`` or a boundary package name from the GWF name file.
    pm_form : str
        Either ``direct`` or ``residual``.
    weight : float
        Weight value.
    obsval : float
        Observed counterpart; used only for ``residual`` form.
    k : int, optional
        Zero-based layer index for structured-grid reporting.
    i : int, optional
        Zero-based row index for structured-grid reporting.
    j : int, optional
        Zero-based column index for structured-grid reporting.
    """

    def __init__(
        self,
        kper: int,
        kstp: int,
        inode: int,
        pm_type: str,
        pm_form: str,
        weight: float,
        obsval: float,
        k: Optional[int] = None,
        i: Optional[int] = None,
        j: Optional[int] = None,
    ):
        """Initialize a performance-measure record.

        Parameters
        ----------
        kper : int
            Zero-based stress period.
        kstp : int
            Zero-based time step.
        inode : int
            Zero-based node number.
        pm_type : str
            Performance-measure type.
        pm_form : str
            Performance-measure form.
        weight : float
            Weight value.
        obsval : float
            Observed value used for residual measures.
        k : int, optional
            Zero-based layer index for structured-grid reporting.
        i : int, optional
            Zero-based row index for structured-grid reporting.
        j : int, optional
            Zero-based column index for structured-grid reporting.
        """
        self._kper = int(kper)
        self._kstp = int(kstp)
        self.kperkstp = (self._kper, self._kstp)
        if isinstance(inode, np.int64):
            inode = int(inode)
        elif isinstance(inode, np.ndarray):
            inode = int(inode[0])
        self.inode = int(inode)
        self._k = None
        if k is not None:
            self._k = int(k)
        self._i = None
        if i is not None:
            self._i = int(i)
        self._j = None
        if j is not None:
            self._j = int(j)
        self.weight = float(weight)
        self.obsval = float(obsval)
        self.pm_type = pm_type.lower().strip()

        self.pm_form = pm_form.lower().strip()
        if self.pm_form not in ["direct", "residual", "instantaneous"]:
            raise Exception(
                "PerfMeasRecord.pm_form must be 'direct', 'residual', or "
                + f"'instantaneous', not '{self.pm_form}'"
            )

    def __repr__(self) -> str:
        """Return a compact string representation of the record.

        Returns
        -------
        str
            Summary string containing time-step, node, type, and form fields.
        """
        s = (
            f"kperkstp:{self.kperkstp}, inode:{self.inode}, "
            + f"k:{self._k}, type:{self.pm_type}, form:{self.pm_form}"
        )
        if self._i is not None:
            s += f", i:{self._i}"
        if self._j is not None:
            s += f", j:{self._j}"
        return s


class PerfMeas:
    """Performance-measure container and adjoint-solve helper.

    Parameters
    ----------
    pm_name : str
        Name of the performance measure.
    pm_entries : list[PerfMeasRecord]
        Performance-measure entries.
    logging_level : str or int, optional
        Logging level.
    logger : logging.Logger, optional
        Logger instance. If omitted, a new logger is created.
    """

    def __init__(
        self,
        pm_name: str,
        pm_entries: List[PerfMeasRecord],
        logging_level: Union[int, str] = "INFO",
        logger: Optional[_LoggerUtil] = None,
    ):
        """Initialize a performance-measure container.

        Parameters
        ----------
        pm_name : str
            Name of the performance measure.
        pm_entries : list[PerfMeasRecord]
            Performance-measure entries.
        logging_level : int or str, optional
            Logging level to use when creating a new logger.
        logger : logging.Logger, optional
            Existing logger utility. If omitted, a new logger is created.
        """
        self._name = pm_name.lower().strip()
        self._entries = pm_entries
        self._lake = None
        self._sfr = None

        if logger is None:
            logger_name = f"{self.__class__.__name__}-{self.name}"
            logger_filename = f"{self.name}.log"
            self.logger = _LoggerUtil(
                logger_name,
                logging_level,
                logger_filename,
            )
        else:
            self.new_logger = False
            self.logger = logger

    @property
    def name(self) -> str:
        """Return the performance measure name.

        Returns
        -------
        str
            Performance-measure name.
        """
        return str(self._name)

    def _performance_measure_forward(
        self, head_dict, sp_package_dict, dt_dict=None
    ) -> float:
        """Calculate the forward value of the performance measure.

        This helper is used during perturbation testing to evaluate the
        forward-response value associated with the configured entries.

        Parameters
        ----------
        head_dict : dict
            Mapping from ``(kper, kstp)`` tuples to simulated head arrays.
        sp_package_dict : dict
            Nested mapping of stress-package results produced by
            :meth:`Mf6Adj.solve_forward_model` when ``pert_save=True``.
        dt_dict : dict, optional
            Mapping from ``(kper, kstp)`` tuples to time step lengths. Required
            for an instantaneous measure.

        Returns
        -------
        float
            Scalar forward value for the performance measure. Direct measures
            are accumulated linearly, residual measures are accumulated as
            weighted squared residuals, and instantaneous measures are the
            time-weighted mean of the per-time-step values.
        """
        is_instantaneous = self._entries[0].pm_form == "instantaneous"
        if is_instantaneous and dt_dict is None:
            raise Exception(
                "dt_dict is required to evaluate the instantaneous performance "
                + f"measure {self.name}"
            )

        # accumulate by time step so an instantaneous measure can be averaged
        # over time below. Every time step with an entry is represented, which
        # matches the time steps the adjoint solution accumulates.
        per_step = {pfr.kperkstp: 0.0 for pfr in self._entries}
        for pfr in self._entries:
            if pfr.pm_type == "head":
                if pfr.pm_form in ("direct", "instantaneous"):
                    per_step[pfr.kperkstp] += (
                        pfr.weight * head_dict[pfr.kperkstp][pfr.inode]
                    )
                elif pfr.pm_form == "residual":
                    per_step[pfr.kperkstp] += (
                        pfr.weight * (head_dict[pfr.kperkstp][pfr.inode] - pfr.obsval)
                    ) ** 2
                else:
                    raise Exception("something is wrong")
            else:
                for gwf_ptype, bnd_d in sp_package_dict.items():
                    for kk, kk_list in bnd_d.items():
                        if kk == pfr.kperkstp:
                            for kk_d in kk_list:
                                if (
                                    kk_d["node"] == pfr.inode + 1
                                    and kk_d["packagename"] == pfr.pm_type
                                ):
                                    if pfr.pm_form in ("direct", "instantaneous"):
                                        per_step[kk] += pfr.weight * kk_d["simval"]
                                    elif pfr.pm_form == "residual":
                                        per_step[kk] += (
                                            pfr.weight * (kk_d["simval"] - pfr.obsval)
                                        ) ** 2

        if not is_instantaneous:
            return float(sum(per_step.values()))

        # An instantaneous measure is the time-weighted mean of the per-step
        # values, so the result does not depend on the time discretization.
        # This matches the composite the adjoint solution reports.
        wsum = sum(dt_dict[kk] for kk in per_step)
        if wsum <= 0.0:
            return 0.0
        return float(sum(dt_dict[kk] * val for kk, val in per_step.items()) / wsum)

    def _setup_block_jacobi_preconditioner(self, amat, block_size=BLOCK_SIZE):
        """Setup a block Jacobi preconditioner

        Parameters
        ----------
        amat : scipy.sparse.spmatrix
            Sparse matrix for which to create the block Jacobi preconditioner.
        block_size : int
            Size of the blocks for the block Jacobi preconditioner. A matrix
            with fewer rows than this is one block.

        Returns
        -------
        scipy.sparse.linalg.LinearOperator
            Linear operator representing the block Jacobi preconditioner.

        """
        n = amat.shape[0]
        block_size = min(int(block_size), n)
        if block_size > BLOCK_SIZE_LIMIT:
            self.logger.logger.warning(
                f"the block Jacobi preconditioner holds {block_size:,} rows to "
                + f"a block, above the {BLOCK_SIZE_LIMIT:,} a block was "
                + "measured to solve at. A block growing toward the whole "
                + "matrix carries the failure of the whole factorization into "
                + "the preconditioner, and a solve that does not converge is "
                + "what that looks like."
            )
        self.logger.logger.debug(
            f"Setup block Jacobi preconditioner with {block_size:,} block size "
            + f"for matrix with {n:,} rows"
        )

        # 1. Compute RCM permutation and reorder matrix
        # This clusters non-zeros to make the diagonal blocks more "meaningful"
        perm = reverse_cuthill_mckee(amat)
        inv_perm = np.argsort(perm)  # Used to "undo" the permutation after solving
        amat_rcm = amat[perm, :][:, perm].tocsc()

        # 2. Define block boundaries
        block_indices = []
        for i in range(0, n, block_size):
            end = min(i + block_size, n)
            block_indices.append((i, end))

        self.logger.logger.debug(
            "Number of blocks for block Jacobi preconditioner: "
            + f"{len(block_indices):,}"
        )

        # 3. Pre-factorize diagonal blocks using SPILU
        ilu_solvers = []
        for start, end in block_indices:
            block = amat_rcm[start:end, start:end]
            # spilu requires CSC format and usually benefits
            # from fill_factor adjustments
            try:
                ilu_solvers.append(spilu(block, fill_factor=10.0))
            except RuntimeError:
                # Fallback if a block is singular or problematic
                self.logger.logger.debug(
                    f"Warning: Block {start}:{end} is singular, using simpler solve."
                )
                ilu_solvers.append(None)

        # 4. Define M^-1 * v
        def block_jacobi_solve(v):
            # Reorder input vector to RCM space
            v_rcm = v[perm]
            res_rcm = np.zeros_like(v_rcm)

            for i, (start, end) in enumerate(block_indices):
                if ilu_solvers[i] is not None:
                    res_rcm[start:end] = ilu_solvers[i].solve(v_rcm[start:end])
                else:
                    # Basic identity fallback for failed blocks
                    res_rcm[start:end] = v_rcm[start:end]

            # Return to original ordering
            return res_rcm[inv_perm]

        return LinearOperator((n, n), matvec=block_jacobi_solve)

    def _setup_point_jacobi_preconditioner(self, amat):
        """Setup the point Jacobi preconditioner

        Parameters
        ----------
        amat : scipy.sparse.spmatrix
            Sparse matrix for which to create the Jacobi preconditioner.

        Returns
        -------
        scipy.sparse.linalg.LinearOperator
            Linear operator representing the Jacobi preconditioner.

        """
        self.logger.logger.debug("Setup Jacobi preconditioner")
        d = amat.diagonal()
        d_inv = 1.0 / d

        def point_jacobi_solve(v):
            return d_inv * v

        return LinearOperator(
            amat.shape,
            matvec=point_jacobi_solve,
        )

    def _setup_jacobi_preconditioner(
        self,
        amat,
        jacobi_type="point",
        precon_kwargs=None,
    ):
        """Setup a Jacobi preconditioner

        Parameters
        ----------
        amat : scipy.sparse.spmatrix
            Sparse matrix for which to create the Jacobi preconditioner.
        jacobi_type : str, optional
            Type of Jacobi preconditioner to use. Supported values are "point"
            and "block".
        precon_kwargs : dict, optional
            Keyword arguments passed to the Jacobi preconditioner setup method.

        Returns
        -------
        scipy.sparse.linalg.LinearOperator
            Linear operator representing the Jacobi preconditioner.

        """
        if jacobi_type == "point":
            return self._setup_point_jacobi_preconditioner(amat)
        elif jacobi_type == "block":
            block_size = (precon_kwargs or {}).get("block_size")
            precon_kwargs = (
                {"block_size": int(block_size)} if block_size is not None else {}
            )
            return self._setup_block_jacobi_preconditioner(
                amat,
                **precon_kwargs,
            )

    def solve_adjoint(
        self,
        hdf5_forward_solution_fname: PathLike,
        hdf5_adjoint_solution_fname: Optional[PathLike] = None,
        csv_summary: bool = False,
        linear_solver=None,
        linear_solver_kwargs: Optional[dict] = None,
        use_precon: bool = True,
        jacobi_preconditioner: Optional[str] = None,
        precon_kwargs: Optional[dict] = None,
        singular_test: bool = False,
        tikhonov: float = 0.0,
        dvclose: Optional[float] = 1e-6,
        rclose: Optional[float] = 1e-3,
        dvscale: bool = False,
        scale_system: bool = False,
        stop_on_diverged: bool = False,
        drain_corner_tol: float = DRAIN_CORNER_TOL,
    ) -> pd.DataFrame:
        """Solve for the adjoint state for the performance measure.

        This method writes an adjoint-solution HDF5 file and, when requested,
        writes a CSV summary file.

        Parameters
        ----------
        hdf5_forward_solution_fname : PathLike
            HDF5 file created by :meth:`Mf6Adj.solve_forward_model` containing the
            forward-solution
            information needed for the adjoint solve.
        hdf5_adjoint_solution_fname : PathLike, optional
            HDF5 file to write the adjoint solution. If omitted, a default
            name based on the performance-measure name is used. If the target
            file already exists, it is removed before writing.
        csv_summary : bool, optional
            Write a CSV summary of the sensitivity information beside the
            adjoint HDF5 output file.
        linear_solver : str or callable, optional
            Sparse linear solver to use. Supported string values are
            ``"direct"``, ``"bicgstab"``, ``"cg"``, ``"gmres"``,
            ``"lgmres"``, and ``"lsqr"``.
        linear_solver_kwargs : dict, optional
            Keyword arguments passed to the configured linear solver callable.
        use_precon : bool, optional
            Use a preconditioner with the iterative linear solver.
        jacobi_preconditioner : str, optional
            Use a Jacobi preconditioner with the iterative linear solver. If
            ``None``, the ILU preconditioner is used. Supported string values
            are ``"point"`` and ``"block"``.
        precon_kwargs : dict, optional
            Keyword arguments passed to the preconditioner setup. For the default
            ILU preconditioner, these are passed to ``spilu``. When
            ``jacobi_preconditioner="block"``, the ``block_size`` key sets the
            block size.
        singular_test : bool, optional
            Test for a singular matrix and apply Tikhonov regularization when
            needed.
        tikhonov : float, optional
            Tikhonov regularization value.
        dvclose : float, optional
            Custom convergence criterion based on the maximum absolute change
            between consecutive iterates.
        rclose : float, optional
            Custom convergence criterion based on the maximum absolute residual.
        dvscale : bool, optional
            Scale lambda and the right-hand side to improve iterative solver
            convergence for large lambda values.
        scale_system : bool, optional
            Scale the system by the square root of its diagonal on both sides
            before solving, and scale the solution back. Default is False. It
            cuts the iterations on some models and lets the
            factorization of others succeed where it would otherwise
            run out of fill, which can give a worse preconditioner
            than the fallback it replaces. Rows
            with no diagonal leave the system unscaled.
        stop_on_diverged : bool, optional
            Stop the run when a solve leaves a residual larger than its
            right-hand side, rather than reporting it and going on. Default is
            False.
        drain_corner_tol : float, optional
            Head above a drain elevation below which the entry is treated as
            sitting on the corner of the drain flow function and dropped from
            the performance-measure derivative. A value of zero disables the
            check.

        Returns
        -------
        DataFrame
            Summary of composite sensitivity information.
        """
        supported_iterative_solvers = (
            "bicgstab",
            "cg",
            "gmres",
            "lgmres",
            "lsqr",
        )
        supported_jacobi_preconditioners = (
            "point",
            "block",
        )
        if jacobi_preconditioner is not None:
            if jacobi_preconditioner not in supported_jacobi_preconditioners:
                raise Exception(
                    (
                        "Invalid 'jacobi_preconditioner' value: "
                        + f"{jacobi_preconditioner!r}. "
                        + "Supported values are None, "
                        + ", ".join(f"'{s}'" for s in supported_jacobi_preconditioners)
                    )
                )
            else:
                self.logger.logger.info(
                    f"Using '{jacobi_preconditioner}' Jacobi preconditioner"
                )
                use_precon = True
        linear_solver_kwargs = (
            {} if linear_solver_kwargs is None else dict(linear_solver_kwargs)
        )
        precon_kwargs = {} if precon_kwargs is None else dict(precon_kwargs)

        adj_start = datetime.now()
        self.logger.logger.info(f"Starting solve_adjoint at {adj_start}")
        hdf5_forward_solution_fname = pl.Path(hdf5_forward_solution_fname)
        try:
            hdf = h5py.File(hdf5_forward_solution_fname, "r")
        except Exception as e:
            raise Exception(
                (
                    f"error opening hdf5 file '{hdf5_forward_solution_fname}' "
                    + f"for PerfMeas {self._name}: {e!s}"
                )
            )
        if hdf5_adjoint_solution_fname is None:
            hdf5_adjoint_solution_fname = hdf5_forward_solution_fname.parent / (
                f"adjoint_solution_{self._name}_"
                + f"{hdf5_forward_solution_fname.name}"
            )
        else:
            hdf5_adjoint_solution_fname = pl.Path(hdf5_adjoint_solution_fname)

        if hdf5_adjoint_solution_fname.exists():
            self.logger.logger.warning(
                (
                    "Removing existing adjoint solution "
                    + f"file '{hdf5_adjoint_solution_fname}'"
                )
            )
            hdf5_adjoint_solution_fname.unlink()

        adf = h5py.File(hdf5_adjoint_solution_fname, "w")

        keys = list(hdf.keys())
        gwf_package_dict = dict(hdf["gwf_info"].attrs.items())

        sol_keys = [k for k in keys if k.startswith("solution")]
        sol_keys.sort()
        if len(sol_keys) == 0:
            raise Exception("no 'solution' keys found")
        kperkstp = [
            (kper, kstp) for kper, kstp in zip(hdf["aux"]["kper"], hdf["aux"]["kstp"])
        ]
        if len(kperkstp) != len(sol_keys):
            raise Exception(
                (
                    f"number of solution datasets ({len(sol_keys)}) != number "
                    + f"of kper,kstp entries ({len(kperkstp)})"
                )
            )
        kk_sol_map = {}
        for kk in kperkstp:
            sol = None
            for s in sol_keys:
                skper, skstp = hdf[s].attrs["kper"], hdf[s].attrs["kstp"]
                # print(skper, skstp)
                if skper == kk[0] and skstp == kk[1]:
                    sol = s
                    break
            if sol is None:
                raise Exception(f"no solution dataset found for kper,kstp:{kk!s}")
            kk_sol_map[kk] = sol

        nnodes = hdf["gwf_info"]["nnodes"][:]
        nodeuser = hdf["gwf_info"]["nodeuser"][:]
        nodereduced = hdf["gwf_info"]["nodereduced"][:]
        if len(nodeuser) == 1:
            nodeuser = np.arange(nnodes[0], dtype=int)
        if len(nodereduced) == 1:
            nodereduced = None
        lamb = np.zeros(nnodes)

        grid_shape = None
        if "nrow" in hdf["gwf_info"].keys():
            grid_shape = (
                int(hdf["gwf_info"]["nlay"][0]),
                int(hdf["gwf_info"]["nrow"][0]),
                int(hdf["gwf_info"]["ncol"][0]),
            )
            self.logger.logger.info(f"Structured grid found, shape: {grid_shape}")

        # a disv grid names a cell by its layer and the cell within it, which
        # is the shape a report of one is written against. It is not the shape
        # the solution is written against, which stays the grid's own
        cell_shape = grid_shape
        if grid_shape is None and "ncpl" in hdf["gwf_info"].keys():
            cell_shape = (
                int(hdf["gwf_info"]["nlay"][0]),
                int(hdf["gwf_info"]["ncpl"][0]),
            )

        ia = hdf["gwf_info"]["ia"][:]
        ja = hdf["gwf_info"]["ja"][:]
        # the sparsity that locates the entries of the assembled matrix;
        # written by solve_forward_model, and an older forward file has only
        # the grid's, which is the same until a package adds its own equations
        if "sln_ia" in hdf["gwf_info"]:
            sln_ia = hdf["gwf_info"]["sln_ia"][:]
            sln_ja = hdf["gwf_info"]["sln_ja"][:]
        else:
            sln_ia, sln_ja = ia, ja
        ihc = hdf["gwf_info"]["ihc"][:]
        jas = hdf["gwf_info"]["jas"][:]
        cl1 = hdf["gwf_info"]["cl1"][:]
        cl2 = hdf["gwf_info"]["cl2"][:]
        hwva = hdf["gwf_info"]["hwva"][:]
        top = hdf["gwf_info"]["top"][:]
        bot = hdf["gwf_info"]["bot"][:]
        icelltype = hdf["gwf_info"]["icelltype"][:]
        area = hdf["gwf_info"]["area"][:]
        ihighcellsat = hdf["gwf_info"]["ihighcellsat"][0]

        comp_k33_sens = np.zeros(nnodes)
        comp_k_sens = np.zeros(nnodes)
        comp_ss_sens = None
        comp_sy_sens = None

        has_sto = hdf[sol_keys[0]].attrs["has_sto"]
        # written by solve_forward_model; a forward file from before the
        # barrier was carried has neither the flag nor the array
        has_hfb = bool(hdf[sol_keys[0]].attrs.get("has_hfb", False))
        if has_sto:
            comp_ss_sens = np.zeros(nnodes)
            comp_sy_sens = np.zeros(nnodes)

        # An "instantaneous" measure looks at each time step on its own and
        # ignores how later time steps would otherwise feed back into earlier
        # ones. The result is the sensitivity at each time step by itself. All
        # entries in a measure share the same form, so one flag covers the
        # whole measure.
        is_instantaneous = self._entries[0].pm_form == "instantaneous"
        # running total of the time-step weights, used below to average the
        # result of an instantaneous measure
        wsum = 0.0

        comp_welq_sens = np.zeros(nnodes)
        comp_rch_sens = np.zeros((nnodes))
        # a well rate is given per well and a connection conductance per
        # connection, so neither maps onto the grid the way a boundary does
        comp_maw_results = {}
        # a barrier is given per barrier, and sits on a connection rather than
        # in a cell, so it does not map onto the grid either
        comp_hfb_sens = None

        # A lake stage is a dependent variable, so the system is bordered with
        # the lake water balance. nnodes is a one-element array, so keep a
        # scalar for slicing the bordered solution.
        nnode = int(np.asarray(nnodes).ravel()[0])

        # A package that adds its own equations to the solution puts them after
        # the aquifer rows. They are already in the matrix; what the adjoint
        # supplies is their right-hand side, which it does only for the
        # packages that have a coupling here.
        nsln = len(sln_ia) - 1
        if nsln < nnode:
            # the solution holds one equation per cell and one for every
            # equation a package adds, so it is never short of the grid. A
            # solution larger than the grid is a package that added equations,
            # and which rows those are is checked at each time step.
            raise Exception(
                f"the matrix MODFLOW assembled has {nsln} equations, fewer "
                + f"than the {nnode} of the flow grid, so the sparsity in "
                + f"forward solution file '{hdf5_forward_solution_fname}' does "
                + "not belong to that grid."
            )
        self._lake = LakeCoupling(logger=self.logger.logger)
        self._maw = MawCoupling(logger=self.logger.logger)
        self._sfr = SfrCoupling(logger=self.logger.logger)

        bnd_dict = get_mf6_bound_dict()
        comp_bnd_results = {}
        # a reduced well rate is reported once per package, not once per step
        warned_flow_reduce = set()
        warned_drain_depth = set()
        warned_uzf = set()
        for ptype, pnames in gwf_package_dict.items():
            if ptype in bnd_dict:
                for pname in pnames:
                    for idx, aname in bnd_dict[ptype].items():
                        comp_bnd_results[pname + "_" + aname] = np.zeros(nnodes)
        for pname in gwf_package_dict.get("uzf6", []):
            for aname in uzf.PARAMETERS:
                comp_bnd_results[pname + "_" + aname] = np.zeros(nnodes)

        # length of the step already solved, which is the one being carried back
        dt_next = None
        # whether that step is transient, since its storage term is what holds
        # this step's head
        iss_next = None
        for itime, kk in enumerate(kperkstp[::-1]):
            # For an instantaneous measure, a time step with no observation
            # adds nothing, so skip it. The average below then uses only the
            # time steps that have an observation. Direct and residual measures
            # pass information from one time step to the next, so every step
            # must be solved and none are skipped.
            if is_instantaneous and not self.__pm_available(kk):
                continue

            data = {}
            kper_start = datetime.now()
            msg = (
                "Starting adjoint solve for PerfMeas: "
                + f"{self._name} (kper, kstp) ({int(kk[0] + 1)}, {int(kk[1] + 1)})"
            )
            self.logger.logger.info(msg)
            # if itime == 0:
            #     print(f"starting adjoint solve for PerfMeas: {self._name}")

            sol_key = kk_sol_map[kk]
            if sol_key in adf:
                raise Exception(
                    f"solution key '{sol_key}' already in adjoint hdf5 file"
                )

            is_newton = hdf[sol_key].attrs["is_newton"]

            start = datetime.now()
            self.logger.logger.debug("Forming rhs")

            self.logger.logger.debug("Calculate dfdh")
            dfdh = self.__dfdh(kk, hdf[sol_key], tol=drain_corner_tol)

            self.logger.logger.debug(
                "Calculating dfdh took: "
                + f"{(datetime.now() - start).total_seconds()} seconds"
            )

            data["dfdh"] = dfdh
            iss = hdf[sol_key]["iss"][0]

            # Weight for this time step, used when combining the per-step
            # results below. This does not change the old behavior: for direct
            # and residual measures w is 1.0, so "value * w" is exactly the same
            # as "value" and the divide by wsum at the end is skipped. Only an
            # instantaneous measure uses a real weight (the length of the time
            # step, dt) so its result can be averaged over time.
            dt = float(hdf[sol_key].attrs["dt"])
            dt_carry = dt if dt_next is None else dt_next
            dt_next = dt
            carries = iss_next == 0 and not is_instantaneous
            iss_next = iss
            w = dt if is_instantaneous else 1.0
            wsum += w

            if carries:
                # drhsdh is the storage term that links this time step to the
                # next. It is in the next step's equation, so it is carried
                # whenever that step is transient, including into a
                # steady-state step it starts from. Multiplying it by the later
                # step's result (lamb) carries that result backward in time
                # into this step.
                drhsdh = hdf[sol_key]["drhsdh"][:]
                data["drhsdh"] = drhsdh
                # drhsdh already holds this step's saturation, which is the
                # one the next step sees as old, but it is formed over this
                # step's length. The coefficient with which the next step's
                # equation holds this head is over that step's length, and the
                # term goes as one over it, so carry it across.
                rhs = (drhsdh * (dt / dt_carry) * lamb) - dfdh
            else:
                # The last time step, a step followed by a steady-state one,
                # which has no storage term, or an instantaneous measure. None
                # carries anything from the later time step.
                rhs = -dfdh

            self.logger.logger.debug(
                "Formulating rhs took: "
                + f"{(datetime.now() - start).total_seconds()} seconds"
            )

            start = datetime.now()

            self.logger.logger.debug("Taking transpose of amat")
            amat = hdf[sol_key]["amat"][:]
            head = hdf[sol_key]["head"][:]
            residual = hdf[sol_key]["residual"][:]
            amat = assemble_matrix(amat, sln_ia, sln_ja)
            amat = amat.transpose().tocsr()

            # A multi-aquifer well head is solved with the flow equations, so
            # the well's own equation is already a row of amat and only its
            # right-hand side is formed here. The rows sit after the aquifer's,
            # and the lake and reach rows border whatever they leave.
            chd_nodelist = []
            if "chd6" in gwf_package_dict:
                for pname in gwf_package_dict["chd6"]:
                    # a package with no entries at this step has no group
                    if pname not in hdf[sol_key]:
                        continue
                    nodelist = list(hdf[sol_key][pname]["nodelist"][:] - 1)
                    chd_nodelist.extend(nodelist)
            chd_nodelist = np.array(chd_nodelist, dtype=int)

            # correct the diagonal to the head derivative of lake and UZF
            # exchanges, which the assembled flow equations do not contain
            head_diagonal = head_dependent.matrix_head_terms(
                hdf[sol_key], gwf_package_dict, amat.shape[0], chd_nodelist
            )
            if head_diagonal.any():
                amat = (amat + sparse.diags(head_diagonal)).tocsr()

            maw_blocks = self._maw.blocks(
                hdf[sol_key], gwf_package_dict, is_newton, chd_nodelist
            )
            rhs = np.concatenate((rhs, np.zeros(nsln - nnode)))
            unclaimed = set(range(nnode, nsln)) - self._maw.claimed_rows(maw_blocks)
            if unclaimed:
                raise Exception(
                    "the matrix MODFLOW assembled has "
                    + f"{len(unclaimed)} equations beyond the {nnode} of the "
                    + "flow grid that no package accounts for. The adjoint "
                    + "does not form the terms for those equations."
                )
            if not maw_blocks:
                self._maw.reset_step()
            else:
                # a measure of the exchange follows the head in the cell
                # through the conductance as well as through the head
                # difference, and only the second is in the package hcof
                rhs[:nnode] -= self._maw.measure_dfdh(
                    self._entries, kk, maw_blocks, nnode
                )
                rhs = self._maw.fill(
                    rhs,
                    maw_blocks,
                    self._maw.dfds(self._entries, kk, maw_blocks),
                )

            # the lake state is per time step: a step with no free lake must
            # not inherit the previous step's columns, carry, or solution size
            # a steady-state step has no change in storage, so it has no
            # storage on the diagonal and nothing to carry. An instantaneous
            # measure keeps the storage, because that is part of the package's
            # equation at this step, but is solved without the carry.
            is_transient = hdf[sol_key]["iss"][0] == 0
            carry_back = is_transient and not is_instantaneous
            lake_blocks = self._lake.blocks(hdf[sol_key], gwf_package_dict)
            if not lake_blocks:
                self._lake.reset_step()
            else:
                amat, rhs = self._lake.augment(
                    amat,
                    rhs,
                    lake_blocks,
                    dt,
                    self._lake.dfds(self._entries, kk, lake_blocks),
                    amat.shape[0],
                    transient=is_transient,
                )

            # the reach rows sit outside the lake rows, so they are added to
            # whatever the lake left, and index the aquifer nodes below it
            sfr_blocks = self._sfr.blocks(hdf[sol_key], gwf_package_dict)
            if not sfr_blocks:
                self._sfr.reset_step()
            else:
                # a measure on a reach that leaks its whole flow follows the
                # head beneath the reaches above it, which df/dh has to carry
                rhs = rhs - self._sfr.measure_dfdh(
                    self._entries, kk, sfr_blocks, rhs.shape[0]
                )
                amat, rhs = self._sfr.augment(
                    amat,
                    rhs,
                    sfr_blocks,
                    self._sfr.dfds(self._entries, kk, sfr_blocks),
                    amat.shape[0],
                )

            # the number of free lakes and reaches can change between steps, so
            # rebuild the initial guess from the aquifer part and zero the rest
            if lamb.shape[0] != amat.shape[0]:
                guess = np.zeros(amat.shape[0])
                guess[:nnode] = lamb[:nnode]
                lamb = guess
            self.logger.logger.debug(
                (
                    "Transpose of amat took: "
                    + f"{(datetime.now() - start).total_seconds()} seconds"
                )
            )

            start = datetime.now()
            self.logger.logger.info("Solving for lambda")

            self.logger.logger.debug(f"Newton-Raphson: {is_newton}")

            if linear_solver is None:
                if head.shape[0] < 50000:
                    linear_solver = "direct"
                else:
                    linear_solver = "bicgstab"
            self.logger.logger.debug(f"Linear solver: {linear_solver}")

            if linear_solver == "direct":
                _linear_solver = spsolve
                if not linear_solver_kwargs:
                    _linear_solver_kwargs = {"use_umfpack": True}
                else:
                    _linear_solver_kwargs = linear_solver_kwargs
            elif linear_solver in supported_iterative_solvers:
                if not linear_solver_kwargs:
                    if linear_solver == "lsqr":
                        _linear_solver_kwargs = {
                            "btol": 1e-6,
                            "atol": 1e-6,
                            "iter_lim": 5000,
                        }
                    else:
                        _linear_solver_kwargs = {
                            "rtol": 1e-6,
                            "atol": 1e-6,
                            "maxiter": 200,
                        }
                else:
                    _linear_solver_kwargs = linear_solver_kwargs

                if linear_solver == "bicgstab":
                    _linear_solver = bicgstab
                elif linear_solver == "cg":
                    if is_newton:
                        self.logger.logger.warning(
                            "GWF model is using the Newton-Raphson formulation. "
                            + f"Switching from '{linear_solver}' to 'bicgstab' "
                            + "linear solver."
                        )
                        linear_solver = "bicgstab"
                        _linear_solver = bicgstab
                    else:
                        _linear_solver = cg
                elif linear_solver == "lgmres":
                    _linear_solver = lgmres
                elif linear_solver == "gmres":
                    _linear_solver = gmres
                elif linear_solver == "lsqr":
                    _linear_solver = lsqr
                else:
                    raise Exception(
                        "unrecognized iterative 'linear_solver' value: "
                        + f"'{linear_solver}', "
                        + f"should be ({', '.join(supported_iterative_solvers)})."
                    )
            else:
                if not isinstance(linear_solver, types.FunctionType):
                    raise Exception(
                        f"specified linear_solver ('{linear_solver}') must be a "
                        + " function if it not a supported iterative solver type. "
                        + "Supported iterative solver types are "
                        + f"({', '.join(supported_iterative_solvers)})."
                    )

                _linear_solver = linear_solver
                _linear_solver_kwargs = linear_solver_kwargs

            # test if a singular matrix
            if singular_test:
                self.logger.logger.info("Testing if transpose of amat is singular")
                is_singular = self.__is_singular(amat)
                if is_singular:
                    self.logger.logger.info("Transpose of amat is singular")
                    if tikhonov <= 0.0:
                        tikhonov = 1e-6

            # add tikhonov regularization
            if tikhonov > 0.0:
                self.logger.logger.info(f"Adding Tikhonov regularization ({tikhonov})")
                sign = np.sign(amat.diagonal())
                mult = sign[0]
                I = sparse.eye(amat.shape[0], format=amat.format)
                amat = amat + mult * tikhonov * I

            # the adjoint matrix carries conductances that span several
            # orders, so the system is scaled by the square root of its
            # diagonal on both sides. The solution comes back in the unscaled
            # space and the residual is measured on the system that was
            # formed, not the one that was solved
            dscale, amat_solve, rhs_solve = None, amat, rhs
            if scale_system and linear_solver != "direct":
                diagonal = np.abs(amat.diagonal())
                if (diagonal > 0.0).all():
                    dscale = 1.0 / np.sqrt(diagonal)
                    dmat = sparse.diags(dscale)
                    amat_solve = (dmat @ amat @ dmat).tocsr()
                    rhs_solve = dscale * rhs
                    lamb = lamb / dscale
                    self.logger.logger.debug(
                        "Scaled the system by the square root of its diagonal"
                    )
                else:
                    self.logger.logger.info(
                        f"{int((diagonal == 0.0).sum())} rows have no diagonal, "
                        + "so the system is solved unscaled"
                    )

            # set up preconditioner
            m = None
            if linear_solver not in ("direct", "lsqr"):
                if use_precon:
                    self.logger.logger.debug("Setup preconditioner")
                    if jacobi_preconditioner is not None:
                        m = self._setup_jacobi_preconditioner(
                            amat_solve,
                            jacobi_preconditioner,
                            precon_kwargs,
                        )
                    else:
                        if not precon_kwargs:
                            _precon_kwargs = {
                                "drop_tol": 1e-4,
                                "fill_factor": FILL_FACTOR,
                                "drop_rule": "basic,area",
                            }
                        else:
                            _precon_kwargs = precon_kwargs
                        # the factors of some adjoint matrices need more
                        # fill than the default allows, and SuperLU reports
                        # running out of it as an exactly singular pivot, so
                        # the fill is raised and the factorization tried again
                        # before the preconditioner is given up on
                        fill = _precon_kwargs.get("fill_factor", FILL_FACTOR)
                        # spilu factors the column format, so convert once
                        # rather than on every attempt
                        amat_csc = amat_solve.tocsc()
                        e = None
                        for multiplier in FILL_MULTIPLIERS:
                            allowed = fill * multiplier
                            kwargs = dict(_precon_kwargs, fill_factor=allowed)
                            try:
                                amat_ilu = spilu(amat_csc, **kwargs)
                                m = LinearOperator(
                                    (amat.shape[0], amat.shape[0]),
                                    amat_ilu.solve,
                                )
                                if multiplier > 1:
                                    self.logger.logger.info(
                                        "Formed preconditioner with fill_factor "
                                        + f"{allowed}"
                                    )
                                e = None
                                break
                            except Exception as exc:
                                e = exc
                                self.logger.logger.debug(
                                    f"fill_factor {allowed} failed: {exc}"
                                )
                        # the factors hold their own copy
                        del amat_csc
                        if e is not None:
                            msg = (
                                "Failed to form preconditioner - "
                                + "using point Jacobi preconditioned "
                                + f"{linear_solver} solver and reset maxiter "
                                + f"to {_linear_solver_kwargs['maxiter']}"
                            )
                            self.logger.logger.info(msg)

                            error_lines = str(e).splitlines()
                            msg = ""
                            for line in error_lines:
                                msg += f" {line}."
                            self.logger.logger.debug(msg)

                            # generate a simple Jacobi preconditioner
                            # and increase maxiter
                            if "maxiter" in _linear_solver_kwargs:
                                _linear_solver_kwargs["maxiter"] += 10000
                            else:
                                _linear_solver_kwargs["maxiter"] = 10000

                            # point rather than block. Measured on the
                            # models this falls back on, block Jacobi cuts
                            # the iterations and loses the time it saved to
                            # the block solves, taking two to three times as
                            # long overall
                            m = self._setup_jacobi_preconditioner(
                                amat_solve,
                                jacobi_type="point",
                                precon_kwargs=_precon_kwargs,
                            )

                    _linear_solver_kwargs["M"] = m

            if linear_solver != "direct" and (
                dvclose is not None or rclose is not None
            ):
                _linear_solver_kwargs["atol"] = 0.0
                _linear_solver_kwargs["rtol"] = 0.0

            self.logger.logger.info(
                f"Solving with {linear_solver} "
                + f"with solver options: {_linear_solver_kwargs}"
            )

            # a row whose diagonal has fallen away carries a state that goes as
            # one over it, which is where a sensitivity too large for the flow
            # model to support comes from. Reading the diagonal is one pass, so
            # it runs on every model rather than on request.
            report = diagonal_report(amat)
            if report is not None:
                self.logger.logger.warning(
                    describe(report, int(kk[0]), int(kk[1]), nodeuser, cell_shape)
                )
                # the console names the worst few, which is all it holds. The
                # whole list goes to the log file, where it is read later
                self.logger.to_file(
                    flagged_nodes(report, int(kk[0]), int(kk[1]), nodeuser, cell_shape)
                )

            # solve the system of equations
            if linear_solver == "direct":
                lamb = _linear_solver(amat, rhs, **_linear_solver_kwargs)
            else:
                if dvscale:
                    idx_max = np.abs(lamb).argmax()
                    scale = float(np.abs(lamb[idx_max]))
                    if scale > 1e-30:
                        self.logger.logger.debug(f"Scaling lambda and rhs ({scale})")
                        lamb /= scale
                        # the solver is given rhs_solve, which is a separate
                        # vector once the system has been scaled, so rhs is
                        # left as it was for the residual below
                        rhs_solve = rhs_solve / scale
                try:
                    solver_cb = SolverCallback(
                        logger=self.logger,
                        A=amat_solve,
                        b=rhs_solve,
                        dvclose=dvclose,
                        rclose=rclose,
                    )
                    if linear_solver == "gmres":
                        lamb, info = _linear_solver(
                            amat_solve,
                            rhs_solve,
                            x0=lamb,
                            callback=solver_cb,
                            callback_type="x",
                            **_linear_solver_kwargs,
                        )
                    elif linear_solver == "lsqr":
                        lamb, info = _linear_solver(
                            amat_solve,
                            rhs_solve,
                            damp=tikhonov,
                            x0=lamb,
                            **_linear_solver_kwargs,
                        )
                    else:
                        lamb, info = _linear_solver(
                            amat_solve,
                            rhs_solve,
                            x0=lamb,
                            callback=solver_cb,
                            **_linear_solver_kwargs,
                        )
                except StopIteration as e:
                    self.logger.logger.info(e)
                    lamb, info = solver_cb.xold, 0

            if linear_solver in supported_iterative_solvers:
                if dscale is not None:
                    lamb = dscale * lamb

                # info = lamb[1]
                # lamb = lamb[0]
                if dvscale:
                    if scale > 1e-30:
                        self.logger.logger.debug(f"Unscaling lambda ({scale})")
                        lamb *= scale

                residual = rhs - amat @ lamb
                residual_2norm = np.linalg.norm(residual)
                residual_infnorm = np.linalg.norm(residual, ord=np.inf)
                self.logger.logger.info(
                    (
                        f"Solver return code: {info} "
                        + f"iterations: {solver_cb.niter} "
                        + f"solver norms: L2 ({residual_2norm}) "
                        + f"infinity ({residual_infnorm})"
                    )
                )
                if info < 0:
                    self.logger.logger.error("Solver parameter breakdown")
                elif info > 0:
                    self.logger.logger.warning("Solver convergence not achieved")

            # the residual next to the right-hand side it was solved against,
            # which says whether the solution stands rather than how large its
            # numbers are. The direct solver reports nothing of its own, and a
            # nearly singular matrix can return from it without complaint.
            # a matrix with no solution returns one that is not a number, and
            # every comparison against it is false, so it passes a check on
            # the size of the residual without tripping it. The state is
            # carried into the right side of every earlier step, so a sound
            # matrix later in the recursion returns no number either
            if not np.isfinite(lamb).all():
                msg = (
                    f"the adjoint solve for stress period {int(kk[0]) + 1}, "
                    + f"time step {int(kk[1]) + 1} returned "
                    + f"{int((~np.isfinite(lamb)).sum())} values that are not "
                    + "numbers, so the matrix holds no solution. The state is "
                    + "carried back into every earlier step, so the run is "
                    + "stopped here rather than solved on."
                )
                self.logger.logger.error(msg)
                # the state is written before the run stops, so the cells
                # holding no number can be read off the adjoint solution the
                # way any other step is read
                _write_group_to_hdf(
                    adf,
                    sol_key,
                    {"lambda": lamb},
                    nodeuser=nodeuser,
                    grid_shape=grid_shape,
                    nodereduced=nodereduced,
                    logger=self.logger.logger,
                )
                adf.close()
                raise AdjointSolveError(msg, int(kk[0]) + 1, int(kk[1]) + 1)

            relative = solve_residual(amat, lamb, rhs)
            if stop_on_diverged and relative > DIVERGED_RESIDUAL:
                msg = (
                    f"the adjoint solve for stress period {int(kk[0]) + 1}, "
                    + f"time step {int(kk[1]) + 1} left a residual "
                    + f"{relative:.3e} times its right-hand side, so the "
                    + "solver returned no solution. The state is carried back "
                    + "into every earlier step, so the run is stopped here "
                    + "rather than solved on."
                )
                self.logger.logger.error(msg)
                adf.close()
                raise AdjointSolveError(msg, int(kk[0]) + 1, int(kk[1]) + 1)
            if relative > LOOSE_RESIDUAL:
                self.logger.logger.warning(
                    f"the adjoint solve for stress period {int(kk[0]) + 1}, "
                    + f"time step {int(kk[1]) + 1} left a residual "
                    + f"{relative:.3e} times its right-hand side, so the "
                    + "sensitivities from this step are not a solution of the "
                    + "equations they were formed from."
                )

            if self._sfr.columns:
                # the reach depths come off first, being the outer border
                lamb = self._sfr.split(lamb, lamb.shape[0] - len(self._sfr.columns))
            if self._lake.columns:
                # split the lake stages off and carry their storage back to the
                # previous time step, as drhsdh does for the aquifer
                lamb = self._lake.split(
                    lamb, lake_blocks, dt, nsln, carry_back=carry_back
                )
            if self._maw.rows:
                # the rate and conductance terms need the well rows, so they
                # are taken before those rows come off
                maw_sens = self._maw.sensitivities(
                    lamb, head, maw_blocks, self._entries, kk
                )
                for pname, values in maw_sens.items():
                    data[pname] = values
                    totals = comp_maw_results.setdefault(
                        pname,
                        {
                            "well": values["well"],
                            "node": values["node"],
                            "rate": np.zeros_like(values["rate"]),
                            "head": np.zeros_like(values["head"]),
                            "cond": np.zeros_like(values["cond"]),
                        },
                    )
                    totals["rate"] += values["rate"] * w
                    totals["head"] += values["head"] * w
                    totals["cond"] += values["cond"] * w
                # the well rows are the innermost, being MODFLOW's own, and the
                # well carries its storage back the way the aquifer does
                lamb = self._maw.split(
                    lamb,
                    maw_blocks,
                    dt,
                    nnode,
                    carry_back=carry_back,
                )
            elif nsln != nnode:
                lamb = lamb[:nnode]

            self.logger.logger.info(
                (
                    "Solving for lambda took: "
                    + f"{(datetime.now() - start).total_seconds()} seconds"
                )
            )

            # zero out the adj state for chd nodes
            lamb[chd_nodelist] = 0.0

            # under Newton a dry cell still passes the water a UZF cell applies
            # to it down to the cell below, so the UZF sensitivities use its
            # state before it is zeroed
            lamb_uzf = lamb.copy()

            # zero out the adj state for dry cells, as for chd. Nothing flows
            # through a cell holding no water, and its diagonal can fall below
            # the storage term carrying the state back, which multiplies it
            parched = dry_cells(hdf[sol_key]["sat"][:])
            parched = parched[parched < lamb.shape[0]]
            if parched.size:
                self.logger.logger.debug(f"holding {parched.size} dry cells at zero")
                lamb[parched] = 0.0

            start = datetime.now()
            self.logger.logger.debug("Formulating lam_dresdk_h")
            k_sens, k33_sens = npf.lam_dresdk_h(
                is_newton,
                ihighcellsat,
                lamb,
                hdf[sol_key]["sat"][:],
                head,
                ihc,
                ia,
                ja,
                jas,
                cl1,
                cl2,
                hwva,
                top,
                bot,
                icelltype,
                hdf[sol_key]["k11"][:],
                hdf[sol_key]["k33"][:],
                hfb_factor=(
                    hdf[sol_key]["hfb_factor"][:]
                    if has_hfb and "hfb_factor" in hdf[sol_key]
                    else None
                ),
            )

            data["k11"] = k_sens
            data["k33"] = k33_sens

            if has_hfb and "hfb_dconddhc" in hdf[sol_key]:
                noden = hdf[sol_key]["hfb_noden"][:]
                hfb_sens = hfb.sensitivity(
                    hdf[sol_key]["hfb_dconddhc"][:],
                    noden,
                    hdf[sol_key]["hfb_nodem"][:],
                    head,
                    lamb,
                )
                if comp_hfb_sens is None:
                    comp_hfb_sens = {
                        "barrier": np.arange(noden.shape[0]) + 1,
                        "noden": noden + 1,
                        "nodem": hdf[sol_key]["hfb_nodem"][:] + 1,
                        "hydchr": np.zeros_like(hfb_sens),
                    }
                comp_hfb_sens["hydchr"] += hfb_sens * w
                data["hfb"] = {
                    "barrier": comp_hfb_sens["barrier"],
                    "noden": comp_hfb_sens["noden"],
                    "nodem": comp_hfb_sens["nodem"],
                    "hydchr": hfb_sens,
                }
            comp_k_sens += k_sens * w
            comp_k33_sens += k33_sens * w
            self.logger.logger.debug(
                (
                    "Formulating lam_dresdk_h took: "
                    + f"{(datetime.now() - start).total_seconds()} seconds"
                )
            )

            if has_sto:
                start = datetime.now()

                self.logger.logger.debug("Formulating storage")

                if iss == 0:
                    ss_sens = lamb * hdf[sol_key]["dresdss_h"][:]
                    # written by solve_forward_model; an older forward file
                    # carries only the specific-storage half
                    if "dresdsy_h" in hdf[sol_key]:
                        sy_sens = lamb * hdf[sol_key]["dresdsy_h"][:]
                    else:
                        sy_sens = np.zeros_like(lamb)
                else:
                    ss_sens = np.zeros_like(lamb)
                    sy_sens = np.zeros_like(lamb)
                data["ss"] = ss_sens
                data["sy"] = sy_sens
                comp_ss_sens += ss_sens * w
                comp_sy_sens += sy_sens * w
                self.logger.logger.debug(
                    (
                        "Formulating storage took: "
                        + f"{(datetime.now() - start).total_seconds()} seconds"
                    )
                )

            # a well rate is already a flow, unless the package scales the
            # rate it is given
            wel_factor = well.rate_factor(
                nnodes,
                (
                    hdf[sol_key][name]
                    for name in gwf_package_dict.get("wel6", [])
                    if name in hdf[sol_key]
                ),
            )
            for name in well.reduced_without_newton(
                (
                    (name, hdf[sol_key][name])
                    for name in gwf_package_dict.get("wel6", [])
                    if name in hdf[sol_key]
                ),
                is_newton,
            ):
                if name in warned_flow_reduce:
                    continue
                warned_flow_reduce.add(name)
                self.logger.logger.warning(
                    f"well package '{name}' reduces its rates as its cells "
                    "drain, and the flow model did not use the Newton-Raphson "
                    "formulation. The reduced rates are taken from the forward "
                    "run, and how the reduction follows the head is omitted, so "
                    "the sensitivity is approximate."
                )
            # a drain's drainage-depth scaling follows the head in the same way
            for name in gwf_package_dict.get("drn6", []):
                if (
                    is_newton
                    or name in warned_drain_depth
                    or name not in hdf[sol_key]
                    or "drndepth" not in hdf[sol_key][name]
                ):
                    continue
                warned_drain_depth.add(name)
                self.logger.logger.warning(
                    f"drain package '{name}' scales its drains by a drainage "
                    "depth, and the flow model did not use the Newton-Raphson "
                    "formulation. The flow equations contain the scaled "
                    "conductances from the forward run but not how the scaling "
                    "follows the head. How the heads respond to the scaling is "
                    "omitted, so the sensitivity is approximate."
                )
            welq_sens = lamb * wel_factor
            data["wel6_q"] = welq_sens
            comp_welq_sens += welq_sens * w
            # recharge is a rate over the cell area, which a package may
            # scale further, so the flow a value produces is read from the
            # terms MODFLOW formed rather than from the area alone
            rch_factor = recharge.rate_factor(
                area,
                (
                    hdf[sol_key][name]
                    for name in gwf_package_dict.get("rch6", [])
                    if name in hdf[sol_key]
                ),
            )
            rch_sens = lamb * rch_factor
            comp_rch_sens += rch_sens * w
            data["rch6_recharge"] = rch_sens

            for ptype, pnames in gwf_package_dict.items():
                if ptype == "chd6":
                    continue
                if ptype in bnd_dict:
                    for pname in pnames:
                        if pname not in hdf[sol_key]:
                            continue
                        start = datetime.now()

                        self.logger.logger.debug(f"Formulating {ptype}, {pname}")

                        group = hdf[sol_key][pname]
                        sp_bnd_dict = {
                            "bound": group["bound"][:],
                            "node": group["nodelist"][:],
                        }
                        if "auxmult" in group:
                            sp_bnd_dict["auxmult"] = group["auxmult"][:]
                        if "hcof" in group:
                            sp_bnd_dict["hcof"] = group["hcof"][:]
                            sp_bnd_dict["rhs"] = group["rhs"][:]
                        slope = lake_terms.level_slope(group)
                        if slope is not None:
                            sp_bnd_dict["level_slope"] = slope
                        if "drndepth" in group:
                            sp_bnd_dict["drndepth"] = group["drndepth"][:]
                            sp_bnd_dict["icubic_scaling"] = int(
                                group["icubic_scaling"][0]
                            )
                        direct_weights = {
                            pfr.inode: pfr.weight
                            for pfr in self._entries
                            if pfr.kperkstp == kk and pfr.pm_type == pname
                        }
                        sens_level, sens_cond = head_dependent.lam_drhs_dbnd(
                            lamb,
                            head,
                            sp_bnd_dict,
                            direct_weights,
                            ptype,
                            chd_nodelist,
                        )
                        comp_bnd_results[pname + "_" + bnd_dict[ptype][0]] += (
                            sens_level * w
                        )
                        data[pname + "_" + bnd_dict[ptype][0]] = sens_level
                        if len(bnd_dict[ptype]) > 1:
                            comp_bnd_results[pname + "_" + bnd_dict[ptype][1]] += (
                                sens_cond * w
                            )
                            data[pname + "_" + bnd_dict[ptype][1]] = sens_cond
                        self.logger.logger.debug(
                            (
                                f"Formulating {ptype}, {pname} took: "
                                + f"{(datetime.now() - start).total_seconds()} "
                                + "seconds"
                            )
                        )

            for pname in gwf_package_dict.get("uzf6", []):
                if pname not in hdf[sol_key]:
                    continue
                group = hdf[sol_key][pname]
                self.__warn_uzf(group, pname, is_transient, warned_uzf)
                direct_weights = {
                    pfr.inode: pfr.weight
                    for pfr in self._entries
                    if pfr.kperkstp == kk and pfr.pm_type == pname
                }
                for aname, sens in uzf.parameter_sensitivities(
                    group, lamb_uzf, direct_weights, chd_nodelist
                ).items():
                    comp_bnd_results[pname + "_" + aname] += sens * w
                    data[pname + "_" + aname] = sens

            data["lambda"] = lamb
            data["head"] = hdf[sol_key]["head"][:]
            msg = (
                "Adjoint solve took: "
                + f"{(datetime.now() - kper_start).total_seconds()!s} "
                + f"seconds to solve adjoint solution for PerfMeas: {self._name} "
                + f"(kper, kstp) ({int(kk[0] + 1)}, {int(kk[1] + 1)})"
            )
            self.logger.logger.info(msg)

            if self.logger.isDebugLogger:
                self.logger.logger.debug("Adding amat, rhs, and residual to hdf file")
                # the writer serializes csc, and maps vectors onto the grid,
                # so drop the lake rows the bordered system added
                data["amat"] = amat.tocsc()
                data["rhs"] = rhs[:nnode]
                data["residual"] = residual[:nnode]

            self.logger.logger.info("Write group to hdf file")
            _write_group_to_hdf(
                adf,
                sol_key,
                data,
                nodeuser=nodeuser,
                grid_shape=grid_shape,
                nodereduced=nodereduced,
                logger=self.logger.logger,
            )
        self.logger.logger.info("Formulate composite sensitivities")
        # An instantaneous measure handles each time step on its own, so its
        # overall result is the average of the per-step results (each weighted
        # by its time-step length) instead of a plain sum. Direct and residual
        # measures keep the plain sum.
        if is_instantaneous and wsum > 0.0:
            comp_k_sens /= wsum
            comp_k33_sens /= wsum
            comp_welq_sens /= wsum
            comp_rch_sens /= wsum
            if has_sto:
                comp_ss_sens /= wsum
                comp_sy_sens /= wsum
            for name in comp_bnd_results:
                comp_bnd_results[name] /= wsum
            for totals in comp_maw_results.values():
                totals["rate"] /= wsum
                totals["head"] /= wsum
                totals["cond"] /= wsum
            if comp_hfb_sens is not None:
                comp_hfb_sens["hydchr"] /= wsum
        data = {}
        data["k11"] = comp_k_sens
        data["k33"] = comp_k33_sens

        if has_sto:
            data["ss"] = comp_ss_sens
            data["sy"] = comp_sy_sens
        data["wel6_q"] = comp_welq_sens
        data["rch6_recharge"] = comp_rch_sens

        for name, vals in comp_bnd_results.items():
            data[name] = vals
        # the hdf writer maps a vector onto the grid, and leaves a nested
        # dictionary alone, which is what these are not shaped for
        for name, vals in comp_maw_results.items():
            data[name] = vals
        if comp_hfb_sens is not None:
            data["hfb"] = comp_hfb_sens
        self.logger.logger.info("Writing composite sensitivities")
        _write_group_to_hdf(
            adf,
            "composite",
            data,
            nodeuser=nodeuser,
            grid_shape=grid_shape,
            nodereduced=nodereduced,
            logger=self.logger.logger,
        )
        adf.close()
        hdf.close()

        df = pd.DataFrame(
            {
                "k11": comp_k_sens,
                "k33": comp_k33_sens,
                "wel6_q": comp_welq_sens,
                "rch6_recharge": comp_rch_sens,
            },
            index=nodeuser + 1,
        )

        for name, vals in comp_bnd_results.items():
            df[name] = vals
        if has_sto:
            df["ss"] = comp_ss_sens
            df["sy"] = comp_sy_sens

        df.index.name = "node"
        if csv_summary:
            csv_path = hdf5_adjoint_solution_fname.with_suffix(".csv")
            df.to_csv(csv_path)

        kper, kstp = kk
        dtsec = (datetime.now() - adj_start).total_seconds()
        line = (
            "Adjoint solve took: "
            + f"{dtsec:10.5g} seconds "
            + f"for pm '{self._name}' at (kper,kstp) ({int(kper + 1)}, {int(kstp + 1)})"
        )
        self.logger.logger.info(line)

        return df

    def __warn_uzf(self, group, pname, is_transient, warned) -> None:
        """Warn, once per package and cause, where UZF sensitivities are approximate.

        Parameters
        ----------
        group : h5py.Group
            Forward-solution group for the UZF package at this time step.
        pname : str
            UZF package name.
        is_transient : bool
            Whether the time step is transient.
        warned : set
            What has already been reported, updated in place.
        """
        reasons = {
            "transient": (
                is_transient,
                "routes recharge through the unsaturated zone in transient "
                "steps; the adjoint uses the recharge of the forward run, "
                "so it has no sensitivities and does not change with the head",
            ),
            "stacked": (
                bool(group["uzf_stacked"][0]),
                "passes water and potential evapotranspiration from cells to "
                "the cells below them; the adjoint uses the amounts of the "
                "forward run",
            ),
            "mover": (
                bool(group["uzf_mover"][0]),
                "sends water to or receives it from the mover; the adjoint "
                "uses the flows of the forward run",
            ),
        }
        for key, (applies, reason) in reasons.items():
            if not applies or (pname, key) in warned:
                continue
            warned.add((pname, key))
            self.logger.logger.warning(
                f"UZF package '{pname}' {reason}. The sensitivities are approximate."
            )

    def __pm_available(self, kk) -> bool:
        """Return whether a performance measure entry exists for a given time.

        Parameters
        ----------
        kk : tuple
            Zero-based ``(kper, kstp)`` tuple.

        Returns
        -------
        bool
            True if a performance measure entry exists, otherwise False.
        """

        relevant_entries = [p for p in self._entries if p.kperkstp == kk]
        return len(relevant_entries) > 0

    def __dfdh(self, kk, sol_dataset, tol=DRAIN_CORNER_TOL) -> np.ndarray:
        """Return the derivative of the performance measure with respect to head.

        Parameters
        ----------
        kk : tuple
            Zero-based stress period and time step.
        sol_dataset : h5py.Group
            Forward-solution HDF5 group for one time step. The group must
            contain a ``head`` dataset and, for flux performance measures,
            package subgroups with ``nodelist`` and ``hcof`` datasets.
        tol : float, optional
            Head above a drain elevation below which the entry is treated as
            sitting on the corner and dropped from the derivative.

        Returns
        -------
        ndarray
            Derivative of the performance measure with respect to head at the
            requested time step.
        """

        # 1. Load data once. Avoid [:] if sol_dataset is already in memory,
        # but for HDF5, reading once into a local variable is best.
        head = sol_dataset["head"][:]
        dfdh = np.zeros_like(head)

        # 2. Cache 'hcof' and 'nodelist' to avoid repeated disk I/O
        # Also pre-build a map for O(1) index lookups
        cached_maps = {}

        # 3. Filter entries first to reduce iterations
        relevant_entries = [p for p in self._entries if p.kperkstp == kk]

        for pfr in relevant_entries:
            if pfr.pm_type == "head":
                if pfr.pm_form in ("direct", "instantaneous"):
                    dfdh[pfr.inode] = pfr.weight
                elif pfr.pm_form == "residual":
                    # Scalar math is fine here, but make sure head is a numpy array
                    dfdh[pfr.inode] = 2.0 * pfr.weight * (head[pfr.inode] - pfr.obsval)
            else:
                # Handle non-head types with caching
                # a package with no entries at this step has no group, and
                # exchanges nothing for the measure to follow
                if pfr.pm_type not in sol_dataset:
                    continue
                if pfr.pm_type not in cached_maps:
                    hcof = sol_dataset[pfr.pm_type]["hcof"][:]
                    nodes = sol_dataset[pfr.pm_type]["nodelist"][:] - 1
                    # a drain on its corner has no defensible derivative, so
                    # it contributes nothing to the measure
                    hcof, ncorner = drop_corner_entries(
                        sol_dataset[pfr.pm_type], hcof, head, tol
                    )
                    if ncorner > 0:
                        self.logger.logger.warning(
                            f"{pfr.pm_type}: dropped {ncorner} drain entries "
                            + f"within {tol:g} of their elevation from the "
                            + "performance measure derivative"
                        )
                    # a drain's drainage-depth scaling follows the head too
                    hcof = drain_depth_hcof(sol_dataset[pfr.pm_type], hcof, head)
                    # and so do a lake's conductance and a UZF cell's smoothing
                    # functions
                    hcof = head_dependent.measure_hcof(sol_dataset[pfr.pm_type], hcof)
                    # A cell can carry more than one boundary from the same
                    # package - a lake connected both vertically and
                    # horizontally to it - and the measure sums the flow through
                    # all of them, so accumulate hcof by node.
                    node_hcof = np.zeros_like(dfdh)
                    np.add.at(node_hcof, nodes, hcof)
                    in_package = np.zeros(dfdh.shape, dtype=bool)
                    in_package[nodes] = True
                    cached_maps[pfr.pm_type] = (node_hcof, in_package)

                node_hcof, in_package = cached_maps[pfr.pm_type]

                if in_package[pfr.inode]:
                    dfdh[pfr.inode] = pfr.weight * node_hcof[pfr.inode]

        return dfdh

    def __get_value_from_gwf(self, gwf_name, pak_name, prop_name, gwf) -> Any:
        """Return a copy of a quantity from the MODFLOW 6 API.

        Parameters
        ----------
        gwf_name : str
            Name of the groundwater-flow instance.
        pak_name : str
            Package name from the GWF name file.
        prop_name : str
            Property name in ``pak_name``.
        gwf : modflowapi.ModflowApi
            MODFLOW 6 groundwater-flow API instance.

        Returns
        -------
        Any
            Requested quantity copied from the MODFLOW 6 API.
        """
        addr = gwf.get_var_address(prop_name, gwf_name, pak_name)
        return gwf.get_value(addr)

    def __is_singular(self, A, tol=1e-10) -> bool:
        """Return whether a matrix is singular or numerically ill-conditioned.

        Parameters
        ----------
        A : scipy.sparse.spmatrix or LinearOperator
            Matrix to evaluate.
        tol : float, optional
            Absolute tolerance used to test the smallest singular value.

        Returns
        -------
        bool
            True if the matrix is singular or effectively singular.
        """
        # svds computes the k largest or smallest singular values.
        # To check for singularity, we need the smallest ones.
        # 'SM' specifies "smallest magnitude".
        # We request only one singular value (k=1) for efficiency.
        try:
            # Note: svds works on square or rectangular matrices
            # We need to ensure k is less than min(M, N) for svds to work
            min_dim = min(A.shape)
            if min_dim == 0:
                return True  # Empty matrix is singular
            k = max(1, min(5, min_dim - 1))  # Get a few smallest, ensure k >= 1

            # Use 'SM' to find smallest magnitude singular values
            # svds returns U, s, Vh
            _, s, _ = svds(A, k=k, which="SM")

            # Check if the smallest singular value is close to zero
            smallest_s_value = np.min(s)
            return np.isclose(smallest_s_value, 0.0, atol=tol)
        except RuntimeError:
            # svds might raise a RuntimeError for very difficult
            # cases (e.g., convergence issues)
            return True  # Assume singular or ill-conditioned if solver fails
