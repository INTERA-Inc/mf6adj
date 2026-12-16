"""
Tests what an instantaneous measure reports, and what it depends on.

An instantaneous measure holds the earlier time steps fixed rather than letting
them feed back, so what it reports belongs to the model and to the way the run
is discretized in time together. The same model solved with more time steps
reports a smaller sensitivity. That is what the form is specified to do, and it
is pinned here so a change to it is a decision and not an accident.

A capture fraction wants the total derivative instead, which is a `direct`
measure at a single time step, or over a period with each step weighted by its
length.

Cases:
  - test_direct_is_steady        : a direct measure at one time gives the same
                                   answer however the run is discretized.
  - test_instantaneous_moves     : the same measure in the instantaneous form
                                   does not, and falls as the steps are refined.
  - test_time_weighted_average   : a direct measure weighted by time-step length
                                   matches a finite-difference derivative of the
                                   period's mean drain flow.
  - test_time_weighted_is_steady : that average is the same for even and
                                   multiplied time steps.
"""

import pathlib as pl
import shutil
import sys

import flopy
import numpy as np
import pytest

try:
    import mf6adj
except ImportError:
    sys.path.insert(0, str(pl.Path("../").resolve()))
    import mf6adj

mf6_bin, lib_name = mf6adj.get_conda_mf6_paths()

NCOL = 10
WELL = (0, 0, 4)
PERLEN = 3000.0


def _run_flow(ws, nstp, tsmult=1.0, rate=-20.0):
    """Run the flow model and return its workspace."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)

    sim = flopy.mf6.MFSimulation(sim_name="inst", sim_ws=str(ws), exe_name=mf6_bin)
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(PERLEN, nstp, tsmult)])
    flopy.mf6.ModflowIms(sim, complexity="simple")
    gwf = flopy.mf6.ModflowGwf(sim, modelname="inst", save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=NCOL, delr=100.0, delc=100.0, top=10.0, botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=10.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=10.0)
    flopy.mf6.ModflowGwfsto(gwf, iconvert=0, ss=1.0e-2, transient={0: True})
    flopy.mf6.ModflowGwfdrn(
        gwf, stress_period_data=[[(0, 0, 0), 5.0, 500.0]], pname="drn-1"
    )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[(0, 0, NCOL - 1), 10.0]], pname="chd-1"
    )
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[WELL, rate]], pname="wel-1")
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord="inst.hds",
        budget_filerecord="inst.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-20:])
    return ws


def _step_lengths(nstp, tsmult):
    """The length of each time step of the period."""
    if tsmult == 1.0:
        return np.full(nstp, PERLEN / nstp)
    first = PERLEN * (tsmult - 1.0) / (tsmult**nstp - 1.0)
    return first * tsmult ** np.arange(nstp)


def _mean_drain_flow(ws, nstp, tsmult):
    """The drain flow averaged over the period, weighted by time step."""
    cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / "inst.cbc")
    flow = np.array(
        [
            float(cbc.get_data(text="DRN", kstpkper=(k, 0))[0]["q"][0])
            for k in range(nstp)
        ]
    )
    dt = _step_lengths(nstp, tsmult)
    return float((flow * dt).sum() / dt.sum())


def _solve(ws, nstp, form, tsmult=1.0):
    """Return the well sensitivity of a measure over the whole run."""
    ws = _run_flow(ws, nstp, tsmult)

    with open(ws / "pm.dat", "w") as f:
        f.write("begin performance_measure capture\n")
        if form == "instantaneous":
            # every step, which is what the form averages over
            for kstp in range(nstp):
                f.write(f"  1 {kstp + 1} 1 1 1 drn-1 instantaneous 1.0 -1.0e+30\n")
        elif form == "average":
            # every step, each weighted by its share of the period
            dt = _step_lengths(nstp, tsmult)
            for kstp, weight in enumerate(dt / dt.sum()):
                f.write(f"  1 {kstp + 1} 1 1 1 drn-1 direct {weight:.15e} -1.0e+30\n")
        else:
            f.write(f"  1 {nstp} 1 1 1 drn-1 direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")

    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="ERROR", working_directory=str(ws)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()
    adj.finalize()
    return float(results["capture"]["wel6_q"].to_numpy().ravel()[WELL[2]])


@pytest.mark.parametrize("nstp", [4, 8, 16])
def test_direct_is_steady(function_tmpdir, nstp):
    """A direct measure at one time is the same however the run is stepped.

    It is the total derivative at that time, which belongs to the flow model
    and not to the discretization, so it is what a capture fraction wants.
    """
    coarse = _solve(function_tmpdir / "d4", 4, "direct")
    other = _solve(function_tmpdir / f"d{nstp}", nstp, "direct")
    assert np.isclose(other, coarse, rtol=1.0e-3), (
        f"{nstp} steps gives {other:.6e} where 4 gives {coarse:.6e}"
    )
    assert abs(coarse) <= 1.0 + 1.0e-6, "a capture fraction cannot exceed one"


def test_instantaneous_moves(function_tmpdir):
    """The instantaneous form falls as the time steps are refined.

    It holds the earlier steps fixed, so what a parameter does during one step
    is a smaller part of what it does over the run the shorter that step is.
    Two runs of one model that differ only in `nstp` therefore disagree: on
    this model four steps give -0.478 and sixteen give -0.345, a difference of
    28 percent. The form does not carry a quantity of the flow model alone.
    """
    coarse = _solve(function_tmpdir / "i4", 4, "instantaneous")
    fine = _solve(function_tmpdir / "i16", 16, "instantaneous")
    assert abs(fine) < abs(coarse), (
        f"refining the steps gave {fine:.6e} against {coarse:.6e}; the "
        "instantaneous form is expected to fall"
    )
    assert not np.isclose(fine, coarse, rtol=1.0e-2), (
        "the two agree, so this no longer depends on the discretization and "
        "the documented behaviour has changed"
    )


@pytest.mark.parametrize("nstp, tsmult", [(4, 1.0), (16, 1.0), (8, 1.5)])
def test_time_weighted_average(function_tmpdir, nstp, tsmult):
    """A direct measure weighted by time step gives the average over a period.

    Each step is weighted by its share of the period, so the sensitivity is
    the derivative of the time-weighted mean drain flow, and it matches a
    finite-difference derivative of that mean however the period is stepped.
    """
    modeltime = flopy.discretization.modeltime.ModelTime(
        perlen=[PERLEN], nstp=[nstp], tsmult=[tsmult]
    )
    assert np.allclose(_step_lengths(nstp, tsmult), modeltime.tslen, rtol=1.0e-12)

    adjoint = _solve(function_tmpdir / "avg", nstp, "average", tsmult)
    dq = 1.0
    plus = _run_flow(function_tmpdir / "plus", nstp, tsmult, rate=-20.0 + dq)
    minus = _run_flow(function_tmpdir / "minus", nstp, tsmult, rate=-20.0 - dq)
    finite_difference = (
        _mean_drain_flow(plus, nstp, tsmult) - _mean_drain_flow(minus, nstp, tsmult)
    ) / (2.0 * dq)
    assert np.isclose(adjoint, finite_difference, rtol=1.0e-6), (
        f"adjoint {adjoint:.6e}, finite difference {finite_difference:.6e}"
    )


def test_time_weighted_is_steady(function_tmpdir):
    """The time-weighted average moves only as the simulated flow does.

    On this model four even steps and eight steps with a multiplier of 1.5
    agree within 0.001 percent at -0.5253, where the instantaneous form gives
    -0.478 and -0.441.
    A single step gives -0.52584, the time-stepping error of the flow model.
    """
    even = _solve(function_tmpdir / "even", 4, "average")
    multiplied = _solve(function_tmpdir / "mult", 8, "average", tsmult=1.5)
    assert np.isclose(multiplied, even, rtol=1.0e-4), (
        f"multiplied steps give {multiplied:.6e} where even ones give {even:.6e}"
    )
