"""
Tests the storage carried between a steady-state and a transient stress period.

The storage term of a transient time step holds the head the step before it
ended at, so the adjoint carries the later step's result back through it. It is
the later step that decides whether there is a carry: a transient period that
starts from a steady state carries back into it, and a steady-state period,
which has no storage term, carries nothing into the step before it.

Cases:
  - test_carry_matches_finite_difference : the well rate and drain conductance
                                           sensitivities of a drain measure
                                           match a finite-difference derivative
                                           in a transient period after a steady
                                           state, and in the periods around a
                                           steady state between two transient
                                           ones.
  - test_convertible_newton              : the same after a steady state, with
                                           convertible cells under the
                                           Newton-Raphson formulation, where
                                           specific yield is carried as well.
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

NAME = "carry"
NCOL = 10
DRAIN = (0, 0, 0)
WELL = (0, 0, 4)
RATE = -20.0
DRAIN_COND = 500.0
PERIODS = [(1.0, 1, 1.0), (1000.0, 4, 1.0), (1000.0, 4, 1.0)]

# steady-state flag of each period
SEQUENCES = {
    "steady_then_transient": [True, False, False],
    "steady_between_transient": [False, True, False],
}


def _run(ws, steady, rate=RATE, drain_cond=DRAIN_COND, convertible=False):
    """Run the flow model with the given steady-state periods.

    A convertible model has its water table below the top, specific yield,
    and periods short enough that storage matters, and uses Newton-Raphson.
    """
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    sim = flopy.mf6.MFSimulation(sim_name=NAME, sim_ws=str(ws), exe_name=mf6_bin)
    periods = PERIODS
    if convertible:
        periods = [(1.0, 1, 1.0), (30.0, 4, 1.0), (30.0, 4, 1.0)]
    head = 9.0 if convertible else 10.0
    flopy.mf6.ModflowTdis(sim, nper=len(periods), perioddata=periods)
    flopy.mf6.ModflowIms(
        sim,
        complexity="moderate" if convertible else "simple",
        outer_dvclose=1.0e-13,
        inner_dvclose=1.0e-14,
    )
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=NAME,
        save_flows=True,
        newtonoptions="NEWTON" if convertible else None,
    )
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=NCOL, delr=100.0, delc=100.0, top=10.0, botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=head)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=int(convertible), k=10.0)
    flopy.mf6.ModflowGwfsto(
        gwf,
        iconvert=int(convertible),
        ss=1.0e-2,
        sy=0.2,
        steady_state={k: True for k, s in enumerate(steady) if s},
        transient={k: True for k, s in enumerate(steady) if not s},
    )
    flopy.mf6.ModflowGwfdrn(
        gwf, stress_period_data=[[DRAIN, 5.0, drain_cond]], pname="drn-1"
    )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[(0, 0, NCOL - 1), head]], pname="chd-1"
    )
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[WELL, rate]], pname="wel-1")
    flopy.mf6.ModflowGwfoc(
        gwf, budget_filerecord=f"{NAME}.cbc", saverecord=[("BUDGET", "ALL")]
    )
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-20:])
    return ws


def _drain_flow(ws, kper, kstp):
    cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / f"{NAME}.cbc")
    return float(cbc.get_data(text="DRN", kstpkper=(kstp, kper))[0]["q"][0])


def _check(ws_root, steady, kper, kstp, convertible=False, rtol=1.0e-6):
    """Compare the well rate and drain conductance sensitivities of a drain
    measure with a central finite difference."""
    ws = _run(ws_root / "base", steady, convertible=convertible)
    with open(ws / "pm.dat", "w") as f:
        f.write("begin performance_measure drain\n")
        f.write(
            f"  {kper + 1} {kstp + 1} {DRAIN[0] + 1} {DRAIN[1] + 1} {DRAIN[2] + 1} "
            "drn-1 direct 1.0 -1.0e+30\n"
        )
        f.write("end performance_measure\n")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="ERROR", working_directory=str(ws)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()["drain"]
    adj.finalize()

    def central_difference(name, base, step):
        plus = _run(
            ws_root / "plus", steady, convertible=convertible, **{name: base + step}
        )
        minus = _run(
            ws_root / "minus", steady, convertible=convertible, **{name: base - step}
        )
        return (_drain_flow(plus, kper, kstp) - _drain_flow(minus, kper, kstp)) / (
            2.0 * step
        )

    step = 0.01 if convertible else 1.0
    expected = central_difference("rate", RATE, step)
    actual = float(results["wel6_q"].to_numpy().ravel()[WELL[2]])
    assert np.isclose(actual, expected, rtol=rtol), (
        f"well rate: adjoint {actual:.6e}, finite difference {expected:.6e}"
    )

    expected = central_difference("drain_cond", DRAIN_COND, step)
    actual = float(results["drn-1_cond"].to_numpy().ravel()[DRAIN[2]])
    assert np.isclose(actual, expected, rtol=max(rtol, 1.0e-5)), (
        f"drain conductance: adjoint {actual:.6e}, finite difference {expected:.6e}"
    )


@pytest.mark.parametrize("sequence", SEQUENCES)
@pytest.mark.parametrize("kper, kstp", [(1, 0), (1, 3), (2, 0)])
def test_carry_matches_finite_difference(function_tmpdir, sequence, kper, kstp):
    """A drain measure after a change of storage state matches a finite difference.

    The well rate and the drain conductance are applied in every period, so
    each sensitivity is the derivative with respect to a value held through
    the whole run.
    """
    _check(function_tmpdir, SEQUENCES[sequence], kper, kstp)


@pytest.mark.parametrize("kper, kstp", [(1, 0), (1, 3), (2, 0)])
def test_convertible_newton(function_tmpdir, kper, kstp):
    """The carry out of a steady state holds for convertible cells as well.

    The tolerance allows for the finite difference of a nonlinear model.
    """
    steady = SEQUENCES["steady_then_transient"]
    _check(function_tmpdir, steady, kper, kstp, convertible=True, rtol=2.0e-4)
