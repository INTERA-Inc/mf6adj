"""
Tests the sensitivities where a package holds fewer entries in a later period.

MODFLOW 6 allocates a package's arrays for the most entries it can hold, and
the entries past those in force are left from an earlier period. A model of two
steady-state periods has constant heads in columns 1 and 2, and drains, with an
auxiliary multiplier, in columns 2 and 5 in period 1, and only the first of
each in period 2, so the first drain is ignored in period 1 and not in period 2.

Cases:
  - test_sensitivity : the conductance and elevation sensitivities of both
                       drains, and the well rate sensitivity, for a period-2
                       head and drain flow, match a finite difference; the
                       removed drain has none.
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

NAME = "shrink"
NCOL = 10
KEPT = (0, 0, 1)
REMOVED = (0, 0, 4)
WELL = (0, 0, 6)
HEAD_CELL = (0, 0, 3)
COND = 5.0
ELEV = 7.0
MULT = 2.0
RATE = -20.0


def _run(ws, cond=None, elev=None, rate=RATE):
    """Run the model, with drain values by cell overriding the defaults."""
    cond = {} if cond is None else cond
    elev = {} if elev is None else elev
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    sim = flopy.mf6.MFSimulation(sim_name=NAME, sim_ws=str(ws), exe_name=mf6_bin)
    flopy.mf6.ModflowTdis(sim, nper=2, perioddata=[(1.0, 1, 1.0)] * 2)
    flopy.mf6.ModflowIms(
        sim,
        complexity="moderate",
        linear_acceleration="bicgstab",
        outer_dvclose=1.0e-13,
        inner_dvclose=1.0e-14,
    )
    gwf = flopy.mf6.ModflowGwf(
        sim, modelname=NAME, save_flows=True, newtonoptions="NEWTON"
    )
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=NCOL, delr=100.0, delc=100.0, top=10.0, botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=9.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=10.0)

    def drain(cell):
        return [cell, elev.get(cell, ELEV), cond.get(cell, COND), MULT]

    flopy.mf6.ModflowGwfdrn(
        gwf,
        auxiliary=["mult"],
        auxmultname="mult",
        stress_period_data={0: [drain(KEPT), drain(REMOVED)], 1: [drain(KEPT)]},
        pname="drn-1",
    )
    flopy.mf6.ModflowGwfchd(
        gwf,
        stress_period_data={
            0: [[(0, 0, 0), 9.0], [(0, 0, 1), 9.0]],
            1: [[(0, 0, 0), 9.0]],
        },
        pname="chd-1",
    )
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[WELL, rate]], pname="wel-1")
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{NAME}.hds",
        budget_filerecord=f"{NAME}.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-20:])
    return ws


def _measured(ws, measure):
    if measure == "flow":
        cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / f"{NAME}.cbc")
        return float(cbc.get_data(text="DRN", kstpkper=(0, 1))[0]["q"].sum())
    hds = flopy.utils.HeadFile(pl.Path(ws) / f"{NAME}.hds")
    return float(hds.get_data(kstpkper=(0, 1))[HEAD_CELL])


@pytest.mark.parametrize("measure", ["flow", "head"])
def test_sensitivity(function_tmpdir, measure):
    """The period-2 sensitivities match a finite difference."""
    base = _run(function_tmpdir / "base")
    k, i, j = KEPT if measure == "flow" else HEAD_CELL
    pm_type = "drn-1" if measure == "flow" else "head"
    with open(base / "pm.dat", "w") as f:
        f.write("begin performance_measure pm\n")
        f.write(f"  2 1 {k + 1} {i + 1} {j + 1} {pm_type} direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="ERROR", working_directory=str(base)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()["pm"]
    adj.finalize()

    perturbations = [
        ("wel6_q", WELL, 0.01, lambda d: {"rate": RATE + d}),
    ]
    for cell in (KEPT, REMOVED):
        perturbations += [
            ("drn-1_cond", cell, 0.005, lambda d, c=cell: {"cond": {c: COND + d}}),
            ("drn-1_elev", cell, 0.001, lambda d, c=cell: {"elev": {c: ELEV + d}}),
        ]
    for name, cell, step, perturbed in perturbations:
        plus = _measured(_run(function_tmpdir / "plus", **perturbed(step)), measure)
        minus = _measured(_run(function_tmpdir / "minus", **perturbed(-step)), measure)
        expected = (plus - minus) / (2.0 * step)
        actual = float(results[name].to_numpy().ravel()[cell[2]])
        assert np.isclose(actual, expected, rtol=1.0e-5, atol=1.0e-9), (
            f"{measure} measure, {name} at column {cell[2] + 1}: adjoint "
            f"{actual:.6e}, finite difference {expected:.6e}"
        )
