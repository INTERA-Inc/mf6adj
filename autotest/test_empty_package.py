"""
Tests the sensitivities where a package has no entries in a stress period.

MODFLOW 6 forms nothing for a package whose PERIOD block is empty, and the
forward file holds no group for it at those time steps. A transient model of
two periods has a drain and a second constant-head package in period 1 only,
and a measure of the drain flow in both periods and a head in period 2.

Cases:
  - test_sensitivity : the drain conductance and elevation and the well rate
                       sensitivities match a finite difference.
"""

import pathlib as pl
import shutil
import sys

import flopy
import numpy as np

try:
    import mf6adj
except ImportError:
    sys.path.insert(0, str(pl.Path("../").resolve()))
    import mf6adj

mf6_bin, lib_name = mf6adj.get_conda_mf6_paths()

NAME = "empty"
NCOL = 10
DRAIN = (0, 0, 2)
CONSTANT_HEAD = (0, 0, 1)
WELL = (0, 0, 6)
HEAD_CELL = (0, 0, 3)
COND = 5.0
ELEV = 7.0
RATE = -20.0


def _run(ws, cond=COND, elev=ELEV, rate=RATE):
    """Run the model, with the drain and the second constant head in period 1."""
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
    flopy.mf6.ModflowGwfsto(gwf, iconvert=1, ss=1.0e-5, sy=0.15, transient={0: True})
    flopy.mf6.ModflowGwfdrn(
        gwf, stress_period_data={0: [[DRAIN, elev, cond]], 1: []}, pname="drn-1"
    )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[(0, 0, NCOL - 1), 9.0]], pname="chd-1"
    )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data={0: [[CONSTANT_HEAD, 9.0]], 1: []}, pname="chd-2"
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


def _measured(ws):
    """The drain flow in both periods plus the period-2 head."""
    cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / f"{NAME}.cbc")
    flow = 0.0
    for kstpkper in cbc.get_kstpkper():
        records = cbc.get_data(text="DRN", kstpkper=kstpkper)
        if records:
            flow += float(records[0]["q"].sum())
    hds = flopy.utils.HeadFile(pl.Path(ws) / f"{NAME}.hds")
    return flow + float(hds.get_data(kstpkper=(0, 1))[HEAD_CELL])


def test_sensitivity(function_tmpdir):
    """The sensitivities match a finite difference."""
    base = _run(function_tmpdir / "base")
    k, i, j = DRAIN
    with open(base / "pm.dat", "w") as f:
        f.write("begin performance_measure pm\n")
        for kper in (1, 2):
            f.write(f"  {kper} 1 {k + 1} {i + 1} {j + 1} drn-1 direct 1.0 -1.0e+30\n")
        k, i, j = HEAD_CELL
        f.write(f"  2 1 {k + 1} {i + 1} {j + 1} head direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="ERROR", working_directory=str(base)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()["pm"]
    adj.finalize()

    for name, cell, step, perturbed in (
        ("drn-1_cond", DRAIN, 0.005, lambda d: {"cond": COND + d}),
        ("drn-1_elev", DRAIN, 0.001, lambda d: {"elev": ELEV + d}),
        ("wel6_q", WELL, 0.01, lambda d: {"rate": RATE + d}),
    ):
        plus = _measured(_run(function_tmpdir / "plus", **perturbed(step)))
        minus = _measured(_run(function_tmpdir / "minus", **perturbed(-step)))
        expected = (plus - minus) / (2.0 * step)
        actual = float(results[name].to_numpy().ravel()[cell[2]])
        assert np.isclose(actual, expected, rtol=1.0e-5, atol=1.0e-9), (
            f"{name}: adjoint {actual:.6e}, finite difference {expected:.6e}"
        )
