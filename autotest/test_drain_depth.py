"""
Tests the sensitivities of a drain with a drainage depth.

MODFLOW 6 scales the flow of a drain given a drainage depth (AUXDEPTHNAME) by a
factor of the head that rises from zero to one over the depth. A steady-state
model with confined cells, a pumping well, and one such drain is run under the
Newton-Raphson formulation, and the drain's conductance and elevation
sensitivities and the well's rate sensitivity are compared with a central
finite difference, for a measure of the drain flow and of a head.

Cases:
  - test_sensitivity : the head in the band near its bottom and its middle, with
                       a positive and a negative depth, below the band, and
                       above it.
  - test_in_band     : each in-band case does sit inside the band.
  - test_no_newton_warns : without Newton the matrix lacks how the scaling
                           follows the head, and that is reported.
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

NAME = "ddrn"
NCOL = 10
DRAIN = (0, 0, 0)
WELL = (0, 0, 4)
HEAD_CELL = (0, 0, 3)
COND = 5.0
RATE = -20.0

# drain elevation and drainage depth, and where the head sits against the band
CASES = {
    "band_bottom": (7.6, 1.0, "in"),
    "band_middle": (7.0, 1.0, "in"),
    "band_negative_depth": (8.2, -1.0, "in"),
    "below_band": (8.5, 1.0, "below"),
    "above_band": (5.0, 1.0, "above"),
}


def _run(ws, elev, depth, cond=COND, rate=RATE, newton=True):
    """Run a steady-state model with a well and one drain with a depth."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    sim = flopy.mf6.MFSimulation(sim_name=NAME, sim_ws=str(ws), exe_name=mf6_bin)
    flopy.mf6.ModflowTdis(sim)
    flopy.mf6.ModflowIms(
        sim,
        complexity="moderate" if newton else "simple",
        linear_acceleration="bicgstab",
        outer_maximum=500,
        outer_dvclose=1.0e-13,
        inner_dvclose=1.0e-14,
    )
    gwf = flopy.mf6.ModflowGwf(
        sim, modelname=NAME, save_flows=True, newtonoptions="NEWTON" if newton else None
    )
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=NCOL, delr=100.0, delc=100.0, top=10.0, botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=9.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=10.0)
    flopy.mf6.ModflowGwfdrn(
        gwf,
        auxiliary=["depth"],
        auxdepthname="depth",
        stress_period_data=[[DRAIN, elev, cond, depth]],
        pname="drn-1",
    )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[(0, 0, NCOL - 1), 9.0]], pname="chd-1"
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


def _drain_flow(ws):
    cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / f"{NAME}.cbc")
    return float(cbc.get_data(text="DRN")[0]["q"].sum())


def _head(ws, cell=HEAD_CELL):
    return float(flopy.utils.HeadFile(pl.Path(ws) / f"{NAME}.hds").get_data()[cell])


def _solve(ws, measure):
    k, i, j = DRAIN if measure == "flow" else HEAD_CELL
    pm_type = "drn-1" if measure == "flow" else "head"
    with open(pl.Path(ws) / "pm.dat", "w") as f:
        f.write("begin performance_measure pm\n")
        f.write(f"  1 1 {k + 1} {i + 1} {j + 1} {pm_type} direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="WARNING", working_directory=str(ws)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()["pm"]
    adj.finalize()
    return results


@pytest.mark.parametrize("case", CASES)
def test_in_band(function_tmpdir, case):
    """Each case puts the head where it says, so the cases are not vacuous."""
    elev, depth, where = CASES[case]
    head = _head(_run(function_tmpdir, elev, depth), DRAIN)
    bot, top = min(elev, elev + depth), max(elev, elev + depth)
    assert {"in": bot < head < top, "below": head < bot, "above": head > top}[where], (
        f"head {head:.4f} is not {where} the band from {bot} to {top}"
    )


@pytest.mark.parametrize("measure", ["flow", "head"])
@pytest.mark.parametrize("case", CASES)
def test_sensitivity(function_tmpdir, case, measure):
    """The drain and well sensitivities match a finite difference."""
    elev, depth, _ = CASES[case]
    results = _solve(_run(function_tmpdir / "base", elev, depth), measure)

    def measured(ws):
        return _drain_flow(ws) if measure == "flow" else _head(ws)

    for name, column, step, perturbed in (
        ("drn-1_cond", DRAIN[2], 0.005, lambda d: {"cond": COND + d}),
        ("drn-1_elev", DRAIN[2], 0.001, lambda d: {"elev": elev + d}),
        ("wel6_q", WELL[2], 0.01, lambda d: {"rate": RATE + d}),
    ):
        args = {"elev": elev, "depth": depth}
        plus = _run(function_tmpdir / "plus", **{**args, **perturbed(step)})
        minus = _run(function_tmpdir / "minus", **{**args, **perturbed(-step)})
        expected = (measured(plus) - measured(minus)) / (2.0 * step)
        actual = float(results[name].to_numpy().ravel()[column])
        assert np.isclose(actual, expected, rtol=1.0e-5, atol=1.0e-9), (
            f"{case}, {measure} measure, {name}: adjoint {actual:.6e}, "
            f"finite difference {expected:.6e}"
        )


def test_no_newton_warns(function_tmpdir, caplog):
    """Without Newton the matrix lacks the scaling's head term, and that is reported."""
    elev, depth, _ = CASES["band_middle"]
    ws = _run(function_tmpdir, elev, depth, newton=False)
    _solve(ws, "head")
    assert any("drainage depth" in record.message for record in caplog.records), (
        "the drain with a drainage depth was not reported"
    )
