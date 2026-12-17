"""
Tests the sensitivities of a drain or river that is not connected to the aquifer.

A drain whose cell head is below its elevation carries no flow, so its
elevation and conductance have no effect. A river whose cell head is below its
bottom leaks at its conductance times its stage less its bottom, whatever the
head. A boundary in a constant-head cell carries no flow. Each is compared
with the same boundary connected, against a finite-difference derivative of the
boundary's flow and of a head.

Cases:
  - test_boundary_sensitivity : conductance and elevation or stage
                                sensitivities of a drain below its elevation, a
                                river above a head below its bottom, and the
                                same two connected, with and without an
                                auxiliary multiplier, the connected two given
                                no conductance, and the connected two in a
                                constant-head cell, match a finite difference.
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

NAME = "bnd"
NCOL = 10
BOUNDARY = (0, 0, 0)
CONSTANT_HEAD = (0, 0, NCOL - 1)
HEAD_CELL = (0, 0, 3)
COND = 5.0
STAGE = 9.8

# boundary type, the value that sets whether it is connected, the auxiliary
# multiplier on its conductance, if any, its conductance, and its cell
CASES = {
    "drain_off": ("drn", 9.5, None, COND, BOUNDARY),
    "drain_on": ("drn", 7.0, None, COND, BOUNDARY),
    "river_perched": ("riv", 9.5, None, COND, BOUNDARY),
    "river_connected": ("riv", 5.0, None, COND, BOUNDARY),
    "river_perched_mult": ("riv", 9.5, 2.0, COND, BOUNDARY),
    "river_connected_mult": ("riv", 5.0, 2.0, COND, BOUNDARY),
    # MODFLOW forms no head term for a boundary given no conductance either
    "drain_on_no_cond": ("drn", 7.0, None, 0.0, BOUNDARY),
    "river_connected_no_cond": ("riv", 5.0, None, 0.0, BOUNDARY),
    # nor any term for a boundary in a constant-head cell
    "drain_constant_head": ("drn", 7.0, None, COND, CONSTANT_HEAD),
    "river_constant_head": ("riv", 5.0, None, COND, CONSTANT_HEAD),
}


def _run(ws, kind, value, mult=None, cond=COND, cell=BOUNDARY, level=None):
    """Run a steady-state model with a well and one drain or river.

    ``value`` is the drain elevation or the river bottom; ``level`` overrides
    the drain elevation or the river stage.
    """
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    sim = flopy.mf6.MFSimulation(sim_name=NAME, sim_ws=str(ws), exe_name=mf6_bin)
    flopy.mf6.ModflowTdis(sim)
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
    aux = {} if mult is None else {"auxiliary": ["mult"], "auxmultname": "mult"}
    extra = [] if mult is None else [mult]
    if kind == "drn":
        elev = value if level is None else level
        flopy.mf6.ModflowGwfdrn(
            gwf,
            stress_period_data=[[cell, elev, cond, *extra]],
            pname="bnd-1",
            **aux,
        )
    else:
        stage = STAGE if level is None else level
        flopy.mf6.ModflowGwfriv(
            gwf,
            stress_period_data=[[cell, stage, cond, value, *extra]],
            pname="bnd-1",
            **aux,
        )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[CONSTANT_HEAD, 9.0]], pname="chd-1"
    )
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[(0, 0, 4), -20.0]], pname="wel-1")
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


def _boundary_flow(ws, kind):
    cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / f"{NAME}.cbc")
    return float(cbc.get_data(text=kind.upper())[0]["q"].sum())


def _head(ws):
    return float(
        flopy.utils.HeadFile(pl.Path(ws) / f"{NAME}.hds").get_data()[HEAD_CELL]
    )


@pytest.mark.parametrize("measure", ["flow", "head"])
@pytest.mark.parametrize("case", CASES)
def test_boundary_sensitivity(function_tmpdir, case, measure):
    """The boundary's own sensitivities match a finite difference."""
    kind, value, mult, cond, cell = CASES[case]
    level_name = "elev" if kind == "drn" else "stage"
    level = value if kind == "drn" else STAGE
    ws = _run(function_tmpdir / "base", kind, value, mult, cond, cell)

    k, i, j = cell if measure == "flow" else HEAD_CELL
    pm_type = "bnd-1" if measure == "flow" else "head"
    with open(ws / "pm.dat", "w") as f:
        f.write("begin performance_measure pm\n")
        f.write(f"  1 1 {k + 1} {i + 1} {j + 1} {pm_type} direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="ERROR", working_directory=str(ws)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()["pm"]
    adj.finalize()

    def measured(ws):
        return _boundary_flow(ws, kind) if measure == "flow" else _head(ws)

    step = 0.005
    for name, perturbed in (
        ("cond", lambda d: {"cond": cond + d, "cell": cell}),
        (level_name, lambda d: {"cond": cond, "cell": cell, "level": level + d}),
    ):
        plus = _run(function_tmpdir / "plus", kind, value, mult, **perturbed(step))
        if name == "cond" and cond == 0.0:
            # MODFLOW refuses a negative conductance, so the difference is
            # taken to one side, to second order
            twice = _run(
                function_tmpdir / "twice", kind, value, mult, **perturbed(2.0 * step)
            )
            expected = (
                -3.0 * measured(ws) + 4.0 * measured(plus) - measured(twice)
            ) / (2.0 * step)
        else:
            minus = _run(
                function_tmpdir / "minus", kind, value, mult, **perturbed(-step)
            )
            expected = (measured(plus) - measured(minus)) / (2.0 * step)
        actual = float(results[f"bnd-1_{name}"].to_numpy().ravel()[cell[2]])
        assert np.isclose(actual, expected, rtol=1.0e-5, atol=1.0e-9), (
            f"{case}, {measure} measure, {name}: adjoint {actual:.6e}, "
            f"finite difference {expected:.6e}"
        )
