"""
Tests the sensitivities of the exchange of UZF cells with the aquifer.

A steady-state row of UZF cells drains to a constant head. One cell's
infiltration, saturated vertical conductivity, potential evapotranspiration,
extinction depth, and surface depression depth are compared with a central
finite difference, for a measure of that cell's exchange and of a head.

Cases:
  - test_sensitivity  : the water table in the band where infiltration is
                        rejected, with infiltration capped at the conductivity,
                        below that band, with the square evapotranspiration
                        form, above the cell top where water discharges to land
                        surface, and the first and last without Newton.
  - test_regime       : each case puts the water table where it says.
  - test_exchange     : the exchange matches MODFLOW's flows, and its head
                        derivative matches a central difference of itself.
  - test_below_land  : a cell below land surface has no infiltration of its own,
                       so no sensitivity to it.
  - test_transient_warns : a transient step is reported as approximate.
"""

import pathlib as pl
import shutil
import sys

import flopy
import h5py
import numpy as np
import pytest

try:
    import mf6adj
except ImportError:
    sys.path.insert(0, str(pl.Path("../").resolve()))
    import mf6adj

from mf6adj.packages import uzf

mf6_bin, lib_name = mf6adj.get_conda_mf6_paths()

NAME = "uzf"
NCOL = 6
# the column of the UZF cell that is perturbed and measured, and of the head
CELL = 2
HEAD_CELL = 3
BASE = {
    "finf": 0.05,
    "vks": 0.5,
    "pet": 0.01,
    "extdp": 2.0,
    "surfdep": 0.5,
    "top": 10.0,
    "chd": 5.0,
    "k": 1.0,
    "gwet": "linear",
    "newton": True,
    "steady": True,
}

# the changes from BASE, and where the water table of the measured cell sits:
# in the band below the cell top where infiltration is rejected, below it, or
# above the cell top
CASES = {
    "reject": ({}, "reject"),
    "vks_cap": ({"finf": 1.0, "vks": 0.4}, "reject"),
    "deep_et": ({"finf": 0.001}, "below"),
    "square": ({"gwet": "square"}, "reject"),
    "seep": ({"top": 9.7, "chd": 9.8, "pet": 1.0e-4, "k": 100.0}, "seep"),
    "reject_no_newton": ({"newton": False}, "reject"),
    "seep_no_newton": (
        {"top": 9.7, "chd": 9.8, "pet": 1.0e-4, "k": 100.0, "newton": False},
        "seep",
    ),
}

# the values perturbed and the step taken
STEPS = {
    "finf": 1.0e-4,
    "vks": 1.0e-4,
    "pet": 1.0e-6,
    "extdp": 1.0e-3,
    "surfdep": 1.0e-3,
}


def _run(ws, **changes):
    """Run the model, with any value of the measured cell changed."""
    p = {**BASE, **changes}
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
        outer_maximum=500,
        outer_dvclose=1.0e-13,
        inner_dvclose=1.0e-14,
    )
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=NAME,
        save_flows=True,
        newtonoptions="NEWTON" if p["newton"] else None,
    )
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=NCOL, delr=100.0, delc=100.0, top=p["top"], botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=9.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=1 if p["newton"] else 0, k=p["k"])
    if not p["steady"]:
        flopy.mf6.ModflowGwfsto(gwf, iconvert=1, sy=0.2, ss=1.0e-5, transient={0: True})
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[(0, 0, 0), p["chd"]]], pname="chd-1"
    )
    packagedata, perioddata = [], []
    for j in range(1, NCOL):
        v = p if j == CELL else BASE
        # flopy writes ivertcon one higher, so -1 is no cell below
        packagedata.append(
            [j - 1, (0, 0, j), 1, -1, v["surfdep"], v["vks"], 0.05, 0.35, 0.3, 4.0]
        )
        perioddata.append([j - 1, v["finf"], v["pet"], v["extdp"], 0.06, 0, 0, 0])
    flopy.mf6.ModflowGwfuzf(
        gwf,
        simulate_et=True,
        linear_gwet=p["gwet"] == "linear",
        square_gwet=p["gwet"] == "square",
        simulate_gwseep=True,
        nuzfcells=NCOL - 1,
        ntrailwaves=7,
        nwavesets=40,
        packagedata=packagedata,
        perioddata={0: perioddata},
        pname="uzf-1",
    )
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


def _flow(ws):
    """Return the measured cell's exchange with the aquifer."""
    cbc = flopy.utils.CellBudgetFile(pl.Path(ws) / f"{NAME}.cbc")
    node = CELL + 1
    return sum(
        float(record["q"])
        for text in ("UZF-GWRCH", "UZF-GWD", "UZF-GWET")
        for record in cbc.get_data(text=text)[0]
        if record["node"] == node
    )


def _head(ws, column=HEAD_CELL):
    return float(
        flopy.utils.HeadFile(pl.Path(ws) / f"{NAME}.hds").get_data()[0, 0, column]
    )


def _solve(ws, measure):
    column = CELL if measure == "flow" else HEAD_CELL
    pm_type = "uzf-1" if measure == "flow" else "head"
    with open(pl.Path(ws) / "pm.dat", "w") as f:
        f.write("begin performance_measure pm\n")
        f.write(f"  1 1 1 1 {column + 1} {pm_type} direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="WARNING", working_directory=str(ws)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    results = adj.solve_adjoint()["pm"]
    adj.finalize()
    return results


@pytest.mark.parametrize("case", CASES)
def test_regime(function_tmpdir, case):
    """Each case puts the measured cell's water table where it says."""
    changes, where = CASES[case]
    p = {**BASE, **changes}
    head = _head(_run(function_tmpdir, **changes), CELL)
    # MODFLOW lowers the top of a land-surface cell by half its depression depth
    celtop = p["top"] - 0.5 * p["surfdep"]
    regime = {
        "reject": celtop - p["surfdep"] < head < celtop,
        "below": head < celtop - p["surfdep"],
        "seep": celtop < head < celtop + p["surfdep"],
    }[where]
    assert regime, f"head {head:.4f} is not in the {where} regime"


@pytest.mark.parametrize("case", CASES)
def test_sensitivity(function_tmpdir, case):
    """The UZF sensitivities match a central finite difference."""
    changes, _ = CASES[case]
    base = _run(function_tmpdir / "base", **changes)
    results = {measure: _solve(base, measure) for measure in ("flow", "head")}
    measured = {"flow": _flow, "head": _head}
    p = {**BASE, **changes}
    for name, step in STEPS.items():
        plus = _run(function_tmpdir / "plus", **{**changes, name: p[name] + step})
        minus = _run(function_tmpdir / "minus", **{**changes, name: p[name] - step})
        for measure, f in measured.items():
            expected = (f(plus) - f(minus)) / (2.0 * step)
            column = CELL
            actual = float(results[measure][f"uzf-1_{name}"].to_numpy().ravel()[column])
            # the differences of a value with no effect are round-off
            assert np.isclose(actual, expected, rtol=1.0e-4, atol=1.0e-5), (
                f"{case}, {measure} measure, {name}: adjoint {actual:.6e}, "
                f"finite difference {expected:.6e}"
            )


@pytest.mark.parametrize("case", ["reject", "seep", "square"])
def test_exchange(function_tmpdir, case):
    """The exchange is MODFLOW's, and its head derivative is its own slope."""
    changes, _ = CASES[case]
    ws = _run(function_tmpdir, **changes)
    _solve(ws, "head")
    with h5py.File(ws / "fwd.hd5", "r") as hf:
        group = hf["solution_kper:00000_kstp:00000"]["uzf-1"]
        assert np.allclose(group["uzf_q"][:], group["simvals"][:], rtol=1.0e-9), (
            "the exchange does not reproduce MODFLOW's flows"
        )

    # the slope of each regime at points across its band, against a central
    # difference of the exchange itself
    p = {**BASE, **changes}
    celtop = p["top"] - 0.5 * p["surfdep"]
    # and densely through the rounding above the extinction depth
    bottom = celtop - p["extdp"]
    h = np.concatenate(
        (
            np.linspace(celtop - 3.0, celtop + p["surfdep"] + 0.2, 400),
            np.linspace(bottom, bottom + 2.0e-3 * p["extdp"], 200),
        )
    )
    n = h.size
    cell = {
        "area": np.full(n, 1.0e4),
        "finf": np.full(n, p["finf"]),
        "vks": np.full(n, p["vks"]),
        "surfdep": np.full(n, p["surfdep"]),
        "celtop": np.full(n, celtop),
        "celbot": np.zeros(n),
        "landtop": np.full(n, celtop),
        "gwpet": np.full(n, p["pet"]),
        "extdp": np.full(n, p["extdp"]),
        "land": np.ones(n, dtype=bool),
        "seep": np.ones(n, dtype=bool),
        "gwet": np.full(n, 1 if p["gwet"] == "linear" else 2),
        "active": np.ones(n, dtype=bool),
    }
    dh = 1.0e-7
    terms = uzf.exchange(h, cell, steady=True)
    expected = (
        uzf.exchange(h + dh, cell, steady=True)["q"]
        - uzf.exchange(h - dh, cell, steady=True)["q"]
    ) / (2.0 * dh)
    # a central difference across a corner is not a slope, so drop the points
    # within a step of one
    corners = np.array(
        [
            celtop - p["surfdep"],
            celtop,
            celtop + p["surfdep"],
            bottom,
            bottom + uzf.LINEAR_ET_ROUNDING * p["extdp"],
            bottom + uzf.SQUARE_ET_ROUNDING * p["extdp"],
        ]
    )
    smooth = np.min(np.abs(h[:, None] - corners[None, :]), axis=1) > 2.0 * dh
    assert np.allclose(terms["h"][smooth], expected[smooth], rtol=1.0e-5, atol=1.0e-4)


def test_below_land():
    """MODFLOW ignores the infiltration of a cell below land surface."""
    n = 3
    cell = {
        "area": np.full(n, 1.0e4),
        "finf": np.zeros(n),
        "vks": np.full(n, 0.5),
        "surfdep": np.full(n, 0.5),
        "celtop": np.full(n, 9.75),
        "celbot": np.zeros(n),
        "landtop": np.full(n, 9.75),
        "gwpet": np.zeros(n),
        "extdp": np.full(n, 2.0),
        "land": np.zeros(n, dtype=bool),
        "seep": np.ones(n, dtype=bool),
        "gwet": np.ones(n, dtype=int),
        "active": np.ones(n, dtype=bool),
    }
    terms = uzf.exchange(np.array([5.0, 9.5, 9.9]), cell, steady=True)
    for name in ("q", "h", *uzf.PARAMETERS):
        assert np.all(terms[name] == 0.0), f"{name}: {terms[name]}"


def test_transient_warns(function_tmpdir, caplog):
    """Transient recharge is taken from the forward run, and that is reported."""
    ws = _run(function_tmpdir, steady=False)
    _solve(ws, "head")
    assert any(
        "UZF package 'uzf-1' routes recharge" in record.message
        for record in caplog.records
    ), "the transient UZF step was not reported"
