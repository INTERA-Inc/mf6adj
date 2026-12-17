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
                       a positive and a negative depth, with an auxiliary
                       multiplier, with no conductance, below the band,
                       above it, and in a constant-head cell, where the drain
                       carries no flow.
  - test_in_band     : each in-band case does sit inside the band.
  - test_scaling     : the stored scaling form, factor, and head derivative
                       match MODFLOW's terms, with the cubic form under Newton
                       and the linear one without.
  - test_no_newton_warns : without Newton the matrix lacks how the scaling
                           follows the head, and that is reported; under Newton
                           it is not.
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

from mf6adj.packages.head_dependent import drain_depth_hcof, drain_depth_scaling

mf6_bin, lib_name = mf6adj.get_conda_mf6_paths()

NAME = "ddrn"
NCOL = 10
DRAIN = (0, 0, 0)
CONSTANT_HEAD = (0, 0, NCOL - 1)
WELL = (0, 0, 4)
HEAD_CELL = (0, 0, 3)
COND = 5.0
RATE = -20.0

# drain elevation, drainage depth, where the head sits against the band, and
# the auxiliary multiplier, if any, conductance, and cell
CASES = {
    "band_bottom": (7.6, 1.0, "in", None, COND, DRAIN),
    "band_middle": (7.0, 1.0, "in", None, COND, DRAIN),
    "band_negative_depth": (8.2, -1.0, "in", None, COND, DRAIN),
    "band_multiplier": (7.0, 1.0, "in", 2.0, COND, DRAIN),
    # no head term either, but the drain still has a conductance sensitivity
    "band_no_cond": (9.5, -2.0, "in", None, 0.0, DRAIN),
    "below_band": (8.5, 1.0, "below", None, COND, DRAIN),
    "above_band": (5.0, 1.0, "above", None, COND, DRAIN),
    # MODFLOW forms no terms for a drain in a constant-head cell
    "constant_head": (8.5, 1.0, "in", None, COND, CONSTANT_HEAD),
}


def _run(ws, elev, depth, mult=None, cond=COND, cell=DRAIN, rate=RATE, newton=True):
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
    aux = ["depth"] if mult is None else ["depth", "mult"]
    flopy.mf6.ModflowGwfdrn(
        gwf,
        auxiliary=aux,
        auxdepthname="depth",
        auxmultname=None if mult is None else "mult",
        stress_period_data=[
            [cell, elev, cond, depth, *([] if mult is None else [mult])]
        ],
        pname="drn-1",
    )
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[CONSTANT_HEAD, 9.0]], pname="chd-1"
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


def _solve(ws, measure, cell=DRAIN):
    k, i, j = cell if measure == "flow" else HEAD_CELL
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
    elev, depth, where, mult, cond, cell = CASES[case]
    head = _head(_run(function_tmpdir, elev, depth, mult, cond, cell), cell)
    bot, top = min(elev, elev + depth), max(elev, elev + depth)
    assert {"in": bot < head < top, "below": head < bot, "above": head > top}[where], (
        f"head {head:.4f} is not {where} the band from {bot} to {top}"
    )


@pytest.mark.parametrize("measure", ["flow", "head"])
@pytest.mark.parametrize("case", CASES)
def test_sensitivity(function_tmpdir, case, measure):
    """The drain and well sensitivities match a finite difference."""
    elev, depth, _, mult, cond, cell = CASES[case]
    base = _run(function_tmpdir / "base", elev, depth, mult, cond, cell)
    results = _solve(base, measure, cell)

    def measured(ws):
        return _drain_flow(ws) if measure == "flow" else _head(ws)

    for name, column, step, perturbed in (
        ("drn-1_cond", cell[2], 0.005, lambda d: {"cond": cond + d}),
        ("drn-1_elev", cell[2], 0.001, lambda d: {"elev": elev + d}),
        ("wel6_q", WELL[2], 0.01, lambda d: {"rate": RATE + d}),
    ):
        args = {"elev": elev, "depth": depth, "mult": mult, "cond": cond, "cell": cell}
        plus = _run(function_tmpdir / "plus", **{**args, **perturbed(step)})
        if name == "drn-1_cond" and cond == 0.0:
            # MODFLOW refuses a negative conductance, so the difference is
            # taken to one side, to second order
            twice = _run(function_tmpdir / "twice", **{**args, **perturbed(2 * step)})
            expected = (
                -3.0 * measured(base) + 4.0 * measured(plus) - measured(twice)
            ) / (2.0 * step)
        else:
            minus = _run(function_tmpdir / "minus", **{**args, **perturbed(-step)})
            expected = (measured(plus) - measured(minus)) / (2.0 * step)
        actual = float(results[name].to_numpy().ravel()[column])
        assert np.isclose(actual, expected, rtol=1.0e-5, atol=1.0e-9), (
            f"{case}, {measure} measure, {name}: adjoint {actual:.6e}, "
            f"finite difference {expected:.6e}"
        )


@pytest.mark.parametrize("newton", [True, False])
def test_scaling(function_tmpdir, newton):
    """The stored form, factor, and head derivative match MODFLOW's terms.

    Without Newton the adjoint is approximate, so the linear form is checked
    here rather than against a finite difference of the measure.
    """
    elev, depth, _, mult, cond, _ = CASES["band_multiplier"]
    ws = _run(function_tmpdir, elev, depth, mult, cond, newton=newton)
    _solve(ws, "head")
    with h5py.File(ws / "fwd.hd5", "r") as hf:
        group = hf["solution_kper:00000_kstp:00000"]["drn-1"]
        head = hf["solution_kper:00000_kstp:00000"]["head"][:]
        cubic = bool(group["icubic_scaling"][0])
        assert cubic == newton, "the stored scaling form is not MODFLOW's"
        hcof = group["hcof"][:]
        node = group["nodelist"][0] - 1
        cond_applied = cond * mult

        def flow(h):
            bot, factor, _ = drain_depth_scaling(h, elev, depth, cubic)
            return factor * cond_applied * (bot - h)

        _, factor, _ = drain_depth_scaling(head[node], elev, depth, cubic)
        assert np.isclose(-hcof[0], factor * cond_applied, rtol=1.0e-12), (
            f"scaling factor {factor:.12f} does not reproduce MODFLOW's hcof"
        )
        dh = 1.0e-6
        expected = (flow(head[node] + dh) - flow(head[node] - dh)) / (2.0 * dh)
        actual = drain_depth_hcof(group, hcof, head)[0]
        assert np.isclose(actual, expected, rtol=1.0e-7), (
            f"head derivative {actual:.10e}, central difference {expected:.10e}"
        )


@pytest.mark.parametrize("newton", [True, False])
def test_no_newton_warns(function_tmpdir, caplog, newton):
    """Only without Newton is the drain reported as approximate."""
    elev, depth, *_ = CASES["band_middle"]
    ws = _run(function_tmpdir, elev, depth, newton=newton)
    _solve(ws, "head")
    warned = any("drainage depth" in record.message for record in caplog.records)
    assert warned != newton, (
        "an exact model was reported as approximate"
        if newton
        else "the drain with a drainage depth was not reported"
    )
