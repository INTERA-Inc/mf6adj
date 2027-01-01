"""
Tests for lake (LAK) performance measures and the solution-coupling check.

Builds a small two-layer model with an embedded lake, so the lake sensitivities
can be compared against an equivalent GHB representation of the same boundary.

Cases:
  - lak_perfmeas    : a lak6 performance measure solves and returns stage and
                      conductance sensitivities.
  - lak_matches_ghb : lake sensitivities match a GHB boundary with the same
                      stage and conductance.
  - duplicate_bnd   : two boundaries in one cell accumulate rather than
                      overwrite.
  - maw_accepted    : a model with both a lake and a multi-aquifer well
                      to the solution matrix.
  - lak_total_deriv : a free lake stage reproduces a finite-difference total
                      derivative.
  - unconverged     : a time step the flow model does not converge in is
                      reported; a converged run is not.
  - two_lakes       : each lake gets its own connections and surface area, and
                      both reproduce a finite-difference total derivative.
  - stage_switches  : a lake that is free in one period and constant in another
                      does not carry lake state between time steps.
  - multi_period    : a lake free through several periods reproduces a
                      finite-difference total derivative, exercising the lake
                      storage carried backward in time.
  - outlets         : a lake with a specified, Manning, or weir outlet
                      reproduces a finite-difference total derivative.
  - table_lake      : a lake with a stage-volume-area table stores against the
                      table rather than its connection areas.
  - instantaneous   : over one step an instantaneous measure matches a direct
                      one, so the lake keeps its storage on the diagonal.
  - steady_lake     : a steady free lake must pass its inflow straight through,
                      so that measure is insensitive to everything.
  - two_packages    : two lake packages in one model keep their own stages and
                      their own columns in the bordered system.
  - perched         : a lake perched over a partially saturated aquifer leaks
                      at a rate the head cannot change.
  - disv            : the same lake on a vertex grid gives the same answer as
                      on a structured one.
  - disu            : a lake on an unstructured grid reproduces a
                      finite-difference total derivative.
  - open_lake       : a lake whose conductance or storage follows its stage -
                      horizontal connections into convertible cells, losing and
                      gaining, a surface depression, a cell above the stage -
                      reproduces a finite-difference total derivative.
  - open_constant   : the stage sensitivity of a constant-stage lake carries
                      the same terms.
  - dried_open_lake : a lake dried to the bottom of its connections is named in
                      the conditioning report rather than stopping the run.
"""

import pathlib as pl
import shutil
import sys

import flopy
import h5py
import modflowapi
import numpy as np
import pytest

try:
    import mf6adj
except ImportError:
    sys.path.insert(0, str(pl.Path("../").resolve()))
    import mf6adj

mf6_bin, lib_name = mf6adj.get_conda_mf6_paths()

NLAY, NROW, NCOL = 2, 8, 8
DELRC = 100.0
LAKE_ROWS = (2, 3)
LAKE_COLS = (2, 3)
LAKE_STAGE = 9.0
STRT = 12.0
BEDLEAK = 0.1
WELL_CELL = (1, 6, 6)
WELL_RATE = -500.0


def _lake_cells():
    """Return the layer-1 cells the lake occupies."""
    cells = []
    for i in LAKE_ROWS:
        for j in LAKE_COLS:
            cells.append((0, i, j))
    return cells


def _lak_conductances(ws):
    """Return the connection conductances MODFLOW computed for the lake."""
    mf6 = modflowapi.ModflowApi(str(lib_name), working_directory=str(ws))
    mf6.initialize()
    mf6.update()
    bound = mf6.get_value(mf6.get_var_address("BOUND", "LK", "LAK-1"))
    mf6.finalize()
    return bound[:, 1].copy()


def _build_model(
    ws, boundary="lak", maw=False, lake_cond=None, constant_stage=True, well_rate=None
):
    """Build a two-layer model whose lake is either LAK, GHB, or absent."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    # a free lake stage needs a transient run: the stage responds to what the
    # lake gains or loses over the time step
    steady = constant_stage
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0 if steady else 100.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim, outer_dvclose=1e-9, inner_dvclose=1e-10, outer_maximum=500
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)

    # the lake replaces the top-layer cells it occupies; the GHB variant keeps
    # the same active grid so the two models are otherwise identical
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for k, i, j in _lake_cells():
        idomain[k, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    # confined, so the flow equations are linear and the lake and GHB
    # representations can be compared term by term
    flopy.mf6.ModflowGwfnpf(
        gwf, k=10.0, k33=1.0, icelltype=0, save_specific_discharge=True
    )
    if steady:
        flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, steady_state={0: True})
    else:
        flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})

    # a gradient across the model so the lake exchanges water
    ghb_spd = []
    for k in range(NLAY):
        for i in range(NROW):
            ghb_spd.append([(k, i, 0), STRT + 0.5, 1000.0])
            ghb_spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=ghb_spd, pname="ghb-edge")

    rate = WELL_RATE if well_rate is None else well_rate
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[WELL_CELL, rate]], pname="wel-1")

    if boundary == "lak":
        # one vertical connection per lake cell, into the layer below
        connectiondata = []
        for iconn, (_, i, j) in enumerate(_lake_cells()):
            connectiondata.append(
                [0, iconn, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
            )
        flopy.mf6.ModflowGwflak(
            gwf,
            nlakes=1,
            noutlets=0,
            ntables=0,
            packagedata=[[0, LAKE_STAGE, len(connectiondata)]],
            connectiondata=connectiondata,
            # a constant stage keeps the lake from adjusting to zero net
            # leakage in steady state, and makes it directly comparable to GHB
            perioddata={0: [[0, "status", "constant"]]} if constant_stage else None,
            pname="lak-1",
        )
    elif boundary == "ghb":
        # the same boundary written as GHB: bhead is the lake stage and the
        # conductance is what MODFLOW computed for each lake connection
        spd = [
            [(1, i, j), LAKE_STAGE, lake_cond[iconn]]
            for iconn, (_, i, j) in enumerate(_lake_cells())
        ]
        flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-lake")

    if maw:
        flopy.mf6.ModflowGwfmaw(
            gwf,
            nmawwells=1,
            packagedata=[[0, 0.5, -10.0, 10.0, "thiem", 1]],
            connectiondata=[[0, 0, (1, 5, 2), 10.0, -10.0, 0.0, 0.0]],
            perioddata={0: [[0, "rate", -100.0]]},
            pname="maw-1",
        )

    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord="lk.hds",
        budget_filerecord="lk.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )
    sim.write_simulation(silent=True)
    return sim, gwf


def _run(sim):
    """Run the forward model and fail if it did not converge."""
    success, _ = sim.run_simulation(silent=True)
    assert success, f"the forward run in {sim.sim_path} did not converge"


def _write_adj(ws, cells, pm_type, name="pm", weight=1.0):
    """Write a direct performance measure over the given zero-based cells."""
    path = pl.Path(ws) / "test.adj"
    with open(path, "w") as f:
        f.write(f"begin performance_measure {name}\n")
        for k, i, j in cells:
            f.write(f"1 1 {k + 1} {i + 1} {j + 1} {pm_type} direct {weight} -1.0e+30\n")
        f.write("end performance_measure\n")
    return path


def _measure_value(ws, package):
    """Return the measure value mf6adj saw: the package flux it summed."""
    path = sorted(pl.Path(ws).glob("lk_*.hd5"))[-1]
    with h5py.File(path, "r") as hf:
        key = [k for k in hf if k.startswith("solution_")][-1]
        return float(np.sum(hf[key][package]["simvals"][:]))


def _solve(ws, adj_file):
    """Run the forward and adjoint solves and return the sensitivity frames."""
    adj = mf6adj.Mf6Adj(
        adj_file.name, str(lib_name), logging_level="WARNING", working_directory=str(ws)
    )
    adj.solve_forward_model()
    dfs = adj.solve_adjoint()
    adj.finalize()
    return dfs


def test_lak_perfmeas(function_tmpdir):
    ws = function_tmpdir / "lak"
    sim, _ = _build_model(ws, boundary="lak")
    _run(sim)

    cells = [(1, i, j) for _, i, j in _lake_cells()]
    dfs = _solve(ws, _write_adj(ws, cells, "lak-1", name="lakegw"))

    df = dfs["lakegw"]
    for column in ("lak-1_stage", "lak-1_cond", "k11", "wel6_q"):
        assert column in df.columns, f"'{column}' missing from {list(df.columns)}"

    # the lake exchange responds to the pumping well and to the conductivity
    assert np.all(np.isfinite(df["wel6_q"].values))
    assert np.abs(df["wel6_q"].values).max() > 0.0
    assert np.abs(df["lak-1_cond"].values).max() > 0.0


def test_lak_matches_ghb(function_tmpdir):
    """A lake and a GHB with the same stage and conductance give the same result."""
    ws_lak = function_tmpdir / "lak"
    sim_lak, _ = _build_model(ws_lak, boundary="lak")
    _run(sim_lak)

    ws_ghb = function_tmpdir / "ghb"
    sim_ghb, _ = _build_model(
        ws_ghb, boundary="ghb", lake_cond=_lak_conductances(ws_lak)
    )
    _run(sim_ghb)

    # the two models must reach the same heads before the sensitivities can be
    # compared; the lake cells themselves are inactive in the LAK model
    h_lak = flopy.utils.HeadFile(ws_lak / "lk.hds").get_data()
    h_ghb = flopy.utils.HeadFile(ws_ghb / "lk.hds").get_data()
    assert np.allclose(h_lak[1], h_ghb[1], atol=1e-6), (
        f"layer-2 heads differ by up to {np.abs(h_lak[1] - h_ghb[1]).max()}"
    )

    cells = [(1, i, j) for _, i, j in _lake_cells()]
    lak = _solve(ws_lak, _write_adj(ws_lak, cells, "lak-1", name="pm"))["pm"]
    ghb = _solve(ws_ghb, _write_adj(ws_ghb, cells, "ghb-lake", name="pm"))["pm"]

    for lak_col, ghb_col in (
        ("wel6_q", "wel6_q"),
        ("k11", "k11"),
        ("lak-1_stage", "ghb-lake_bhead"),
        ("lak-1_cond", "ghb-lake_cond"),
    ):
        assert np.allclose(lak[lak_col].values, ghb[ghb_col].values, atol=1e-8), (
            f"'{lak_col}' differs from '{ghb_col}' by up to "
            f"{np.abs(lak[lak_col].values - ghb[ghb_col].values).max()}"
        )


def test_duplicate_boundary_accumulates(function_tmpdir):
    """Two boundaries in one cell contribute as much as one of twice the size.

    Splitting a boundary into two halves in the same cell is physically the same
    boundary, so both models must return the same sensitivities.
    """
    cell = (1, 5, 3)
    cond = 400.0

    def build(ws, entries):
        sim, gwf = _build_model(ws, boundary="none")
        flopy.mf6.ModflowGwfghb(gwf, stress_period_data=entries, pname="ghb-dup")
        sim.write_simulation(silent=True)
        _run(sim)
        return _solve(ws, _write_adj(ws, [cell], "ghb-dup", name="pm"))["pm"]

    ws_split = function_tmpdir / "split"
    split = build(ws_split, [[cell, LAKE_STAGE, cond / 2.0]] * 2)

    ws_whole = function_tmpdir / "whole"
    whole = build(ws_whole, [[cell, LAKE_STAGE, cond]])

    # the split cell sees the same total conductance, so the head-side terms
    # match exactly
    for column in ("ghb-dup_bhead", "wel6_q"):
        assert np.allclose(split[column].values, whole[column].values, atol=1e-8), (
            f"'{column}' differs by up to "
            f"{np.abs(split[column].values - whole[column].values).max()}"
        )

    # the conductance derivative is per boundary, so perturbing each of two
    # halves moves the measure twice as much as perturbing the single boundary
    assert np.allclose(
        split["ghb-dup_cond"].values, 2.0 * whole["ghb-dup_cond"].values, atol=1e-8
    ), "the two boundaries in the shared cell did not both contribute"


def test_maw_accepted(function_tmpdir):
    """A lake and a multi-aquifer well in one model are both carried."""
    ws = function_tmpdir / "maw"
    sim, _ = _build_model(ws, boundary="lak", maw=True)
    _run(sim)

    adj_file = _write_adj(ws, [(1, 4, 4)], "head", name="h")
    adj = mf6adj.Mf6Adj(
        adj_file.name,
        str(lib_name),
        logging_level="WARNING",
        working_directory=str(ws),
    )
    adj.solve_forward_model()
    df = adj.solve_adjoint()
    adj.finalize()
    assert np.isfinite(df["h"]["k11"].values).all()


def test_lak_total_derivative(function_tmpdir):
    """The lake sensitivity matches a finite-difference total derivative.

    A lake whose stage is free to move responds to pumping twice: the heads
    beneath it fall, and the stage falls with them. Solving the lake water
    balance with the flow equations captures both.
    """
    dq = -5.0  # small enough to stay in the linear range

    def exchange(rate):
        ws = function_tmpdir / f"q{abs(rate):.0f}"
        sim, _ = _build_model(ws, boundary="lak", constant_stage=False, well_rate=rate)
        _run(sim)
        budget = flopy.utils.CellBudgetFile(ws / "lk.cbc")
        records = budget.get_data(text="LAK", kstpkper=(0, 0))
        return float(np.sum(records[0]["q"])), ws

    base, ws_base = exchange(WELL_RATE)
    perturbed, _ = exchange(WELL_RATE + dq)
    finite_difference = (perturbed - base) / dq

    cells = [(1, i, j) for _, i, j in _lake_cells()]
    _solve(ws_base, _write_adj(ws_base, cells, "lak-1", name="pm"))
    # read the full-grid array: the lake removes cells from the top layer, so a
    # reduced node number is not the grid index
    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])

    assert np.isclose(adjoint, finite_difference, rtol=1e-6), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


@pytest.mark.parametrize("outer_maximum", [25, 500])
def test_unconverged_run_warns(function_tmpdir, caplog, outer_maximum):
    """A time step the flow model does not converge in is reported.

    The free lake stage needs more than 25 outer iterations, so at that limit
    the time step ends unconverged and its sensitivities are unreliable.
    """
    ws = function_tmpdir / "lak"
    sim, _ = _build_model(ws, boundary="lak", constant_stage=False)
    sim.get_package("ims").outer_maximum = outer_maximum
    sim.write_simulation(silent=True)
    cells = [(1, i, j) for _, i, j in _lake_cells()]
    _solve(ws, _write_adj(ws, cells, "lak-1"))

    messages = [r.message for r in caplog.records if "did not converge" in r.message]
    if outer_maximum == 25:
        assert any("stress period 1, time step 1" in m for m in messages), (
            "the unconverged time step was not reported"
        )
        assert any("in 1 time step," in m for m in messages), (
            "the number of unconverged time steps was not reported"
        )
    else:
        assert not messages, f"a converged run was reported: {messages}"


def test_flux_measure_weight(function_tmpdir):
    """A weighted flux measure scales its sensitivities by that weight."""
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def solve(ws, weight):
        sim, _ = _build_model(ws, boundary="lak")
        _run(sim)
        return _solve(ws, _write_adj(ws, cells, "lak-1", weight=weight))["pm"]

    single = solve(function_tmpdir / "w1", 1.0)
    double = solve(function_tmpdir / "w2", 2.0)

    for column in ("wel6_q", "k11", "lak-1_stage", "lak-1_cond"):
        assert np.allclose(
            double[column].values, 2.0 * single[column].values, atol=1e-8
        ), (
            f"'{column}' is not twice the unweighted result; largest gap "
            f"{np.abs(double[column].values - 2.0 * single[column].values).max()}"
        )


def test_direct_effect_only_for_measured_package(function_tmpdir):
    """A package the measure does not name gets no direct contribution.

    The measure sums the lake flux, so its sensitivity to the edge GHB heads is
    only the adjoint response. Compare it with a finite difference that shifts
    every edge GHB head.
    """
    delta = 1.0e-3
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def run(ws, shift):
        sim, gwf = _build_model(ws, boundary="lak")
        edge = gwf.get_package("ghb-edge")
        spd = [list(record) for record in edge.stress_period_data.get_data(0)]
        edge.stress_period_data = {0: [[tuple(r[0]), r[1] + shift, r[2]] for r in spd]}
        sim.write_simulation(silent=True)
        _run(sim)
        df = _solve(ws, _write_adj(ws, cells, "lak-1"))["pm"]
        return df, _measure_value(ws, "lak-1")

    base, value = run(function_tmpdir / "base", 0.0)
    _, shifted = run(function_tmpdir / "shift", delta)

    finite_difference = (shifted - value) / delta
    adjoint = float(np.sum(base["ghb-edge_bhead"].values))

    assert np.isclose(adjoint, finite_difference, rtol=1e-3), (
        f"adjoint {adjoint:.6e} does not match the finite difference "
        f"{finite_difference:.6e}"
    )


def _build_two_lakes(ws, well_rate):
    """Build a model with two separate lakes, each of two cells."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    cells = {0: [(2, 2), (2, 3)], 1: [(5, 5), (5, 6)]}
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim, outer_dvclose=1e-11, inner_dvclose=1e-12, outer_maximum=500
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for lake in cells.values():
        for i, j in lake:
            idomain[0, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=9.5)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i, 0), 9.7, 1000.0])
            spd.append([(k, i, NCOL - 1), 9.3, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data=[[WELL_CELL, well_rate]], pname="wel-1"
    )
    pkgdata, conn = [], []
    for ilak, lake in cells.items():
        pkgdata.append([ilak, 9.4, len(lake)])
        for n, (i, j) in enumerate(lake):
            conn.append([ilak, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0])
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=2,
        noutlets=0,
        ntables=0,
        packagedata=pkgdata,
        connectiondata=conn,
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    _run(sim)
    return sim, cells


def test_two_lakes(function_tmpdir):
    """Two lakes each get their own connections, surface area, and sensitivity."""
    dq = -5.0
    cells = {0: [(2, 2), (2, 3)], 1: [(5, 5), (5, 6)]}
    measured = [(1, i, j) for lake in cells.values() for i, j in lake]

    def exchange(ws, rate):
        _build_two_lakes(ws, rate)
        _solve(ws, _write_adj(ws, measured, "lak-1", name="pm"))
        return _measure_value(ws, "lak-1")

    ws_base = function_tmpdir / "base"
    base = exchange(ws_base, WELL_RATE)
    pert = exchange(function_tmpdir / "pert", WELL_RATE + dq)
    finite_difference = (pert - base) / dq

    # each lake owns two connections of one cell each, so its surface area is
    # twice the cell area rather than the whole package's
    path = sorted(ws_base.glob("lk_*.hd5"))[-1]
    with h5py.File(path, "r") as hf:
        key = [k for k in hf if k.startswith("solution_")][-1]
        area = hf[key]["lak-1"]["lake_surface_area"][:]
        lake_of_conn = hf[key]["lak-1"]["lake_of_conn"][:]
    assert area.shape == (2,), f"expected one area per lake, got {area.shape}"
    assert np.allclose(area, 2.0 * DELRC * DELRC), (
        f"per-lake surface areas are wrong: {area}"
    )
    assert np.array_equal(lake_of_conn, [0, 0, 1, 1]), lake_of_conn

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])
    assert np.isclose(adjoint, finite_difference, rtol=1e-6), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


def _build_switching(ws, well_rate):
    """Three periods with the lake free, then constant, then free again."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=3, perioddata=[(100.0, 1, 1.0)] * 3)
    flopy.mf6.ModflowIms(
        sim, outer_dvclose=1e-11, inner_dvclose=1e-12, outer_maximum=500
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for k, i, j in _lake_cells():
        idomain[k, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i, 0), STRT + 0.5, 1000.0])
            spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data=[[WELL_CELL, well_rate]], pname="wel-1"
    )
    conn = [
        [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
        for n, (_, i, j) in enumerate(_lake_cells())
    ]
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=0,
        packagedata=[[0, LAKE_STAGE, len(conn)]],
        connectiondata=conn,
        perioddata={
            0: [[0, "status", "active"]],
            1: [[0, "status", "constant"]],
            2: [[0, "status", "active"]],
        },
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    _run(sim)
    return ws


def test_stage_switches_between_periods(function_tmpdir):
    """Lake state must not leak across a period where the stage is held fixed.

    The backward sweep meets the free periods either side of a constant one. If
    the constant period passes the later period's lake carry on to the earlier
    one, the earlier period's sensitivities are wrong.
    """
    dq = -5.0
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def measure(ws, rate):
        _build_switching(ws, rate)
        path = pl.Path(ws) / "test.adj"
        with open(path, "w") as f:
            f.write("begin performance_measure pm\n")
            for k, i, j in cells:
                f.write(f"3 1 {k + 1} {i + 1} {j + 1} lak-1 direct 1.0 -1.0e+30\n")
            f.write("end performance_measure\n")
        _solve(ws, path)
        return _measure_value(ws, "lak-1")

    ws_base = function_tmpdir / "base"
    base = measure(ws_base, WELL_RATE)
    pert = measure(function_tmpdir / "pert", WELL_RATE + dq)
    finite_difference = (pert - base) / dq

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])

    assert np.isclose(adjoint, finite_difference, rtol=1e-6), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


def _build_multi_period(ws, well_rate, nper=10):
    """A transient model with the lake stage free in every period."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=[(50.0, 1, 1.0)] * nper)
    flopy.mf6.ModflowIms(
        sim, outer_dvclose=1e-11, inner_dvclose=1e-12, outer_maximum=500
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for k, i, j in _lake_cells():
        idomain[k, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(
        gwf, ss=1e-5, sy=0.2, transient=dict.fromkeys(range(nper), True)
    )
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i, 0), STRT + 0.5, 1000.0])
            spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data={0: [[WELL_CELL, well_rate]]}, pname="wel-1"
    )
    conn = [
        [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
        for n, (_, i, j) in enumerate(_lake_cells())
    ]
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=0,
        packagedata=[[0, LAKE_STAGE, len(conn)]],
        connectiondata=conn,
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    _run(sim)
    return ws


def test_multi_period_carry(function_tmpdir):
    """A lake free through several periods reproduces the total derivative.

    The measure is taken at the last period, so the lake storage has to be
    carried backward through all nine earlier periods. A single-period model
    never exercises that term, and a long chain compounds any error in it.
    """
    dq = -5.0
    nper = 10
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def measure(ws, rate):
        _build_multi_period(ws, rate, nper=nper)
        path = pl.Path(ws) / "test.adj"
        with open(path, "w") as f:
            f.write("begin performance_measure pm\n")
            for k, i, j in cells:
                f.write(f"{nper} 1 {k + 1} {i + 1} {j + 1} lak-1 direct 1.0 -1.0e+30\n")
            f.write("end performance_measure\n")
        _solve(ws, path)
        return _measure_value(ws, "lak-1")

    ws_base = function_tmpdir / "base"
    base = measure(ws_base, WELL_RATE)
    pert = measure(function_tmpdir / "pert", WELL_RATE + dq)
    finite_difference = (pert - base) / dq

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])

    assert np.isclose(adjoint, finite_difference, rtol=1e-6), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


def _build_outlet(ws, well_rate, couttype, invert=9.0):
    """A lake draining through one outlet of the given rating type."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-11,
        inner_dvclose=1e-12,
        outer_maximum=500,
        inner_maximum=300,
        complexity="complex",
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for k, i, j in _lake_cells():
        idomain[k, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i, 0), STRT + 0.5, 1000.0])
            spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data=[[WELL_CELL, well_rate]], pname="wel-1"
    )
    conn = [
        [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
        for n, (_, i, j) in enumerate(_lake_cells())
    ]
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=1,
        ntables=0,
        packagedata=[[0, LAKE_STAGE, len(conn)]],
        connectiondata=conn,
        outlets=[[0, 0, -1, couttype, invert, 100.0, 0.02, 0.01]],
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-15:])
    return ws


@pytest.mark.parametrize("couttype", ["specified", "manning", "weir"])
def test_lak_outlets(function_tmpdir, couttype):
    """A lake outlet's dependence on stage belongs in the lake water balance."""
    dq = -5.0
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def measure(ws, rate):
        _build_outlet(ws, rate, couttype)
        _solve(ws, _write_adj(ws, cells, "lak-1", name="pm"))
        return _measure_value(ws, "lak-1")

    ws_base = function_tmpdir / "base"
    base = measure(ws_base, WELL_RATE)
    pert = measure(function_tmpdir / "pert", WELL_RATE + dq)
    finite_difference = (pert - base) / dq

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])

    assert np.isclose(adjoint, finite_difference, rtol=1e-2), (
        f"{couttype} outlet: adjoint {adjoint:.6e} does not match the "
        f"finite-difference total derivative {finite_difference:.6e}"
    )


def _build_table_lake(ws, well_rate, evaporation=0.005):
    """A lake whose storage and surface follow a stage-volume-area table."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    table = [
        [8.0, 0.0, 20000.0, 20000.0],
        [9.0, 30000.0, 40000.0, 40000.0],
        [10.0, 80000.0, 60000.0, 60000.0],
        [11.0, 150000.0, 80000.0, 80000.0],
    ]
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-11,
        inner_dvclose=1e-12,
        outer_maximum=500,
        complexity="complex",
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for k, i, j in _lake_cells():
        idomain[k, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i, 0), STRT + 0.5, 1000.0])
            spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data=[[WELL_CELL, well_rate]], pname="wel-1"
    )
    conn = [
        [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
        for n, (_, i, j) in enumerate(_lake_cells())
    ]
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=1,
        packagedata=[[0, LAKE_STAGE, len(conn)]],
        connectiondata=conn,
        tables=[[0, "lak_table.txt"]],
        perioddata={0: [[0, "evaporation", evaporation], [0, "rainfall", 0.002]]},
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    with open(ws / "lak_table.txt", "w") as f:
        f.write("begin dimensions\n  nrow 4\n  ncol 4\nend dimensions\n\n")
        f.write("begin table\n")
        for row in table:
            f.write("  " + "  ".join(str(v) for v in row) + "\n")
        f.write("end table\n")
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-12:])
    return ws


def test_table_lake(function_tmpdir):
    """A lake with a table stores against the table, not its connection areas.

    The connection areas total 40000 while the table gives a much larger
    storage against stage, so using the connection areas is badly wrong. The
    lake also rains and evaporates over a surface that grows with stage.
    """
    dq = -5.0
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def measure(ws, rate):
        _build_table_lake(ws, rate)
        _solve(ws, _write_adj(ws, cells, "lak-1", name="pm"))
        return _measure_value(ws, "lak-1")

    ws_base = function_tmpdir / "base"
    base = measure(ws_base, WELL_RATE)
    pert = measure(function_tmpdir / "pert", WELL_RATE + dq)
    finite_difference = (pert - base) / dq

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])

    assert np.isclose(adjoint, finite_difference, rtol=1e-3), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


def _write_adj_form(ws, cells, pm_type, form, kpers, name="pm"):
    """Write a performance measure of a given form over several periods."""
    path = pl.Path(ws) / "test.adj"
    with open(path, "w") as f:
        f.write(f"begin performance_measure {name}\n")
        for kper in kpers:
            for k, i, j in cells:
                f.write(
                    f"{kper} 1 {k + 1} {i + 1} {j + 1} {pm_type} {form} 1.0 -1.0e+30\n"
                )
        f.write("end performance_measure\n")
    return path


def test_instantaneous_measure_with_lake(function_tmpdir):
    """An instantaneous measure keeps the lake storage, and drops only the carry.

    Over a single transient step there is no later step to carry anything from,
    and the instantaneous average is over that one step, so an instantaneous
    measure has to return exactly what a direct one does. It only does that if
    the lake keeps its storage on the diagonal, which belongs to the step
    itself rather than to the link between steps.
    """
    cells = [(1, i, j) for _, i, j in _lake_cells()]

    def solve(ws, form):
        sim, _ = _build_model(ws, boundary="lak", constant_stage=False)
        _run(sim)
        return _solve(ws, _write_adj_form(ws, cells, "lak-1", form, [1]))["pm"]

    direct = solve(function_tmpdir / "direct", "direct")
    instantaneous = solve(function_tmpdir / "inst", "instantaneous")

    for column in ("wel6_q", "k11", "lak-1_stage"):
        assert np.allclose(
            instantaneous[column].values, direct[column].values, rtol=1e-8
        ), (
            f"'{column}' differs between an instantaneous and a direct measure "
            f"over one step by up to "
            f"{np.abs(instantaneous[column].values - direct[column].values).max()}"
        )


def test_steady_state_lake(function_tmpdir):
    """A steady free lake passes its inflow straight through to the aquifer.

    With no storage to draw on, the lake's balance forces its total leakage to
    equal its inflow whatever the aquifer does, so that measure does not
    respond to pumping at all. The adjoint has to return zero, and it is the
    lake equation in the bordered system that makes it do so.
    """
    ws = function_tmpdir / "steady"
    if ws.exists():
        shutil.rmtree(ws)
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-11,
        inner_dvclose=1e-12,
        outer_maximum=500,
        complexity="complex",
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
    for k, i, j in _lake_cells():
        idomain[k, i, j] = 0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=NLAY,
        nrow=NROW,
        ncol=NCOL,
        delr=DELRC,
        delc=DELRC,
        top=10.0,
        botm=[0.0, -10.0],
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, steady_state={0: True})
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i, 0), STRT + 0.5, 1000.0])
            spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(
        gwf, stress_period_data=[[WELL_CELL, WELL_RATE]], pname="wel-1"
    )
    conn = [
        [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
        for n, (_, i, j) in enumerate(_lake_cells())
    ]
    # an inflow keeps the stage off its own zero-leakage equilibrium
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=0,
        packagedata=[[0, LAKE_STAGE, len(conn)]],
        connectiondata=conn,
        perioddata={0: [[0, "inflow", 500.0]]},
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-12:])

    cells = [(1, i, j) for _, i, j in _lake_cells()]
    _solve(ws, _write_adj(ws, cells, "lak-1", name="pm"))
    leakage = _measure_value(ws, "lak-1")

    with h5py.File(ws / "adjoint_solution_pm.hd5", "r") as hf:
        sensitivity = hf["composite"]["wel6_q"][:]

    assert np.all(np.isfinite(sensitivity))
    assert np.isclose(abs(leakage), 500.0, rtol=1e-6), (
        f"the lake should pass its inflow through, but leaks {leakage}"
    )
    assert np.abs(sensitivity).max() < 1e-9, (
        "a measure pinned by the lake's own balance must not respond to "
        f"pumping, but the largest sensitivity is {np.abs(sensitivity).max()}"
    )


def test_two_lake_packages(function_tmpdir):
    """Two lake packages in one model each get their own bordered equation.

    The columns are keyed by package and lake, so a measure on one package must
    not pick up the other's stage.
    """
    dq = -5.0
    first = [(2, 2), (2, 3)]
    second = [(5, 5), (5, 6)]

    def build(ws, rate):
        ws = pl.Path(ws)
        if ws.exists():
            shutil.rmtree(ws)
        sim = flopy.mf6.MFSimulation(
            sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin)
        )
        flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
        flopy.mf6.ModflowIms(
            sim,
            outer_dvclose=1e-11,
            inner_dvclose=1e-12,
            outer_maximum=500,
            complexity="complex",
        )
        gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
        idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
        for i, j in first + second:
            idomain[0, i, j] = 0
        flopy.mf6.ModflowGwfdis(
            gwf,
            nlay=NLAY,
            nrow=NROW,
            ncol=NCOL,
            delr=DELRC,
            delc=DELRC,
            top=10.0,
            botm=[0.0, -10.0],
            idomain=idomain,
        )
        flopy.mf6.ModflowGwfic(gwf, strt=STRT)
        flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
        flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
        spd = []
        for k in range(NLAY):
            for i in range(NROW):
                spd.append([(k, i, 0), STRT + 0.5, 1000.0])
                spd.append([(k, i, NCOL - 1), STRT - 0.5, 1000.0])
        flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
        flopy.mf6.ModflowGwfwel(
            gwf, stress_period_data=[[WELL_CELL, rate]], pname="wel-1"
        )
        for name, cells in (("lak-a", first), ("lak-b", second)):
            conn = [
                [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
                for n, (i, j) in enumerate(cells)
            ]
            flopy.mf6.ModflowGwflak(
                gwf,
                nlakes=1,
                noutlets=0,
                ntables=0,
                packagedata=[[0, LAKE_STAGE, len(conn)]],
                connectiondata=conn,
                pname=name,
                filename=f"lk.{name}.lak",
            )
        flopy.mf6.ModflowGwfoc(
            gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")]
        )
        sim.write_simulation(silent=True)
        success, buff = sim.run_simulation(silent=True)
        assert success, "\n".join(buff[-12:])
        measured = [(1, i, j) for i, j in first]
        _solve(ws, _write_adj(ws, measured, "lak-a", name="pm"))
        return _measure_value(ws, "lak-a")

    ws_base = function_tmpdir / "base"
    base = build(ws_base, WELL_RATE)
    pert = build(function_tmpdir / "pert", WELL_RATE + dq)
    finite_difference = (pert - base) / dq

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][WELL_CELL])
        columns = sorted(c for c in hf["composite"] if c.startswith("lak-"))

    assert columns == ["lak-a_cond", "lak-a_stage", "lak-b_cond", "lak-b_stage"], (
        f"each package should report its own parameters, got {columns}"
    )
    assert np.isclose(adjoint, finite_difference, rtol=1e-2), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


def test_perched_lake(function_tmpdir):
    """A perched lake's leakage does not depend on the head beneath it.

    Once the water table drops below the lakebed the exchange is set by the
    bed rather than by the aquifer, and MODFLOW marks that by leaving hcof at
    zero. Taking the conductance from the bound array instead would couple the
    lake to a head it no longer responds to, and report a sensitivity where
    there is none.
    """
    dq = -5.0
    ghb_head = -5.0  # layer 2 spans 0 to -10, so this leaves it half saturated
    perched_stage = 5.0
    well = (1, 6, 6)

    def build(ws, rate):
        ws = pl.Path(ws)
        if ws.exists():
            shutil.rmtree(ws)
        sim = flopy.mf6.MFSimulation(
            sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin)
        )
        flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
        flopy.mf6.ModflowIms(
            sim,
            outer_dvclose=1e-11,
            inner_dvclose=1e-12,
            outer_maximum=1000,
            inner_maximum=500,
            complexity="complex",
            linear_acceleration="bicgstab",
        )
        gwf = flopy.mf6.ModflowGwf(
            sim, modelname="lk", save_flows=True, newtonoptions="under_relaxation"
        )
        idomain = np.ones((NLAY, NROW, NCOL), dtype=int)
        for k, i, j in _lake_cells():
            idomain[k, i, j] = 0
        flopy.mf6.ModflowGwfdis(
            gwf,
            nlay=NLAY,
            nrow=NROW,
            ncol=NCOL,
            delr=DELRC,
            delc=DELRC,
            top=10.0,
            botm=[0.0, -10.0],
            idomain=idomain,
        )
        flopy.mf6.ModflowGwfic(gwf, strt=ghb_head)
        flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=1)
        flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, iconvert=1, transient={0: True})
        spd = []
        for i in range(NROW):
            spd.append([(1, i, 0), ghb_head + 0.5, 1000.0])
            spd.append([(1, i, NCOL - 1), ghb_head - 0.5, 1000.0])
        flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
        flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[well, rate]], pname="wel-1")
        conn = [
            [0, n, (1, i, j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
            for n, (_, i, j) in enumerate(_lake_cells())
        ]
        flopy.mf6.ModflowGwflak(
            gwf,
            nlakes=1,
            noutlets=0,
            ntables=0,
            packagedata=[[0, perched_stage, len(conn)]],
            connectiondata=conn,
            perioddata={0: [[0, "inflow", 200.0]]},
            pname="lak-1",
        )
        flopy.mf6.ModflowGwfoc(
            gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")]
        )
        sim.write_simulation(silent=True)
        success, buff = sim.run_simulation(silent=True)
        assert success, "\n".join(buff[-12:])
        cells = [(1, i, j) for _, i, j in _lake_cells()]
        _solve(ws, _write_adj(ws, cells, "lak-1", name="pm"))
        return ws

    ws_base = build(function_tmpdir / "base", -200.0)
    ws_pert = build(function_tmpdir / "pert", -200.0 + dq)
    finite_difference = (
        _measure_value(ws_pert, "lak-1") - _measure_value(ws_base, "lak-1")
    ) / dq

    path = sorted(ws_base.glob("lk_*.hd5"))[-1]
    with h5py.File(path, "r") as hf:
        key = [k for k in hf if k.startswith("solution_")][-1]
        hcof = hf[key]["lak-1"]["hcof"][:]
    assert np.allclose(hcof, 0.0), f"the lake should be perched, but hcof is {hcof[:4]}"

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][well])

    assert np.isclose(adjoint, finite_difference, atol=1e-9), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


def _disv_grid(nrow, ncol, delrc):
    """Return vertices and cells for a rectangular grid stated as a vertex grid."""
    verts, vid = [], {}
    for i in range(nrow + 1):
        for j in range(ncol + 1):
            vid[(i, j)] = len(verts)
            verts.append([len(verts), j * delrc, (nrow - i) * delrc])
    cell2d = []
    for i in range(nrow):
        for j in range(ncol):
            corners = [
                vid[(i, j)],
                vid[(i, j + 1)],
                vid[(i + 1, j + 1)],
                vid[(i + 1, j)],
            ]
            cell2d.append(
                [i * ncol + j, (j + 0.5) * delrc, (nrow - i - 0.5) * delrc, 4, *corners]
            )
    return verts, cell2d


def test_disv_lake_matches_structured(function_tmpdir):
    """The same lake on a vertex grid gives the same sensitivity.

    The model is the structured one restated cell for cell as a vertex grid, so
    every sensitivity has to come out the same. It exercises the node mapping,
    which differs between the two grid types.
    """
    ncpl = NROW * NCOL
    well = (1, WELL_CELL[1] * NCOL + WELL_CELL[2])
    lake = [(i, j) for i in LAKE_ROWS for j in LAKE_COLS]

    ws_struct = function_tmpdir / "structured"
    sim, _ = _build_model(ws_struct, boundary="lak", constant_stage=False)
    _run(sim)
    cells = [(1, i, j) for _, i, j in _lake_cells()]
    _solve(ws_struct, _write_adj(ws_struct, cells, "lak-1", name="pm"))
    with h5py.File(ws_struct / "adjoint_solution_pm.hd5", "r") as hf:
        structured = float(hf["composite"]["wel6_q"][WELL_CELL])

    ws = function_tmpdir / "disv"
    if ws.exists():
        shutil.rmtree(ws)
    verts, cell2d = _disv_grid(NROW, NCOL, DELRC)
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-11,
        inner_dvclose=1e-12,
        outer_maximum=500,
        complexity="complex",
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
    idomain = np.ones((NLAY, ncpl), dtype=int)
    for i, j in lake:
        idomain[0, i * NCOL + j] = 0
    flopy.mf6.ModflowGwfdisv(
        gwf,
        nlay=NLAY,
        ncpl=ncpl,
        nvert=len(verts),
        top=10.0,
        botm=[0.0, -10.0],
        vertices=verts,
        cell2d=cell2d,
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=STRT)
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
    spd = []
    for k in range(NLAY):
        for i in range(NROW):
            spd.append([(k, i * NCOL + 0), STRT + 0.5, 1000.0])
            spd.append([(k, i * NCOL + NCOL - 1), STRT - 0.5, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[well, WELL_RATE]], pname="wel-1")
    conn = [
        [0, n, (1, i * NCOL + j), "vertical", BEDLEAK, 0.0, 0.0, 0.0, 0.0]
        for n, (i, j) in enumerate(lake)
    ]
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=0,
        packagedata=[[0, LAKE_STAGE, len(conn)]],
        connectiondata=conn,
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-12:])

    path = pl.Path(ws) / "test.adj"
    with open(path, "w") as f:
        f.write("begin performance_measure pm\n")
        for i, j in lake:
            f.write(f"1 1 2 {i * NCOL + j + 1} lak-1 direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    _solve(ws, path)

    with h5py.File(ws / "adjoint_solution_pm.hd5", "r") as hf:
        vertex = float(hf["composite"]["wel6_q"][:].ravel()[well[0] * ncpl + well[1]])

    assert np.isclose(vertex, structured, rtol=1e-8), (
        f"the vertex grid gives {vertex:.6e} where the structured grid gives "
        f"{structured:.6e}"
    )


def test_disu_lake(function_tmpdir):
    """A lake on an unstructured grid reproduces the total derivative.

    An unstructured grid carries its own connectivity and node numbering, which
    the lake terms have to follow just as they do on a structured grid.
    """
    dq = -5.0
    nrow, ncol, delrc = 8, 8, 100.0
    lake = [(2, 2), (2, 3), (3, 2), (3, 3)]
    well = 6 * ncol + 6

    def connectivity():
        iac, ja, ihc, cl12, hwva = [], [], [], [], []
        for i in range(nrow):
            for j in range(ncol):
                pairs = []
                for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ii, jj = i + di, j + dj
                    if 0 <= ii < nrow and 0 <= jj < ncol:
                        pairs.append((ii * ncol + jj, (1, delrc / 2.0, delrc)))
                # MODFLOW requires the connections of a row to be sorted
                pairs.sort(key=lambda pair: pair[0])
                iac.append(len(pairs) + 1)
                ja.extend([i * ncol + j] + [pair[0] for pair in pairs])
                ihc.extend([0] + [pair[1][0] for pair in pairs])
                cl12.extend([0.0] + [pair[1][1] for pair in pairs])
                hwva.extend([0.0] + [pair[1][2] for pair in pairs])
        return iac, ja, ihc, cl12, hwva

    def build(ws, rate):
        ws = pl.Path(ws)
        if ws.exists():
            shutil.rmtree(ws)
        iac, ja, ihc, cl12, hwva = connectivity()
        sim = flopy.mf6.MFSimulation(
            sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin)
        )
        flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(100.0, 1, 1.0)])
        flopy.mf6.ModflowIms(
            sim,
            outer_dvclose=1e-11,
            inner_dvclose=1e-12,
            outer_maximum=500,
            complexity="complex",
        )
        gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True)
        flopy.mf6.ModflowGwfdisu(
            gwf,
            nodes=nrow * ncol,
            nja=len(ja),
            top=0.0,
            bot=-20.0,
            area=delrc * delrc,
            iac=iac,
            ja=ja,
            ihc=ihc,
            cl12=cl12,
            hwva=hwva,
        )
        flopy.mf6.ModflowGwfic(gwf, strt=2.0)
        flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=0)
        flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, transient={0: True})
        spd = []
        for i in range(nrow):
            spd.append([(i * ncol + 0,), 2.5, 1000.0])
            spd.append([(i * ncol + ncol - 1,), 1.5, 1000.0])
        flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
        flopy.mf6.ModflowGwfwel(
            gwf, stress_period_data=[[(well,), rate]], pname="wel-1"
        )
        conn = [
            [0, n, (i * ncol + j,), "vertical", 0.05, 0.0, 0.0, 0.0, 0.0]
            for n, (i, j) in enumerate(lake)
        ]
        flopy.mf6.ModflowGwflak(
            gwf,
            nlakes=1,
            noutlets=0,
            ntables=0,
            packagedata=[[0, 5.0, len(conn)]],
            connectiondata=conn,
            pname="lak-1",
        )
        flopy.mf6.ModflowGwfoc(
            gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")]
        )
        sim.write_simulation(silent=True)
        success, buff = sim.run_simulation(silent=True)
        assert success, "\n".join(buff[-12:])
        path = pl.Path(ws) / "test.adj"
        with open(path, "w") as f:
            f.write("begin performance_measure pm\n")
            for i, j in lake:
                f.write(f"1 1 {i * ncol + j + 1} lak-1 direct 1.0 -1.0e+30\n")
            f.write("end performance_measure\n")
        _solve(ws, path)
        return ws

    ws_base = build(function_tmpdir / "base", -300.0)
    ws_pert = build(function_tmpdir / "pert", -300.0 + dq)
    finite_difference = (
        _measure_value(ws_pert, "lak-1") - _measure_value(ws_base, "lak-1")
    ) / dq

    with h5py.File(ws_base / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][:].ravel()[well])

    assert np.isclose(adjoint, finite_difference, rtol=1e-3), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


OPEN_SHAPE = (2, 9, 9)
OPEN_LAKE = [(0, i, j) for i in (3, 4, 5) for j in (3, 4, 5)]
OPEN_WELL = (0, 7, 7)
OPEN_OBS = (0, 4, 6)

# the variants of the open lake: whether it reaches the aquifer sideways, the
# top layer converts, the vertical connections have a surface depression, the
# run is steady or has more than one time step, the lake is fed by a specified
# inflow rather than rain or drained by evaporation and gains from an aquifer
# held higher, and one cell it covers sits above its stage
OPEN_CASES = {
    "horizontal": {"horizontal": True, "convertible": True},
    "horizontal_gaining": {
        "horizontal": True,
        "convertible": True,
        "edge_head": 9.0,
        "evaporation": 0.05,
    },
    "surface_depression": {"surfdep": 10.0},
    "surface_depression_picard": {"surfdep": 10.0, "newton": False},
    "surface_depression_steady": {"surfdep": 10.0, "steady": True, "inflow": 3000.0},
    "surface_depression_two_steps": {"surfdep": 10.0, "nstp": 2},
    "raised_cell": {"raised_cell": (3, 3)},
}


def _open_lake_neighbors():
    """Return the layer-1 cells beside the open lake."""
    lake = set(OPEN_LAKE)
    cells = []
    for k, i, j in OPEN_LAKE:
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            cell = (k, i + di, j + dj)
            if cell not in lake:
                cells.append(cell)
    return cells


def _write_last_step_adj(ws, cells, pm_type, nstp):
    """Write a direct performance measure at the last time step."""
    path = pl.Path(ws) / "test.adj"
    with open(path, "w") as f:
        f.write("begin performance_measure pm\n")
        for k, i, j in cells:
            f.write(f"1 {nstp} {k + 1} {i + 1} {j + 1} {pm_type} direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n")
    return path


def _build_open_lake(
    ws,
    rate,
    measure,
    horizontal=False,
    convertible=False,
    surfdep=0.0,
    newton=True,
    steady=False,
    nstp=1,
    inflow=None,
    evaporation=None,
    edge_head=1.0,
    raised_cell=None,
    constant_stage=None,
    vertical=True,
):
    """Build and solve a lake that sits in the top layer rather than on it."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    nlay, nrow, ncol = OPEN_SHAPE
    sim = flopy.mf6.MFSimulation(sim_name="lk", sim_ws=str(ws), exe_name=str(mf6_bin))
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(10.0, nstp, 1.0)])
    flopy.mf6.ModflowIms(
        sim,
        outer_dvclose=1e-12,
        inner_dvclose=1e-13,
        outer_maximum=500,
        inner_maximum=300,
        linear_acceleration="bicgstab",
    )
    options = {"newtonoptions": "under_relaxation"} if newton else {}
    gwf = flopy.mf6.ModflowGwf(sim, modelname="lk", save_flows=True, **options)
    idomain = np.ones(OPEN_SHAPE, dtype=int)
    for cell in OPEN_LAKE:
        idomain[cell] = 0
    botm = np.array([np.zeros((nrow, ncol)), np.full((nrow, ncol), -10.0)])
    if raised_cell is not None:
        botm[0][raised_cell] = 9.0
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=100.0,
        delc=100.0,
        top=10.0,
        botm=botm,
        idomain=idomain,
    )
    flopy.mf6.ModflowGwfic(gwf, strt=5.0)
    icelltype = [1, 0] if convertible else 0
    flopy.mf6.ModflowGwfnpf(gwf, k=10.0, k33=1.0, icelltype=icelltype)
    storage = {"steady_state": {0: True}} if steady else {"transient": {0: True}}
    flopy.mf6.ModflowGwfsto(gwf, ss=1e-5, sy=0.2, iconvert=icelltype, **storage)
    spd = []
    for k in range(nlay):
        for i in range(nrow):
            spd.append([(k, i, 0), edge_head, 1000.0])
            spd.append([(k, i, ncol - 1), edge_head - 1.0, 1000.0])
    flopy.mf6.ModflowGwfghb(gwf, stress_period_data=spd, pname="ghb-edge")
    flopy.mf6.ModflowGwfwel(gwf, stress_period_data=[[OPEN_WELL, rate]], pname="wel-1")

    conn = []
    if horizontal:
        for cell in _open_lake_neighbors():
            conn.append([0, len(conn), cell, "horizontal", 0.5, 0.0, 0.0, 100.0, 100.0])
    if vertical:
        for _, i, j in OPEN_LAKE:
            conn.append([0, len(conn), (1, i, j), "vertical", 0.1, 0.0, 0.0, 0.0, 0.0])
    if constant_stage is not None:
        perioddata = [[0, "status", "constant"], [0, "stage", constant_stage]]
    elif inflow is not None:
        perioddata = [[0, "inflow", inflow]]
    elif evaporation is not None:
        perioddata = [[0, "evaporation", evaporation]]
    else:
        perioddata = [[0, "rainfall", 0.3]]
    flopy.mf6.ModflowGwflak(
        gwf,
        nlakes=1,
        noutlets=0,
        ntables=0,
        surfdep=surfdep,
        packagedata=[[0, 5.0 if constant_stage is None else constant_stage, len(conn)]],
        connectiondata=conn,
        perioddata={0: perioddata},
        pname="lak-1",
    )
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="lk.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-12:])

    if measure == "flux":
        # the connections along the north side only, since a steady lake fed a
        # fixed inflow passes the whole of it to the aquifer
        north = [n for n, row in enumerate(conn) if row[2][1] <= OPEN_LAKE[0][1]]
        _solve(ws, _write_last_step_adj(ws, [conn[n][2] for n in north], "lak-1", nstp))
        path = sorted(ws.glob("lk_*.hd5"))[-1]
        with h5py.File(path, "r") as hf:
            key = [k for k in hf if k.startswith("solution_")][-1]
            simvals = hf[key]["lak-1"]["simvals"][:]
        return ws, float(simvals[north].sum())
    _solve(ws, _write_last_step_adj(ws, [OPEN_OBS], "head", nstp))
    return ws, float(flopy.utils.HeadFile(ws / "lk.hds").get_data()[OPEN_OBS])


@pytest.mark.parametrize("measure", ["flux", "head"])
@pytest.mark.parametrize("case", list(OPEN_CASES))
def test_open_lake(function_tmpdir, case, measure):
    """A lake whose conductance or storage follows its stage matches the total
    derivative.

    A connection's conductance is the saturated fraction of the interval it
    covers times its saturated conductance, taken at a value set by the stage
    and the head, and the lake stores water and catches rain over the part of
    each vertical connection that is wet.
    """
    dq = 1.0
    kwargs = OPEN_CASES[case]
    ws, _ = _build_open_lake(function_tmpdir / "base", -300.0, measure, **kwargs)
    _, plus = _build_open_lake(function_tmpdir / "plus", -300.0 + dq, measure, **kwargs)
    _, minus = _build_open_lake(
        function_tmpdir / "minus", -300.0 - dq, measure, **kwargs
    )
    finite_difference = (plus - minus) / (2.0 * dq)

    with h5py.File(ws / "adjoint_solution_pm.hd5", "r") as hf:
        adjoint = float(hf["composite"]["wel6_q"][OPEN_WELL])

    assert np.isclose(adjoint, finite_difference, rtol=1e-4), (
        f"adjoint {adjoint:.6e} does not match the finite-difference total "
        f"derivative {finite_difference:.6e}"
    )


@pytest.mark.parametrize("measure", ["flux", "head"])
@pytest.mark.parametrize("case", ["horizontal", "surface_depression"])
def test_open_lake_constant_stage(function_tmpdir, case, measure):
    """The stage sensitivity of a constant-stage lake carries its conductance.

    The sensitivities over the cells the lake connects to sum to the derivative
    of the measure with respect to the stage.
    """
    stage, ds = 7.0, 0.01
    kwargs = OPEN_CASES[case]

    def run(name, value):
        return _build_open_lake(
            function_tmpdir / name, -300.0, measure, constant_stage=value, **kwargs
        )

    ws, _ = run("base", stage)
    _, plus = run("plus", stage + ds)
    _, minus = run("minus", stage - ds)
    finite_difference = (plus - minus) / (2.0 * ds)

    with h5py.File(ws / "adjoint_solution_pm.hd5", "r") as hf:
        values = hf["composite"]["lak-1_stage"][()]
    adjoint = float(np.where(np.abs(values) < 1.0e20, values, 0.0).sum())

    assert np.isclose(adjoint, finite_difference, rtol=1e-4), (
        f"adjoint {adjoint:.6e} does not match the finite-difference "
        f"derivative {finite_difference:.6e}"
    )


def test_dried_open_lake_is_reported(function_tmpdir):
    """A lake dried to the bottom of its connections is reported, not fatal.

    A lake with horizontal connections only has no storage, and at the bottom
    of its connections its conductance no longer follows the stage, so its row
    of the matrix has almost no diagonal. The report names that row as the
    lake's equation, which sits past the cells of the grid.
    """
    ws, _ = _build_open_lake(
        function_tmpdir / "dry",
        -300.0,
        "head",
        horizontal=True,
        convertible=True,
        newton=False,
        vertical=False,
        evaporation=0.05,
    )
    log = "".join(path.read_text() for path in ws.glob("*.log"))
    assert "advanced package equation 1" in log, "the dried lake row was not named"
