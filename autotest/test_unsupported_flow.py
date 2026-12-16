"""
Tests for the refusal of a flow model with a package that changes the
conductance or storage terms the adjoint forms.

BUY and VSC change the flow terms, GNC adds ghost-node terms between cells, and
SWI and TAC change the thickness or the extent the terms are formed over. The
flow matrix holds them, but the conductivity and storage sensitivities and the
link between time steps are formed by hand without them. The model is refused
where it is read, before any forward solve.

Cases:
  - test_flow_package_is_refused : a name file listing any of these packages is
                                   refused.
  - test_gnc_is_refused          : a model that ran with ghost nodes is refused.
  - test_plain_is_read           : the same model without them is read and
                                   solved.
  - test_refused_types_are_distinct : no refused type is also formed or
                                      only reported.
"""

import pathlib as pl
import shutil
import sys

import flopy
import pytest

try:
    import mf6adj
except ImportError:
    sys.path.insert(0, str(pl.Path("../").resolve()))
    import mf6adj

from mf6adj.utils.utils_modflow import (
    SUPPORTED_PACKAGE_TYPES,
    UNSUPPORTED_FLOW_TYPES,
    UNSUPPORTED_STRESS_TYPES,
)

mf6_bin, lib_name = mf6adj.get_conda_mf6_paths()

NAME = "flow"
NLAY, NROW, NCOL = 1, 5, 5
OBS = (0, 2, 2)


def _build(ws, gnc=False):
    """A small confined model, optionally with one ghost node."""
    ws = pl.Path(ws)
    if ws.exists():
        shutil.rmtree(ws)
    ws.mkdir(parents=True)
    sim = flopy.mf6.MFSimulation(sim_name=NAME, sim_ws=str(ws), exe_name=mf6_bin)
    flopy.mf6.ModflowTdis(sim, nper=1, perioddata=[(1.0, 1, 1.0)])
    # a ghost node leaves an asymmetric matrix, so both variants of the model
    # use an accelerator that can solve one
    flopy.mf6.ModflowIms(sim, complexity="simple", linear_acceleration="BICGSTAB")
    gwf = flopy.mf6.ModflowGwf(sim, modelname=NAME, save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf, nlay=NLAY, nrow=NROW, ncol=NCOL, delr=10.0, delc=10.0, top=10.0, botm=0.0
    )
    flopy.mf6.ModflowGwfic(gwf, strt=5.0)
    flopy.mf6.ModflowGwfnpf(gwf, icelltype=0, k=10.0)
    flopy.mf6.ModflowGwfchd(
        gwf,
        stress_period_data=[[(0, i, 0), 6.0] for i in range(NROW)]
        + [[(0, i, NCOL - 1), 4.0] for i in range(NROW)],
        pname="chd-1",
    )
    if gnc:
        flopy.mf6.ModflowGwfgnc(
            gwf,
            numgnc=1,
            numalphaj=1,
            gncdata=[[(0, 2, 2), (0, 2, 3), (0, 1, 2), 0.1]],
            pname="gnc-1",
        )
    flopy.mf6.ModflowGwfoc(
        gwf, head_filerecord=f"{NAME}.hds", saverecord=[("HEAD", "ALL")]
    )
    sim.write_simulation(silent=True)
    success, buff = sim.run_simulation(silent=True)
    assert success, "\n".join(buff[-20:])

    k, i, j = OBS
    with open(ws / "pm.dat", "w") as f:
        f.write("begin performance_measure obs\n")
        f.write(f"  1 1 {k + 1} {i + 1} {j + 1} head direct 1.0 -1.0e+30\n")
        f.write("end performance_measure\n\n")
    return ws


def _list_package(ws, package_type):
    """Add a package to the PACKAGES block of the name file.

    The refusal comes before MODFLOW reads the name file, so the package file
    itself is never opened.
    """
    path = pl.Path(ws) / f"{NAME}.nam"
    lines = path.read_text().splitlines()
    words = [line.upper().split()[:2] for line in lines]
    end = words.index(["END", "PACKAGES"])
    stem = package_type[:-1]
    lines.insert(end, f"  {stem.upper()}6  {NAME}.{stem}  {stem}-1")
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("package_type", UNSUPPORTED_FLOW_TYPES)
def test_flow_package_is_refused(function_tmpdir, package_type):
    """A name file listing one of these packages is refused as it is read."""
    ws = _build(function_tmpdir / package_type)
    _list_package(ws, package_type)
    with pytest.raises(Exception, match=f"{package_type[:-1]}-1 \\({package_type}\\)"):
        mf6adj.Mf6Adj(
            "pm.dat", lib_name, logging_level="ERROR", working_directory=str(ws)
        )


def test_gnc_is_refused(function_tmpdir):
    """A model that ran with a ghost node is refused as it is read."""
    ws = _build(function_tmpdir / "gnc", gnc=True)
    with pytest.raises(Exception, match="conductance or storage terms"):
        mf6adj.Mf6Adj(
            "pm.dat", lib_name, logging_level="ERROR", working_directory=str(ws)
        )


def test_plain_is_read(function_tmpdir):
    """The same model without them is read and solved, so the check is specific."""
    ws = _build(function_tmpdir / "plain")
    adj = mf6adj.Mf6Adj(
        "pm.dat", lib_name, logging_level="ERROR", working_directory=str(ws)
    )
    adj.solve_forward_model(hdf5_name="fwd.hd5")
    df = adj.solve_adjoint()
    adj.finalize()
    assert df["obs"]["k11"].notna().all()


def test_refused_types_are_distinct():
    """No refused package type is also formed or only reported."""
    refused = set(UNSUPPORTED_FLOW_TYPES)
    assert not refused & set(SUPPORTED_PACKAGE_TYPES)
    assert not refused & set(UNSUPPORTED_STRESS_TYPES)
