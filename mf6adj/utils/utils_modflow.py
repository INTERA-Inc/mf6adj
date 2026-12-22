import pathlib as pl
import re
from typing import Any, Optional, Union

import numpy as np
import scipy.sparse as sparse
from xmipy.errors import XMIError

PathLike = Union[str, pl.Path]


# the package types the adjoint forms terms for
SUPPORTED_PACKAGE_TYPES = (
    "chd6",
    "wel6",
    "ghb6",
    "riv6",
    "drn6",
    "sfr6",
    "lak6",
    "maw6",
    "rch6",
    "evt6",
    "uzf6",
)

# packages that exchange water with the aquifer but whose terms are not formed.
# A model carrying one still has usable head sensitivities, because the
# exchange is in the flow matrix, but the package itself has none.
UNSUPPORTED_STRESS_TYPES = (
    "csub6",
    "api6",
    "mvr6",
)

# packages that change the conductance or storage terms, or add terms between
# cells, that the adjoint forms by hand, so its conductivity and storage
# sensitivities and the link between time steps would not be the derivative of
# the equations the model solved
UNSUPPORTED_FLOW_TYPES = (
    "buy6",
    "vsc6",
    "gnc6",
    "swi6",
    "tac6",
)

# the MODFLOW 6 release that moved the LAK and SFR input arrays into the input
# context, and the oldest release that will be supported once support for
# earlier ones is removed; development builds of it hold them in either place
INPUT_CONTEXT_RELEASE = (6, 9, 0)

# a token is a quoted string, which may hold spaces, or a run of non-blank
# characters
_TOKEN = re.compile(r"'[^']*'|\"[^\"]*\"|\S+")


def split_line(line: str) -> list[str]:
    """Split a name file line into tokens, removing the quotes around any.

    Parameters
    ----------
    line : str
        Line from a name file.

    Returns
    -------
    list[str]
        Tokens on the line.
    """
    tokens = []
    for token in _TOKEN.findall(line):
        if len(token) > 1 and token[0] in "'\"" and token[-1] == token[0]:
            token = token[1:-1]
        tokens.append(token)
    return tokens


def parse_models_block(f) -> tuple[dict[str, str], dict[str, str]]:
    """Parse the `MODELS` block from an `mfsim.nam` file.

    Parameters
    ----------
    f : file-like
        Open file handle positioned immediately after the `BEGIN MODELS`
        line.

    Returns
    -------
    tuple[dict[str, str], dict[str, str]]
        Pair of dictionaries. The first maps model names to model types,
        and the second maps model names to model name files.
    """
    model_dict: dict[str, str] = {}
    namfile_dict: dict[str, str] = {}
    while True:
        line = f.readline()
        if line == "":
            raise EOFError("EOF when reading 'models' block")

        line_strip = line.strip().lower()
        if line_strip.startswith("end") and "models" in line_strip:
            break
        if line_strip == "" or line_strip.startswith("#"):
            continue

        # the name file keeps its case, since the file system may not ignore it
        raw = split_line(line)
        if len(raw) < 3:
            raise Exception(f"wrong number of items on line: {line.strip()}")
        model_type = raw[0].lower()
        model_name = raw[2].lower()
        if model_name in model_dict:
            raise Exception(f"duplicate model name found: '{model_name}'")
        model_dict[model_name] = model_type
        namfile_dict[model_name] = raw[1]
    return model_dict, namfile_dict


def get_model_names_from_mfsim(
    sim_ws: PathLike,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return model names from an `mfsim.nam` file.

    Parameters
    ----------
    sim_ws : PathLike
        Simulation workspace containing `mfsim.nam`.

    Returns
    -------
    tuple[dict[str, str], dict[str, str]]
        Pair of dictionaries. The first maps model names to model types,
        and the second maps model names to model name files.
    """
    sim_nam = pl.Path(sim_ws) / "mfsim.nam"
    if not sim_nam.exists():
        raise Exception(f"simulation nam file '{sim_nam}' not found")

    with sim_nam.open("r") as f:
        for line in f:
            line_strip = line.strip().lower()
            if line_strip.startswith("begin") and "models" in line_strip:
                return parse_models_block(f)

    raise EOFError("EOF when looking for 'models' block")


def parse_packages_block(f) -> dict[str, list[str]]:
    """Parse the `PACKAGES` block from a GWF name file.

    Parameters
    ----------
    f : file-like
        Open file handle positioned immediately after the `BEGIN PACKAGES`
        line.

    Returns
    -------
    dict[str, list[str]]
        Mapping of package types to package names.
    """
    package_dict: dict[str, list[str]] = {}
    count_dict: dict[str, int] = {}

    while True:
        line = f.readline()
        if line == "":
            raise EOFError("EOF when reading 'packages' block")

        line_strip = line.strip().lower()
        if line_strip.startswith("end") and "packages" in line_strip:
            break
        if line_strip == "" or line_strip.startswith("#"):
            continue

        data = line.split("#", 1)[0].strip().lower()
        if data == "":
            continue

        raw = split_line(data)
        if len(raw) < 2:
            raise Exception(f"wrong number of items on line: {line}")

        package_type = raw[0]
        tag_name = raw[2] if len(raw) > 2 else None

        if package_type not in count_dict:
            count_dict[package_type] = 1
        if package_type not in package_dict:
            package_dict[package_type] = []

        if tag_name is None:
            tag_name = package_type.replace("6", "") + f"-{count_dict[package_type]}"

        package_dict[package_type].append(tag_name)
        count_dict[package_type] += 1

    return package_dict


def get_package_names_from_gwfname(
    gwf_nam_file: PathLike,
) -> dict[str, list[str]]:
    """Return package names from a GWF name file.

    Parameters
    ----------
    gwf_nam_file : PathLike
        Groundwater-flow name file.

    Returns
    -------
    dict[str, list[str]]
        Mapping of package types to package names.
    """
    gwf_nam_file = pl.Path(gwf_nam_file)
    if not gwf_nam_file.exists():
        raise Exception(f"gwf nam file '{gwf_nam_file}' not found")

    with gwf_nam_file.open("r") as f:
        for line in f:
            line_strip = line.strip().lower()
            if line_strip.startswith("begin") and "packages" in line_strip:
                return parse_packages_block(f)

    raise EOFError("EOF when looking for 'packages' block")


def assemble_matrix(amat: np.ndarray, ia: np.ndarray, ja: np.ndarray):
    """Return the assembled matrix as a sparse CSR matrix.

    The adjoint is taken from the matrix MODFLOW assembled, so `ia` and `ja`
    must be the ones that locate its entries. A package that adds its own
    equations puts a column inside the row of every cell it connects to, and
    the grid connectivity no longer counts those entries, so the grid arrays
    misplace every entry after the first such row.

    Parameters
    ----------
    amat : ndarray
        Coefficients of the assembled matrix.
    ia : ndarray
        Zero-based row pointer into `ja`.
    ja : ndarray
        Zero-based column of each coefficient.

    Returns
    -------
    scipy.sparse.csr_matrix
        The assembled matrix.

    Raises
    ------
    Exception
        If the three arrays do not describe one matrix. A forward solution file
        written by another run, or one written before the sparsity it carries
        was the solution's, fails here rather than further on, where a matrix
        assembled from mismatched arrays has no symptom that names its cause.
    """
    nrow = len(ia) - 1
    if nrow < 1:
        raise Exception(
            f"the row pointer has {len(ia)} entries, which describes no rows"
        )
    if ia[0] != 0:
        raise Exception(
            f"the row pointer starts at {ia[0]} rather than 0, so it is not "
            + "the zero-based pointer this expects"
        )
    if ia[-1] != ja.shape[0]:
        raise Exception(
            f"the row pointer ends at {ia[-1]} and the column index has "
            + f"{ja.shape[0]} entries, so the two do not describe the same "
            + "matrix"
        )
    if amat.shape[0] < ja.shape[0]:
        raise Exception(
            f"the matrix has {amat.shape[0]} coefficients, fewer than the "
            + f"{ja.shape[0]} entries the column index locates"
        )
    if ja.shape[0] > 0 and (ja.min() < 0 or ja.max() >= nrow):
        raise Exception(
            f"the column index runs from {ja.min()} to {ja.max()}, outside "
            + f"the {nrow} rows the row pointer describes"
        )
    return sparse.csr_matrix(
        (amat[: ja.shape[0]].copy(), ja.copy(), ia.copy()),
        shape=(nrow, nrow),
    )


def get_mf6_bound_dict() -> dict[str, dict[int, str]]:
    """Return MODFLOW 6 boundary-array index metadata.

    Returns
    -------
    dict[str, dict[int, str]]
        Mapping from package type to the column indices and names used in
        boundary `bound` arrays.
    """
    return {
        "ghb6": {0: "bhead", 1: "cond"},
        "drn6": {0: "elev", 1: "cond"},
        "riv6": {0: "stage", 1: "cond"},
        "sfr6": {0: "stage", 1: "cond"},
        "lak6": {0: "stage", 1: "cond"},
    }


def get_value_from_gwf(gwf_name, pak_name, prop_name, gwf) -> Any:
    """Return a copy of a quantity from the MODFLOW 6 API.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow instance.
    pak_name : str
        Package name from the GWF name file.
    prop_name : str
        Property name in `pak_name`.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow API instance.

    Returns
    -------
    Any
        Requested quantity.
    """
    addr = gwf.get_var_address(prop_name, gwf_name, pak_name)
    return gwf.get_value(addr)


def get_ptr_from_gwf(gwf_name, pak_name, prop_name, gwf) -> Any:
    """Return a mutable reference to a quantity from the MODFLOW 6 API.

    Unlike :func:`get_value_from_gwf`, this function returns the live MODFLOW 6
    array reference so callers can update values in place.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow instance.
    pak_name : str
        Package name from the GWF name file.
    prop_name : str
        Property name in `pak_name`.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow API instance.

    Returns
    -------
    Any
        Mutable reference to the requested quantity.
    """
    addr = gwf.get_var_address(prop_name, gwf_name, pak_name)
    return gwf.get_value_ptr(addr)


def parse_mf6_version(version) -> tuple[tuple[int, int, int], bool]:
    """Return the release of a MODFLOW 6 version and whether it is a development build.

    Parameters
    ----------
    version : str
        MODFLOW 6 version string reported by the API.

    Returns
    -------
    release : tuple of int
        Major, minor, and patch numbers, or ``(0, 0, 0)`` if `version` cannot
        be read.
    is_dev : bool
        True for a development build.
    """
    match = re.match(r"(\d+)\.(\d+)\.(\d+)(\.dev)?", version)
    if match is None:
        return (0, 0, 0), False
    release = tuple(int(v) for v in match.groups()[:3])
    return release, match.group(4) is not None


def is_deprecated_mf6_version(version) -> bool:
    """Return whether support for a MODFLOW 6 version is deprecated.

    Parameters
    ----------
    version : str
        MODFLOW 6 version string reported by the API.

    Returns
    -------
    bool
        True for a release older than 6.9.0, or a version that cannot be read.
    """
    release, _ = parse_mf6_version(version)
    return release < INPUT_CONTEXT_RELEASE


def get_input_context_address(gwf_name, pak_name, prop_name) -> str:
    """Return the address of a package input array in the MODFLOW 6 input context.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow instance.
    pak_name : str
        Package name from the GWF name file.
    prop_name : str
        Input array name in `pak_name`.

    Returns
    -------
    str
        Input-context address of `prop_name`.
    """
    return f"__INPUT__/{gwf_name.upper()}/{pak_name.upper()}/{prop_name.upper()}"


def has_input_context(gwf_name, pak_name, prop_name, gwf) -> bool:
    """Return whether a package reads `prop_name` from the MODFLOW 6 input context.

    A release is decided by its version; a development build of the release
    that moved the LAK and SFR input arrays is checked for `prop_name` directly.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow instance.
    pak_name : str
        Package name from the GWF name file.
    prop_name : str
        Input array name in `pak_name`.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow API instance.

    Returns
    -------
    bool
        True if `prop_name` is read from the input context.
    """
    # get_version overruns the version buffer in MODFLOW 6 6.7.0 and earlier,
    # which can raise an access violation on Windows
    try:
        version = gwf.get_version()
    except OSError:
        return False
    release, is_dev = parse_mf6_version(version)
    if release != INPUT_CONTEXT_RELEASE or not is_dev:
        return release >= INPUT_CONTEXT_RELEASE
    addr = get_input_context_address(gwf_name, pak_name, prop_name)
    return addr in gwf.get_input_var_names()


class PackageReader:
    """Read the variables of one package of a MODFLOW 6 model.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow API instance.
    gwf_name : str
        Name of the groundwater-flow model.
    tag : str
        Package name from the GWF name file.
    input_name : str, optional
        An input array the package reads, used to decide whether this build
        holds the package input in the input context.
    """

    def __init__(self, gwf, gwf_name: str, tag: str, input_name: Optional[str] = None):
        self.gwf = gwf
        self.gwf_name = gwf_name
        self.tag = tag
        self.input_context = input_name is not None and has_input_context(
            gwf_name, tag, input_name, gwf
        )

    def value(self, name: str) -> np.ndarray:
        """Return a copy of a package variable."""
        return get_value_from_gwf(
            self.gwf_name, self.tag.upper(), name, self.gwf
        ).copy()

    def renamed(self, name: str, old_name: str) -> np.ndarray:
        """Return a package variable, or the one an earlier release named it."""
        try:
            return self.value(name)
        except XMIError:
            return self.value(old_name)

    def input_value(self, name: str, old_name: Optional[str] = None) -> np.ndarray:
        """Return a package input array from where this MODFLOW 6 build holds it."""
        if self.input_context:
            addr = get_input_context_address(self.gwf_name, self.tag, name)
            return self.gwf.get_value(addr).copy()
        return self.value(old_name or name)

    def optional(self, name: str, default, size: int, read=None) -> np.ndarray:
        """Return a package variable, or a default where MODFLOW omits it.

        A package exposes only what its options bring in, so a variable an
        option was not given for cannot be read.
        """
        try:
            return (read or self.value)(name)
        except Exception:
            return np.full(size, default)


def get_node(shape, lrc_list) -> list[int]:
    """Return node numbers for a list of layer-row-column indices.

    Parameters
    ----------
    shape : tuple[int, ...]
        Model grid shape.
    lrc_list : list
        Layer-row-column indices.

    Returns
    -------
    list[int]
        Node numbers corresponding to the supplied indices.
    """
    if not isinstance(lrc_list, list):
        lrc_list = [lrc_list]
    multi_index = tuple(np.array(lrc_list).T)
    return np.ravel_multi_index(multi_index, shape).tolist()


def get_lrc(shape, nodes) -> list[tuple[int, ...]]:
    """Return layer-row-column indices for a list of node numbers.

    Parameters
    ----------
    shape : tuple[int, ...]
        Model grid shape.
    nodes : list or int
        Node numbers.

    Returns
    -------
    list[tuple[int, ...]]
        Layer-row-column indices for the supplied node numbers.
    """
    if isinstance(nodes, int):
        nodes = [nodes]
    return list(zip(*np.unravel_index(nodes, shape)))


def has_sto_iconvert(gwf) -> bool:
    """Return whether the forward model has an STO package with `ICONVERT`.

    Parameters
    ----------
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow API instance.

    Returns
    -------
    bool
        True if the model has STO `ICONVERT`, otherwise False.
    """
    names = [
        n for n in list(gwf.get_input_var_names()) if "STO" in n and "ICONVERT" in n
    ]
    return len(names) > 0


def get_auxiliary_multiplier(gwf_name, pak_name, gwf, nbound) -> np.ndarray:
    """Return the auxiliary multiplier of a package, one where it has none.

    A package given ``AUXMULTNAME`` scales its values by an auxiliary variable,
    which MODFLOW 6 applies where it forms its terms rather than folding into
    the values it keeps.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow model.
    pak_name : str
        Package name from the model name file.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.
    nbound : int
        Number of boundaries in the package.

    Returns
    -------
    numpy.ndarray
        Multiplier for each boundary. A package with no multiplier, or one
        whose multiplier cannot be read, returns one for every boundary.
    """
    return _auxiliary_column(gwf_name, pak_name, gwf, nbound, "IAUXMULTCOL", 1.0)


def get_drain_depth(gwf_name, pak_name, gwf, nbound) -> np.ndarray:
    """Return the drainage depth of a drain package, zero where it has none.

    A drain package given ``AUXDEPTHNAME`` scales the flow of each drain with a
    nonzero depth over the interval between its elevation and its elevation
    plus the depth.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow model.
    pak_name : str
        Package name from the model name file.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.
    nbound : int
        Number of drains in the package.

    Returns
    -------
    numpy.ndarray
        Drainage depth for each drain.
    """
    return _auxiliary_column(gwf_name, pak_name, gwf, nbound, "IAUXDDRNCOL", 0.0)


def _auxiliary_column(gwf_name, pak_name, gwf, nbound, column_name, default):
    """Return the auxiliary variable a package names by a column index.

    The package points its arrays at the input memory path, so the auxiliary
    variables are under the entry checked in from there; the entry under the
    package path is a separate array that is left at zero. Both are read, and
    the one carrying values is taken. A column that cannot be read, or that is
    zero everywhere, gives ``default`` for every boundary.
    """
    fallback = np.full(nbound, default)
    try:
        column = int(
            np.asarray(
                gwf.get_value(gwf.get_var_address(column_name, gwf_name, pak_name))
            ).ravel()[0]
        )
    except Exception:
        return fallback
    if column <= 0:
        return fallback
    for name in ("AUXVAR_IDM", "AUXVAR"):
        try:
            auxvar = np.asarray(
                gwf.get_value(gwf.get_var_address(name, gwf_name, pak_name))
            )
        except Exception:
            continue
        if auxvar.ndim != 2 or auxvar.shape[0] < nbound or auxvar.shape[1] < column:
            continue
        # rows past the entries in force are left from an earlier period
        values = auxvar[:nbound, column - 1]
        # a column of zeros everywhere is read as the array that was never
        # filled; for a multiplier that would apply nothing at all, and for a
        # drainage depth it is the same as having none
        if np.any(values != 0.0):
            return values.copy()
    return fallback


def get_cubic_scaling(gwf_name, pak_name, gwf) -> int:
    """Return whether a drain package scales its drains with the cubic form.

    MODFLOW 6 uses the cubic form under the Newton-Raphson formulation, or
    where ``CUBIC_SCALING`` is given, and a linear form otherwise.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow model.
    pak_name : str
        Package name from the model name file.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.

    Returns
    -------
    int
        One for the cubic form, zero for the linear form.
    """
    return int(
        np.asarray(
            gwf.get_value(gwf.get_var_address("ICUBIC_SCALING", gwf_name, pak_name))
        ).ravel()[0]
    )


def auto_flow_reduce(gwf_name, pak_name, gwf) -> int:
    """Return whether a well package reduces its rates as its cells drain.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow model.
    pak_name : str
        Package name from the model name file.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.

    Returns
    -------
    int
        Nonzero where the package was given AUTO_FLOW_REDUCE.
    """
    try:
        return int(
            np.asarray(
                gwf.get_value(gwf.get_var_address("IFLOWRED", gwf_name, pak_name))
            ).ravel()[0]
        )
    except Exception:
        return 0


def convertible_cells(gwf_name, gwf) -> bool:
    """Return whether any cell converts between confined and unconfined.

    The transmissivity of such a cell follows the head through its saturated
    thickness, which is the dependence the Newton-Raphson formulation carries
    into the matrix and the standard formulation does not.

    Parameters
    ----------
    gwf_name : str
        Name of the groundwater-flow model.
    gwf : modflowapi.ModflowApi
        MODFLOW 6 groundwater-flow instance.

    Returns
    -------
    bool
        True where at least one cell is convertible.
    """
    try:
        icelltype = get_ptr_from_gwf(gwf_name, "NPF", "ICELLTYPE", gwf)
    except Exception:
        return False
    return bool(np.any(np.asarray(icelltype) != 0))
