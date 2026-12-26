"""Adjoint coupling for the MODFLOW 6 advanced packages.

An advanced package solves for a variable of its own: a lake stage, a reach
depth, a well head. Treating that variable as fixed omits how it responds to a
stress, so the package's own equation has to be part of the adjoint. A lake or
a reach is solved in the outer iteration, separately from the flow equations,
so the adjoint gains its equation; a multi-aquifer well is solved with the flow
equations, so its equation is already one of them.
Each package keeps its terms in a module here, leaving the adjoint solver free
of package detail.
"""

from .lake import LakeCoupling, table_slope
from .lake import forward_terms as lake_forward_terms
from .maw import MawCoupling
from .maw import forward_terms as maw_forward_terms
from .sfr import SfrCoupling
from .sfr import forward_terms as sfr_forward_terms

__all__ = [
    "LakeCoupling",
    "MawCoupling",
    "SfrCoupling",
    "lake_forward_terms",
    "maw_forward_terms",
    "sfr_forward_terms",
    "table_slope",
]
