"""Differentiable DDEC6 partitioning on atom-centred spherical grids."""
import jax

jax.config.update("jax_enable_x64", True)

from .ddec6 import DEFAULT, Params, Result, find_schedule, partition  # noqa: E402
from .quadrature import Grid, atom_points, make_grid  # noqa: E402
from .reference import ReferenceTable, load_reference  # noqa: E402

__all__ = ["DEFAULT", "Params", "Result", "find_schedule", "partition", "Grid",
           "atom_points", "make_grid", "ReferenceTable", "load_reference"]
