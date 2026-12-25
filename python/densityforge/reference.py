"""Chargemol-format reference ions resampled to the radial nodes of a Grid.

Only ratios of reference densities enter the partition, so the tables do not
have to integrate to an integer on the new radial grid.
"""
from pathlib import Path
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from .quadrature import BOHR_PER_PM

_FLOOR = 1e-16


class ReferenceTable(NamedTuple):
    density: jnp.ndarray  # (N, max_nodes, n_rad); node j has charge q_min + j
    q_min: jnp.ndarray    # (N,)
    q_max: jnp.ndarray    # (N,)


def _shell_volumes(rcut, n):
    edge = np.linspace(0.0, rcut, n + 1)
    return 4 * np.pi / 3 * np.diff(edge**3)


def _read(path):
    text = Path(path).read_text()
    values = text.lower().split("density in atomic units:")[1].split()
    n = int(text.split("number of shells")[1].split("=")[1].split()[0])
    return np.array(values[:n], float)


def _prepare(raw, electrons, volume):
    """Monotone envelope, innermost shell closing the electron count."""
    rho = np.maximum(raw, _FLOOR)
    rho[0] = max((electrons - volume[1:] @ rho[1:]) / volume[0], _FLOOR)
    rho = np.maximum.accumulate(rho[::-1])[::-1]
    return np.maximum(rho * electrons / (volume @ rho), _FLOOR)


def _order_against(neutral_side, rho, sign, electrons, volume):
    """Enforce that adding an electron never lowers the density or its excess tail."""
    for _ in range(100):
        gap = np.maximum.accumulate(np.maximum(sign * (neutral_side - rho), 0.0)[::-1])[::-1]
        shift = neutral_side - sign * gap - rho
        change = volume @ shift
        rho = (rho + shift) * electrons / (electrons + change)
        if abs(change) < 1e-16:
            break
    return rho


def _ion_shells(directory, Z, cutoff_pm, nshells):
    pattern = f"c2_{Z:03d}_{Z:03d}_*_{cutoff_pm:03d}_{nshells:03d}.txt"
    files = {Z - int(p.name.split("_")[3]): p for p in Path(directory).glob(pattern)}
    if 0 not in files:
        raise FileNotFoundError(f"no neutral reference atom for Z={Z} in {directory}")
    volume = _shell_volumes(cutoff_pm * BOHR_PER_PM, nshells)
    shells = {0: _prepare(_read(files[0]), Z, volume)}
    for sign in (1, -1):
        q = sign
        while q in files:
            rho = _prepare(_read(files[q]), Z - q, volume)
            shells[q] = _order_against(shells[q - sign], rho, sign, volume @ rho, volume)
            q += sign
    return shells


def _resample(shells, Z, rcut, r):
    """Log-cubic interpolation of shell values; nuclear cusp inside shell 2."""
    dr = rcut / len(shells)
    centre = (np.arange(1, len(shells)) + 0.5) * dr
    log_rho = np.log(shells[1:])
    from scipy.interpolate import PchipInterpolator
    inner = log_rho[0] - 2.0 * Z * (r - centre[0])
    slope = (log_rho[-1] - log_rho[-2]) / dr
    outer = log_rho[-1] + slope * (r - centre[-1])
    middle = PchipInterpolator(centre, log_rho)(np.clip(r, centre[0], centre[-1]))
    return np.exp(np.where(r < centre[0], inner, np.where(r > centre[-1], outer, middle)))


def load_reference(directory, Z, grid, cutoff_pm=500, nshells=100):
    r = np.asarray(grid.r)
    rcut = cutoff_pm * BOHR_PER_PM
    per_element = {}
    for z in sorted(set(int(z) for z in Z)):
        shells = _ion_shells(directory, z, cutoff_pm, nshells)
        q = sorted(shells)
        per_element[z] = (q[0], q[-1], np.array([_resample(shells[k], z, rcut, r) for k in q]))
    width = max(t[2].shape[0] for t in per_element.values())
    density = np.stack([np.pad(per_element[int(z)][2],
                               ((0, width - per_element[int(z)][2].shape[0]), (0, 0)),
                               mode="edge") for z in Z])
    return ReferenceTable(jnp.asarray(density),
                          jnp.asarray([per_element[int(z)][0] for z in Z], float),
                          jnp.asarray([per_element[int(z)][1] for z in Z], float))


def ion_density(table, q):
    """Reference density at fractional charge q (N,) -> (N, n_rad)."""
    inside = jnp.clip(q, table.q_min, table.q_max)
    position = inside - table.q_min
    low = jnp.clip(jnp.floor(position), 0, jnp.maximum(table.q_max - table.q_min - 1, 0))
    index = low.astype(int)
    fraction = (position - low)[:, None]
    rows = jnp.arange(q.shape[0])
    upper = jnp.minimum(index + 1, table.density.shape[1] - 1)
    return (1 - fraction) * table.density[rows, index] + fraction * table.density[rows, upper]


def outside_scale(table, Z, q):
    """Electron-count ratio applied beyond the tabulated charge range."""
    end = jnp.clip(q, table.q_min, table.q_max)
    electrons = Z - end
    ratio = (Z - q) / jnp.where(electrons > 0, electrons, 1.0)
    # A reference ion cannot hold a non-positive electron count.
    return jnp.where(q == end, 1.0, jnp.maximum(ratio, _FLOOR))
