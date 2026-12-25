"""Per-atom spherical quadrature.

Radial nodes are r_i = rcut * (i/n)^2, i = 1..n, integrated with the trapezoidal
rule in x = sqrt(r/rcut).  Uniform x makes radial interpolation an index lookup.
NumPy only, so the QM side can use it without running JAX.
"""
from typing import NamedTuple

import numpy as np
from scipy.integrate import lebedev_rule

BOHR_PER_PM = 1.8897259886 / 100.0
_ORDERS = [*range(3, 33, 2), *range(35, 132, 6)]


class Grid(NamedTuple):
    r: np.ndarray      # (n_rad,)
    w_rad: np.ndarray  # (n_rad,)  includes 4*pi*r^2
    omega: np.ndarray  # (n_ang, 3)
    w_ang: np.ndarray  # (n_ang,)  sums to 1
    rcut: float


def make_grid(n_rad=100, n_ang=302, rcut_pm=500.0):
    rcut = rcut_pm * BOHR_PER_PM
    x = np.arange(1, n_rad + 1) / n_rad
    r = rcut * x**2
    w = 2.0 * rcut * x / n_rad
    w[-1] *= 0.5
    for order in _ORDERS:
        omega, w_ang = lebedev_rule(order)
        if omega.shape[1] == n_ang:
            break
    else:
        raise ValueError(f"no Lebedev rule with {n_ang} points")
    return Grid(r, 4 * np.pi * r**2 * w, omega.T, w_ang / w_ang.sum(), rcut)


def atom_points(R, grid):
    """Sphere points of every atom, shape (N, n_rad, n_ang, 3)."""
    return R[:, None, None, :] + grid.r[None, :, None, None] * grid.omega[None, None]
