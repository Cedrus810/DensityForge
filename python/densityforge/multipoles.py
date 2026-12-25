"""Multipoles and radial moments of the final DDEC6 atomic densities.

The density of atom A is evaluated on A's own quadrature spheres.  Component
order follows Chargemol: Qxy, Qxz, Qyz, Q(x^2-y^2), Q(3z^2-R^2), with the
electron-charge sign included.  Supplying a fixed kappa schedule makes every
output differentiable with respect to density, coordinates, and Params.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .ddec6 import DEFAULT, partition
from .radial import interp_log


class Multipoles(NamedTuple):
    charges: jnp.ndarray
    dipoles: jnp.ndarray
    quadrupoles: jnp.ndarray
    radial_moments: jnp.ndarray


def _atomic_density(log_weight, R, rho, grid):
    """rho_A = p_A rho on each atom's spheres, shape (N, n_rad, n_ang)."""
    index = jnp.arange(R.shape[0])

    def one(b):
        offsets = grid.r[:, None, None] * grid.omega[None, :, :]
        own = jnp.broadcast_to(log_weight[b][:, None], offsets.shape[:2])

        def contribution(a):
            delta = R[b] + offsets - R[a]
            d2 = jnp.sum(delta * delta, axis=-1)
            d = jnp.sqrt(jnp.where(a == b, 1.0, jnp.maximum(d2, 1e-24)))
            return jnp.where(a == b, own, interp_log(log_weight[a], d, grid.rcut))

        log_w = jax.vmap(contribution)(index)
        return jnp.exp(own - jax.scipy.special.logsumexp(log_w, axis=0)) * rho[b]

    return jax.lax.map(one, index)


@jax.jit
def _from_result(log_weight, R, rho, grid):
    rho_a = _atomic_density(log_weight, R, rho, grid)
    weight = grid.w_rad[:, None] * grid.w_ang[None, :]
    d = grid.r[:, None, None] * grid.omega[None, :, :]
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    r2 = grid.r**2

    def integrate(field):
        return jnp.einsum("ij,aij,ij->a", field, rho_a, weight)

    dipoles = -jnp.stack([integrate(v) for v in (x, y, z)], axis=-1)
    quadrupoles = -jnp.stack((integrate(x * y), integrate(x * z),
                               integrate(y * z), integrate(x * x - y * y),
                              integrate(3 * z * z - r2[:, None])), axis=-1)
    radial_moments = jnp.stack([integrate(grid.r[:, None]**n)
                                for n in (2, 3, 4)], axis=-1)
    return dipoles, quadrupoles, radial_moments


def multipoles(data, grid, table, params=DEFAULT, schedule=None, result=None, **options):
    """Return charges, dipoles, quadrupoles and <r^2>, <r^3>, <r^4>.

    ``data`` has the same Z/R/rho/n_electrons fields as ``response.charges``.
    Pass ``schedule`` (from ``find_schedule``) to differentiate through the
    partitioning; without it the forward schedule is selected automatically.
    """
    R, rho = jnp.asarray(data["R"]), jnp.asarray(data["rho"])
    if result is None:
        if schedule is None:
            result = partition(jnp.asarray(data["Z"]), R, rho, grid, table,
                               float(data["n_electrons"]), params, **options)
        else:
            result = partition(jnp.asarray(data["Z"]), R, rho, grid, table,
                               float(data["n_electrons"]), params, schedule, **options)
    dipoles, quadrupoles, radial_moments = _from_result(result.log_weight, R, rho, grid)
    return Multipoles(result.charges, dipoles, quadrupoles, radial_moments)


@jax.jit
def spherical_potential(result, Z, radii, grid):
    """Spherical atomic potentials at radii with shape (atom, point).

    V_A(r) = (Z_A - N_A(<r))/r - 4*pi*integral_r^infinity r' rho_A(r') dr'.
    The radial density is the final DDEC6 spherical average on ``grid``.
    """
    rho = jnp.maximum(result.radial_density, 0.0)
    r = grid.r
    x = jnp.sqrt(r / grid.rcut)
    dx = jnp.ones_like(x) / x.shape[0]
    dx = dx.at[-1].multiply(0.5)
    dr_dx = 2 * grid.rcut * x
    inner_steps = 4 * jnp.pi * r**2 * rho * dr_dx * dx
    tail_steps = 4 * jnp.pi * r * rho * dr_dx * dx
    n_inner = jnp.cumsum(inner_steps, axis=1)
    tail_cumulative = jnp.cumsum(tail_steps, axis=1)
    tail_total = tail_cumulative[:, -1:]

    def one(a):
        rr = jnp.maximum(radii[a], 1e-12)
        xx = jnp.sqrt(jnp.minimum(rr, grid.rcut) / grid.rcut)
        inner = jnp.interp(xx, x, n_inner[a])
        outside = tail_total[a, 0] - jnp.interp(xx, x, tail_cumulative[a])
        return (Z[a] - inner) / rr - outside

    return jax.vmap(one)(jnp.arange(Z.shape[0]))
