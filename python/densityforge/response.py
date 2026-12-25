"""DDEC6 charges and their first derivatives from sampled densities.

`data` is the mapping produced by `pyscf_adapter.sample` (or np.load of it).
"""
import jax
import jax.numpy as jnp
import numpy as np

from .ddec6 import DEFAULT, find_schedule, partition


def charges(data, grid, table, params=DEFAULT, **options):
    """DDEC6 result and kappa schedule."""
    return find_schedule(np.asarray(data["Z"]), jnp.asarray(data["R"]), jnp.asarray(data["rho"]),
                         grid, table, float(data["n_electrons"]), params, **options)


def _push(data, grid, table, params, options):
    Z, n_electrons = np.asarray(data["Z"]), float(data["n_electrons"])
    rho, R = jnp.asarray(data["rho"]), jnp.asarray(data["R"])
    result, schedule = charges(data, grid, table, params, **options)

    # Arrays enter as arguments: closed over, XLA would constant-fold them.
    @jax.jit
    def linear(rho, R, grid, table, d_rho, d_R):
        f = lambda rho, R: partition(Z, R, rho, grid, table, n_electrons, params,
                                     schedule, **options).charges
        return jax.jvp(f, (rho, R), (d_rho, d_R))[1]

    return result, lambda d_rho, d_R: linear(rho, R, grid, table, d_rho, d_R)


def field_derivative(data, grid, table, params=DEFAULT, **options):
    """dq_A/dF_x including the SCF response, shape (N, 3)."""
    result, push = _push(data, grid, table, params, options)
    still = jnp.zeros(np.shape(data["R"]))
    return result, np.stack([np.asarray(push(jnp.asarray(t), still)) for t in data["rho_field"]], 1)


def nuclear_derivative(data, grid, table, params=DEFAULT, **options):
    """dq_A/dR_Bx including the SCF response, shape (N, N, 3)."""
    result, push = _push(data, grid, table, params, options)
    n = len(data["Z"])
    tangents = np.asarray(data["rho_nuclear"]).reshape((3 * n,) + np.shape(data["rho"]))
    moves = np.eye(3 * n).reshape(3 * n, n, 3)
    out = [np.asarray(push(jnp.asarray(t), jnp.asarray(m))) for t, m in zip(tangents, moves)]
    return result, np.stack(out, axis=1).reshape(n, n, 3)
