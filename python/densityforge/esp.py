"""Streaming sufficient statistics for electrostatic-potential fitting.

Only G, g and s are retained: for any multipole vector x the weighted squared
error is x.T @ G @ x - 2*g.T @ x + s.  Quadrupole features use the same
convention as densityforge.multipoles and Chargemol.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class ESPStats(NamedTuple):
    G: np.ndarray
    g: np.ndarray
    s: float
    weight: float
    potential_rms: float


def pack_multipoles(charges, dipoles, quadrupoles):
    """Pack atom-major [q, mu(3), Q(5)] blocks for ``feature_matrix``."""
    charges = np.asarray(charges)
    dipoles = np.asarray(dipoles)
    quadrupoles = np.asarray(quadrupoles)
    if dipoles.shape != (len(charges), 3) or quadrupoles.shape != (len(charges), 5):
        raise ValueError("expected dipoles (N,3) and quadrupoles (N,5)")
    return np.concatenate([charges[:, None], dipoles, quadrupoles], axis=1).ravel()


def feature_matrix(points, centers, block=2048, charge_features=None):
    """Rows of A in V_model(r) = A(r) x, x = [q, mu(3), Q(5)] per atom."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    centers = np.asarray(centers, dtype=float)
    n = len(centers)
    out = np.empty((len(points), 9*n))
    for start in range(0, len(points), block):
        d = points[start:start+block, None, :] - centers[None, :, :]
        r2 = np.maximum(np.sum(d*d, axis=-1), 1e-24)
        r = np.sqrt(r2)
        r3, r5 = r**3, r**5
        x, y, z = d[..., 0], d[..., 1], d[..., 2]
        charge = 1/r if charge_features is None else charge_features[start:start+block]
        block_features = np.stack((charge, x/r3, y/r3, z/r3,
                                    3*x*y/r5, 3*x*z/r5, 3*y*z/r5,
                                   3*(x*x-y*y)/(4*r5),
                                   (3*z*z-r2)/(4*r5)), axis=-1)
        out[start:start+block] = block_features.reshape(len(d), 9*n)
    return out


def accumulate(points, potential, centers, weights=None, block=1024, charge_features=None):
    """Weighted G/g/s, without retaining the full design matrix."""
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    potential = np.asarray(potential, dtype=float)
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, dtype=float)
    if not (len(points) == len(potential) == len(weights)):
        raise ValueError("points, potential and weights must have equal length")
    n_features = 9 * len(centers)
    G = np.zeros((n_features, n_features))
    g = np.zeros(n_features)
    s = weight = potential_sq = 0.0
    for start in range(0, len(points), block):
        stop = min(start + block, len(points))
        A = feature_matrix(points[start:stop], centers,
                           charge_features=None if charge_features is None
                           else charge_features[start:stop])
        V, w = potential[start:stop], weights[start:stop]
        G += A.T @ (w[:, None] * A)
        g += A.T @ (w * V)
        s += np.dot(w, V*V)
        weight += w.sum()
        potential_sq += np.dot(w, V*V)
    return ESPStats(G, g, float(s), float(weight), float(np.sqrt(potential_sq / weight)))


def quadratic(stats, x):
    """Weighted squared error for multipole vector x (JAX differentiable)."""
    x = jnp.asarray(x)
    return x @ jnp.asarray(stats.G) @ x - 2 * jnp.asarray(stats.g) @ x + stats.s


def rrmse(stats, x):
    return jnp.sqrt(jnp.maximum(quadratic(stats, x), 0.0) / stats.weight) / stats.potential_rms


def constrained_least_squares(stats, total_charge, charge_indices=None):
    """Minimum of the quadratic subject to sum of atomic charges = total_charge."""
    if charge_indices is None:
        charge_indices = np.arange(0, stats.G.shape[0], 9)
    c = np.zeros(stats.G.shape[0])
    c[charge_indices] = 1.0
    kkt = np.block([[stats.G, c[:, None]], [c[None, :], np.zeros((1, 1))]])
    rhs = np.concatenate([stats.g, [total_charge]])
    return np.linalg.solve(kkt, rhs)[:-1]
