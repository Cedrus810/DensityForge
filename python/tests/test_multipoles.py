import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gamma

from densityforge import atom_points, find_schedule, load_reference, make_grid, partition
from densityforge.ddec6 import DEFAULT
from densityforge.multipoles import multipoles

GRID = make_grid(60, 110)


def gaussian(points, center, population, alpha):
    return population * (alpha / np.pi)**1.5 * np.exp(
        -alpha * np.sum((points - center)**2, axis=-1))


def single_atom(reference_dir, alpha=1.5, shift=(0.0, 0.0, 0.0), population=8.0):
    R = jnp.array([[0.1, -0.2, 0.3]])
    rho = gaussian(atom_points(R, GRID), R + jnp.asarray(shift), population, alpha)
    table = load_reference(reference_dir, [8], GRID)
    result, schedule = find_schedule(np.array([8]), R, rho, GRID, table, population)
    data = {"Z": np.array([8]), "R": R, "rho": rho, "n_electrons": population}
    return data, table, result, schedule


def test_single_gaussian_multipoles_and_moments(reference_dir):
    population, alpha = 8.0, 1.5
    shift = np.array([0.13, -0.07, 0.04])
    data, table, result, schedule = single_atom(reference_dir, alpha, shift, population)
    out = multipoles(data, GRID, table, schedule=schedule, result=result)
    np.testing.assert_allclose(out.charges, [8 - population], atol=1e-11)
    np.testing.assert_allclose(out.dipoles[0], -population * shift, atol=2e-8)
    x, y, z = shift
    quad = -population * np.array([x*y, x*z, y*z, x*x-y*y,
                                   2*z*z-x*x-y*y])
    np.testing.assert_allclose(out.quadrupoles[0], quad, atol=2e-8)
    central = np.array([gamma((n+3)/2) / gamma(1.5) * alpha**(-n/2)
                        for n in (2, 3, 4)])
    s2 = shift @ shift
    mean_r = gamma(2) / gamma(1.5) * alpha**(-0.5)
    moments = population * (central + np.array([s2, 2*s2*mean_r,
                                                10*s2*central[0]/3 + s2*s2]))
    np.testing.assert_allclose(out.radial_moments[0], moments, rtol=2e-4, atol=1e-6)


def test_multipoles_reproduce_atomic_population(reference_dir):
    data, table, result, schedule = single_atom(reference_dir)
    out = multipoles(data, GRID, table, schedule=schedule, result=result)
    np.testing.assert_allclose(out.charges, [0.0], atol=1e-11)
    assert out.dipoles.shape == (1, 3)
    assert out.quadrupoles.shape == (1, 5)
    assert out.radial_moments.shape == (1, 3)
    assert all(np.all(np.isfinite(np.asarray(v))) for v in out)
    automatic = multipoles(data, GRID, table)
    np.testing.assert_allclose(automatic.charges, out.charges, atol=1e-12)


def test_multipoles_density_coordinate_and_parameter_derivatives(reference_dir):
    data, table, result, schedule = single_atom(reference_dir)
    Z, R, rho = data["Z"], data["R"], data["rho"]

    def f(rho, R, params):
        out = multipoles({**data, "rho": rho, "R": R}, GRID, table,
                         params=params, schedule=schedule)
        return jnp.concatenate([out.dipoles.ravel(), out.quadrupoles.ravel(),
                                out.radial_moments.ravel()])

    key = jax.random.PRNGKey(4)
    d_rho = rho * jnp.sin(2 * atom_points(R, GRID) @ jnp.array([0.7, -0.2, 0.4]))
    d_R = jax.random.normal(key, R.shape)
    d_p = type(DEFAULT)(0.1, 0.2, -0.1, 0.3, -0.2)
    for which in range(3):
        def along(t):
            return f(rho + t*d_rho if which == 0 else rho,
                     R + t*d_R if which == 1 else R,
                     type(DEFAULT)(*(p+t*d for p, d in zip(DEFAULT, d_p)))
                     if which == 2 else DEFAULT)

        _, jvp = jax.jvp(along, (0.0,), (1.0,))
        fd = (along(1e-5) - along(-1e-5)) / 2e-5
        np.testing.assert_allclose(jvp, fd, rtol=2e-4, atol=2e-6)
